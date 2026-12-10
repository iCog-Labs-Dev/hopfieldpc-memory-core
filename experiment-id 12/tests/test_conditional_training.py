from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conditional_training import (BASELINE, JKU, JKU_RANDOM, JKU_WARMUP, TEST_VIEWS, Settings, comparison_table, conditional_step,
                                  evaluate_metrics, load_saved_results, result_directory, result_file, routing,
                                  run_method, warmup_reference_ids)
from memory_rules import CLASSIC, INITIALIZATION, METHODS, Memory, make_writer
from jku_lookup import JKULookup, RANDOM_INITIALIZATION


@pytest.mark.parametrize("partitions", [1, 10])
def test_official_jku_starts_from_the_same_slots_and_backpropagates(partitions):
    layer_type = pytest.importorskip("hflayers").HopfieldLayer
    rng = torch.Generator().manual_seed(25)
    reference = torch.randn(160, 8, generator=rng)
    groups = torch.arange(len(reference)) % partitions
    torch.manual_seed(3)
    official = layer_type(input_size=8, quantity=80)
    torch.manual_seed(3)
    random_lookup = JKULookup(layer_type, reference[:1], groups[:1], partitions, 80, 3, random_slots=True)
    torch.manual_seed(3)
    lookup = JKULookup(layer_type, reference, groups, partitions, 80, 3)
    for name, param in official.named_parameters():
        torch.testing.assert_close(random_lookup.layer.get_parameter(name), param, rtol=0, atol=0)
        if name != "lookup_weights":
            torch.testing.assert_close(lookup.layer.get_parameter(name), param, rtol=0, atol=0)
    assert not torch.equal(random_lookup.layer.lookup_weights, lookup.layer.lookup_weights)
    bank = Memory("EMA", reference, groups, partitions, 80, 3)
    torch.testing.assert_close(lookup.layer.lookup_weights[0], bank.snapshot()[1], rtol=0, atol=0)
    assert random_lookup.usage.stats == lookup.usage.stats == bank.usage.stats
    assert lookup.layer.scaling == pytest.approx(8**-.5)
    query = torch.randn(6, 8, generator=rng, requires_grad=True)
    result = lookup(query)
    torch.testing.assert_close(result, lookup.layer(query.unsqueeze(1)).squeeze(1))
    result.square().mean().backward()
    assert query.grad.norm() > 0 and lookup.layer.lookup_weights.grad.norm() > 0
    assert any(p.grad is not None and p.grad.norm() > 0 for p in lookup.layer.hopfield.parameters())


@pytest.mark.parametrize("task", ["classification", "autoencoder"])
@pytest.mark.parametrize("method,protocol", [(JKU_RANDOM, RANDOM_INITIALIZATION), (JKU_WARMUP, INITIALIZATION)])
def test_jku_trains_through_lookup_and_reports_both_paths(task, method, protocol, tmp_path, monkeypatch):
    pytest.importorskip("hflayers")
    import conditional_training as training
    from experiment_report import plot_metrics, report_tables

    def forbid_conditional_gate(*args, **kwargs):
        pytest.fail("The original JKU baseline uses the retrieval path for every post-warm-up example.")
    monkeypatch.setattr(training, "conditional_step", forbid_conditional_gate)
    images = torch.rand(30, 1, 28, 28, generator=torch.Generator().manual_seed(8))
    labels = torch.arange(len(images)) % 10
    split = SimpleNamespace(train_images=images, train_labels=labels, val_images=images[:5],
                            val_labels=labels[:5], test_images=images[-5:], test_labels=labels[-5:])

    def make_model():
        model = nn.Module()
        model.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 8))
        model.head = (nn.Linear(8, 10) if task == "classification" else
                      nn.Sequential(nn.Linear(8, 784), nn.Sigmoid(), nn.Unflatten(1, (1, 28, 28))))
        return model

    cfg = Settings(seeds=(1,), epochs=2, batch_size=10, capacity=20, threads=1)
    row, = run_method(method, dataset="synthetic", task=task, make_model=make_model,
                      make_split=lambda _: split, cfg=cfg, output_dir=tmp_path)
    assert row["jku_lookup"]["raw_slot_parameters"] == 20 * 8
    assert row["jku_lookup"]["lookup_trainable_parameters"] > 20 * 8
    assert row["prototype_usage"]["count"] == dict.fromkeys(("min", "max", "final"), 20)
    assert "direct_train_metric" in row["history"][0] and "lookup_train_metric" in row["history"][1]
    assert all(set(epoch["train"]) == set(epoch["validation"]) == {"direct", "memory"} for epoch in row["history"])
    assert set(row["test_metrics"]) == set(TEST_VIEWS)
    assert all(set(view) == {"direct", "memory"} for view in row["test_metrics"].values())
    assert row["training_seconds"] > 0
    rows, pending = load_saved_results(tmp_path, "synthetic", task, cfg)
    assert rows == [row | {"settings": json.loads(json.dumps(row["settings"]))}]
    assert row["memory_initialization"] == protocol and all(method not in entry for entry in pending)
    assert f"| {method} | Retrieval |" in report_tables(rows)
    figures = plot_metrics(rows, tmp_path)
    assert set(figures) == {"loss", "accuracy"}
    import matplotlib.pyplot as plt
    for figure in figures.values():
        plt.close(figure)


def test_preexisting_jku_scores_are_only_reused_for_warmup(tmp_path):
    cfg = Settings(seeds=(1,))
    row = dict(dataset="MNIST", task="classification", settings=asdict(cfg), seed=1)
    def save(method, protocol, score):
        result_file(tmp_path, 1, method).write_text(json.dumps(dict(
            row, method=method, memory_initialization=protocol, score=score)), encoding="utf-8")

    save(JKU, INITIALIZATION, .7)
    rows, missing = load_saved_results(tmp_path, "MNIST", "classification", cfg)
    assert [(r["method"], r["score"]) for r in rows] == [(JKU_WARMUP, .7)]
    assert f"{JKU_RANDOM} (1)" in missing
    save(JKU_RANDOM, RANDOM_INITIALIZATION, .8)
    save(JKU_WARMUP, INITIALIZATION, .9)
    rows, _ = load_saved_results(tmp_path, "MNIST", "classification", cfg)
    assert [(r["method"], r["score"]) for r in rows] == [(JKU_RANDOM, .8), (JKU_WARMUP, .9)]
    save(JKU_RANDOM, INITIALIZATION, .9)
    with pytest.raises(ValueError, match="wrong JKU slot initialization"):
        load_saved_results(tmp_path, "MNIST", "classification", cfg)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required to exercise host example IDs"))])
def test_classification_routes_gradients_and_writes_from_one_snapshot(device):
    model = nn.Module()
    model.encoder = nn.Linear(3, 3, bias=False)
    model.encoder.weight.data.copy_(torch.eye(3))
    model.head = nn.Identity()
    model.to(device)
    reference = deepcopy(model)
    images = torch.tensor([[4., 0., -2.], [4., 0., -2.], [0., 0., 4.], [4., 0., 0.]], device=device)
    labels = torch.tensor([1, 0, 2, 2], device=device)
    ids = torch.arange(4)
    writes = []
    bank = SimpleNamespace(method="test", snapshot=lambda: None,
                           read=lambda h, *_: (h[:, [1, 0, 2]], None),
                           write=lambda rows, groups, ids, **kwargs: writes.append((rows, groups, ids)))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    _, counts, eligible = conditional_step(model, opt, bank, images, labels, ids, task="classification",
                                         cfg=Settings(), epoch=2, step=0, score=0.5, rng=None)
    h = reference.encoder(images)
    selected = torch.cat([h[:1, [1, 0, 2]], h[1:]])
    nn.functional.cross_entropy(selected, labels).backward()
    torch.testing.assert_close(model.encoder.weight.grad, reference.encoder.weight.grad)
    assert counts == dict(memory_wins=1, direct_wins=1, ties=2, write_candidates=3, both_correct=1, both_wrong=1)
    assert eligible.tolist() == [1, 2, 3]
    rows, groups, write_ids = writes[0]
    torch.testing.assert_close(rows, images[1:])
    assert not rows.requires_grad and torch.equal(write_ids, eligible) and torch.equal(groups, labels[1:])


@pytest.mark.parametrize("tolerance", [0., 0.125])
def test_reconstruction_ties_include_the_tolerance_boundary(tolerance):
    direct = torch.full((5,), 0.5)
    memory = torch.tensor([0.25, 0.75, 0.5, 0.5 + tolerance, 0.5 - tolerance])
    wins, direct_wins = routing("autoencoder", direct, memory, tolerance)
    assert wins.tolist() == [True, False, False, False, False]
    assert direct_wins.tolist() == [False, True, False, False, False]


def test_common_read_freezes_memory_and_preserves_query_gradient():
    centers = torch.eye(3, requires_grad=True)
    bank = Memory.__new__(Memory)
    bank.read_device = centers.device
    bank.writers = [SimpleNamespace(centers=centers)]
    snapshot = bank.snapshot()
    q = torch.tensor([[0.5, -0.3, 0.2]], requires_grad=True)
    output, _ = bank.read(q, snapshot, beta=2.)
    output[0, 0].backward()
    assert q.grad.norm() > 0 and centers.grad is None
    with torch.no_grad():
        centers.zero_()
    torch.testing.assert_close(snapshot[1], torch.eye(3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required to compare write devices")
@pytest.mark.parametrize("method", CLASSIC)
@pytest.mark.parametrize("partitions", [1, 10])
def test_staged_cuda_writer_matches_sequential_cuda_commits(method, partitions):
    device = torch.device("cuda", torch.cuda.current_device())
    reference = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.]], device=device)
    groups = torch.arange(partitions, device=device)
    bank = Memory(method, reference.repeat_interleave(partitions, 0), groups.repeat(4), partitions, 2 * partitions, 0)
    original = [make_writer(method, reference, reference.mean(0), 2, group) for group in range(partitions)]
    before = bank.snapshot()
    initial = torch.cat([w.values.clone() for w in original])
    first, second = initial.reshape(partitions, 2, 3).unbind(1)
    other = torch.tensor([0., 0., 1.], device=device).expand_as(first)
    candidates = torch.stack((first + .1 * other, second + .1 * other, other,
                              first + .2 * other, torch.zeros_like(first), second + .2 * other))
    for step, batch in enumerate(candidates.split(3)):
        rows = batch.flatten(0, 1)
        labels = groups.repeat(len(batch))
        ids = torch.arange(len(rows), device=device) + step * len(rows)
        bank.write(rows, labels, ids, epoch=2, step=step, score=.85, rng=None)
        for x, label, example_id in zip(rows, labels.tolist(), ids.tolist()):
            writer = original[label]
            writer.current_accuracy = .85
            proposal = writer.plan_candidate(x, 0)
            if proposal.is_write:
                writer.commit(proposal, example_id=example_id, epoch=2, step=step)
    for staged, cuda in zip(bank.writers, original):
        assert staged.values.device.type == "cpu"
        assert staged.version == cuda.version == 6  # Two initial slots and four accepted merges.
        assert staged.metadata == cuda.metadata
        for name, buf in staged.named_buffers():
            torch.testing.assert_close(buf, cuda.get_buffer(name).cpu())
    keys, values, sizes = bank.snapshot()
    expected = torch.cat([w.values[w.active] for w in original])
    assert keys.device == values.device == device and sizes == [2] * partitions
    torch.testing.assert_close(values, expected)
    torch.testing.assert_close(keys, nn.functional.normalize(expected))
    torch.testing.assert_close(before[1], initial)
    query = torch.ones(1, 3, device=device, requires_grad=True)
    read, _ = bank.read(query, (keys, values, sizes), beta=2.)
    read.square().sum().backward()
    assert query.grad.norm() > 0 and not values.requires_grad


@pytest.mark.parametrize("partitions", [1, 10])
@pytest.mark.parametrize("seed", [0, 4])
def test_all_writers_share_full_initial_values_and_reads(partitions, seed):
    rng = torch.Generator().manual_seed(523)
    hidden = 12 * torch.randn(240, 6, generator=rng)
    groups = torch.arange(len(hidden)) % partitions
    source_ids = torch.arange(len(hidden)) + 1000
    queries = hidden[:11]
    for method in METHODS:
        bank = Memory(method, hidden, groups, partitions, 80, seed, reference_ids=source_ids)
        keys, values, sizes = snapshot = bank.snapshot()
        assert sizes == [80 // partitions] * partitions
        row_bytes = 6 * (8 if method in ("GASS", "Adaptive GASS", "Recall Adaptive GASS") else 4)
        expected_mb = 80 * row_bytes / 1_000_000
        assert bank.usage.stats == {
            key: dict.fromkeys(("min", "max", "final"), value)
            for key, value in (("count", 80), ("active_mb", expected_mb), ("allocated_mb", expected_mb))}
        read, _ = bank.read(queries, snapshot, beta=12.)
        if method == "EMA":
            expected_values, expected_read = values, read
            for group, writer in enumerate(bank.writers):
                rows = torch.tensor([entry["first_source_id"] - 1000 for entry in writer.metadata])
                assert (groups[rows] == group).all()
                torch.testing.assert_close(writer.values, hidden[rows].clamp(-16, 16))
                assert len(torch.unique(writer.values, dim=0)) == 80 // partitions
        torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
        torch.testing.assert_close(keys, nn.functional.normalize(expected_values))
        torch.testing.assert_close(read, expected_read)


def test_class_reference_at_capacity_handles_an_imbalanced_prefix():
    order = torch.arange(100)
    labels = torch.arange(10).repeat_interleave(10)
    ids = warmup_reference_ids(order, labels, 10, 80, 80)
    assert len(ids) == 80 and torch.bincount(labels[ids]).tolist() == [8] * 10
    assert torch.equal(warmup_reference_ids(order, labels, 1, 80, 80), order[:80])


def test_collapsed_reference_cannot_silently_start_with_fewer_prototypes():
    hidden = torch.tensor([[1., 0.], [-1., 0.]]).repeat(40, 1)
    with pytest.raises(ValueError, match="80 distinct"):
        Memory("EMA", hidden, torch.zeros(len(hidden), dtype=torch.long), 1, 80, 1)


@pytest.mark.parametrize("method, row_bytes", [("Dynamic", 16), ("GASS", 32)])
def test_storage_tracks_committed_intermediate_layouts_across_partitions(method, row_bytes, monkeypatch):
    hidden = torch.randn(40, 4, generator=torch.Generator().manual_seed(24))
    groups = torch.arange(40) % 2
    bank = Memory(method, hidden, groups, partitions=2, capacity=8, seed=0)
    # Each partition moves from four to two to three. Their minima occur at different times.
    for writer in bank.writers:
        report = {"active_total": 3, "spawned": 1, "trials": [
            {"accepted": False}, {"accepted": True, "active_total": 3},
            {"accepted": True, "active_total": 2}, {"accepted": True, "active_total": 3}]}
        monkeypatch.setattr(writer, "adapt_structure", lambda *args, **kwargs: report)
    bank.restructure(hidden, groups, epoch=3, score=.8)
    assert bank.usage.stats["count"] == dict(min=5, max=8, final=6)
    assert bank.usage.stats["active_mb"] == {
        k: n * row_bytes / 1_000_000 for k, n in bank.usage.stats["count"].items()}
    assert bank.usage.stats["allocated_mb"] == dict.fromkeys(("min", "max", "final"), 8 * row_bytes / 1_000_000)


def test_recall_storage_tracks_between_batch_shrinkage_and_calibrated_vectors(monkeypatch):
    rng = torch.Generator().manual_seed(14)
    hidden = torch.rand(48, 4, generator=rng)
    groups = torch.zeros(48, dtype=torch.long)
    bank = Memory("Recall Adaptive GASS", hidden, groups, partitions=1, capacity=4, seed=0)
    writer, = bank.writers
    original = writer.centers.clone()
    sizes = iter((3, 2, 3))
    def observe(clean, cue):
        writer.centers = original[:next(sizes)].clone()
    monkeypatch.setattr(writer, "observe", observe)
    for step in range(3):
        bank.write(hidden[:4], groups[:4], torch.arange(4), epoch=2, step=step, score=.7, rng=rng,
                   drift=torch.zeros(4))
    model = nn.Module()
    model.encoder = nn.Linear(4, 4)
    bank.calibrate(model, hidden, groups, seed=1, batch_size=8)
    assert bank.usage.stats["count"] == dict(min=2, max=4, final=3)
    assert bank.usage.stats["active_mb"] == dict(min=.000064, max=.000128, final=.000096)
    assert bank.usage.stats["allocated_mb"] == dict(min=.000064, max=.000192, final=.000192)


def test_results_keep_initialization_protocols_separate(tmp_path, monkeypatch):
    import conditional_training as training

    cfg = Settings(seeds=(3,))
    model = nn.Module()
    model.encoder = nn.Identity()
    model.encoder.input_mean, model.encoder.input_std = 0., 1.
    shared_dir = result_directory(tmp_path, cfg, model, None, None)
    monkeypatch.setattr(training, "INITIALIZATION", "different_protocol")
    assert result_directory(tmp_path, cfg, model, None, None) != shared_dir
    row = dict(dataset="MNIST", task="autoencoder", seed=3, settings=asdict(cfg))
    for method in ("EMA", "Fixed"):
        result_file(tmp_path, 3, method).write_text(json.dumps(dict(row, method=method)), encoding="utf-8")
    legacy, _ = load_saved_results(tmp_path, "MNIST", "autoencoder", cfg)
    assert len(legacy) == 2
    updated = dict(row, method="EMA", memory_initialization=INITIALIZATION)
    result_file(tmp_path, 3, "EMA").write_text(json.dumps(updated), encoding="utf-8")
    with pytest.raises(ValueError, match="initialization protocols"):
        load_saved_results(tmp_path, "MNIST", "autoencoder", cfg)


def test_baseline_trains_directly_every_epoch_and_reloads(tmp_path, monkeypatch):
    import conditional_training as training

    generator = torch.Generator().manual_seed(34)
    x = torch.rand(18, 1, 28, 28, generator=generator)
    y = torch.arange(18) % 10
    split = SimpleNamespace(train_images=x, train_labels=y, val_images=x[:5], val_labels=y[:5],
                            test_images=x[-5:], test_labels=y[-5:])
    def make_model():
        model = nn.Sequential()
        model.encoder = nn.Flatten()
        model.head = nn.Linear(784, 10)
        return model

    def forbid_memory(*args, **kwargs):
        pytest.fail("The independent baseline touched memory.")

    monkeypatch.setattr(training, "Memory", forbid_memory)
    monkeypatch.setattr(training, "encode", forbid_memory)
    cfg = Settings(seeds=(7,), epochs=3, batch_size=6, capacity=0, threads=1)
    row, = run_method(BASELINE, dataset="synthetic", task="classification", cfg=cfg, make_model=make_model,
                      make_split=lambda _: split, output_dir=tmp_path)
    torch.manual_seed(7)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    for epoch in range(1, 4):
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(7 + epoch))
        for ids in order.split(cfg.batch_size):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x[ids]), y[ids]).backward()
            optimizer.step()
    expected = (model(x[-5:]).argmax(1) == y[-5:]).double().mean().item()
    assert row["test"]["clean"] == {"direct": expected}
    assert all(bounds == dict(min=0, max=0, final=0) for bounds in row["prototype_usage"].values())
    assert json.loads(result_file(tmp_path, 7, BASELINE).read_text())["prototype_usage"] == row["prototype_usage"]
    assert [e["epoch"] for e in row["history"]] == [1, 2, 3]
    assert set(row["validation"]) == {"direct"}
    assert len(row["test_metrics"]) == len(TEST_VIEWS) == 15
    assert all(set(v["direct"]) == {"accuracy", "loss"} for v in row["test_metrics"].values())
    assert row["test_metrics"]["clean"]["direct"]["accuracy"] == expected
    assert row["training_seconds"] == sum(e["training_seconds"] for e in row["history"])
    assert all(e["training_seconds"] > 0 and set(e["train"]) == set(e["validation"]) == {"direct"} for e in row["history"])
    saved, missing = load_saved_results(tmp_path, "synthetic", "classification", cfg)
    assert "| No memory | 1 |" in comparison_table(saved)
    assert "EMA (7)" in missing


def test_baseline_differences_pair_seeds_even_with_partial_results():
    def record(method, seed, **scores):
        return dict(task="classification", method=method, seed=seed, test={"clean": scores})
    records = [record(BASELINE, 1, direct=.70), record(BASELINE, 0, direct=.90),
               record("EMA", 0, direct=.88, memory=.91)]
    assert "| EMA | 1 | 88.00 | 91.00 | -2.00 | 1.00 | 3.00 |" in comparison_table(records)
    assert "| EMA | 1 | 88.00 | 91.00 | — | — | 3.00 |" in comparison_table([records[0], records[2]])


def test_autoencoder_scores_use_clean_targets_and_count_all_pixels():
    model = nn.Sequential()
    model.encoder = nn.Identity()
    model.head = nn.Identity()
    images = torch.ones(3, 1, 28, 28)
    labels = torch.zeros(len(images), dtype=torch.long)
    cfg = Settings(batch_size=2)
    clean = evaluate_metrics(model, None, images, labels, "autoencoder", cfg, 1)["direct"]
    assert clean == {"accuracy": 1., "loss": 0.}
    for side in (7, 10, 14):
        scores = evaluate_metrics(model, None, images, labels, "autoencoder", cfg, 1, ("occlusion", side))["direct"]
        fraction = side**2 / 28**2
        assert scores["accuracy"] == pytest.approx(1 - fraction)
        assert scores["loss"] == pytest.approx(fraction)


def test_legacy_scores_are_not_used_as_missing_losses_or_timings():
    from experiment_report import report_tables, scores
    row = dict(task="classification", method=BASELINE, seed=0, validation={"direct": .75},
               history=[{"epoch": 1, "direct_train_metric": .65}], test={"clean": {"direct": .80}})
    assert scores(row, "train") == {}
    assert scores(row, "validation") == {"direct": {"accuracy": .75}}
    assert scores(row, "test", "gaussian_0.5") == {}
    table = report_tables([row])
    assert "— | 75.00 | 80.00" in table and "| No memory | 0/1 | — | — |" in table


def test_prototype_report_separates_legacy_and_tracked_observations():
    from experiment_report import epoch_end_prototype_usage, prototype_report
    from memory_rules import PrototypeUsage

    old = dict(method="GASS", history=[{"slots": 5}, {"slots": 3}], settings={"capacity": 8})
    assert epoch_end_prototype_usage(old, None) == {"count": dict(min=3, max=5, final=3)}
    metrics = epoch_end_prototype_usage(old, 4)
    assert metrics["active_mb"] == dict(min=.000096, max=.000160, final=.000096)
    assert metrics["allocated_mb"] == dict.fromkeys(("min", "max", "final"), .000256)
    rows = [old]
    for minimum, final in [(2, 4), (3, 6)]:
        usage = PrototypeUsage([8], 32, 256)
        usage.resize(0, minimum)
        usage.resize(0, final)
        rows.append(dict(method="GASS", prototype_usage=usage.stats))
    table = "\n".join(prototype_report({"GASS": rows}, 4))
    assert "| GASS | Saved epoch ends | 1 | 3 | 5 | 3.00 |" in table
    assert "| GASS | Training | 2 | 2 | 8 | 5.00 ± 1.41 |" in table
    assert "0.000160 ± 0.000045" in table
