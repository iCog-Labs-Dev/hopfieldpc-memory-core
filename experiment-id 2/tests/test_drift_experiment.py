"""Check drift recording, the training trajectory and read-only centering."""

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from centering_replay import compare, replay
from datasets import get_dataset_spec, make_dataset_splits
from drift_experiment import DriftRecorder, select_references
from drift_report import epoch_rows
from engine import train_seed
from multi_dataset_experiment import build_dataset_config
from synthetic_helpers import synthetic_block_dataset


def test_training_references_are_balanced_disjoint_and_reproducible():
    labels = torch.arange(500) % 10
    state = torch.get_rng_state()
    anchors, examples = select_references(labels, 10, 256, 8, seed=3)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.cat((anchors, examples)).unique().numel() == 336
    assert torch.bincount(labels[examples]).tolist() == [8] * 10
    assert torch.bincount(labels[anchors]).tolist() == [26] * 6 + [25] * 4
    assert torch.equal(anchors, select_references(labels, 10, 256, 8, seed=3)[0])
    with pytest.raises(ValueError):
        select_references(labels[:100], 10, 256, 8, seed=3)


def test_epoch_artifacts_and_unchanged_training(tmp_path):
    spec = get_dataset_spec("fashion_mnist")
    split = make_dataset_splits(
        synthetic_block_dataset(160, 0, 1, 28, 10), seed=0, val_size=40
    )
    cfg = build_dataset_config(spec, methods=["ema"], epochs_override=5)
    cfg.update(
        batch_size=32,
        eval_batch_size=32,
        prototypes_per_class=2,
        learning_rate=0.005,
        augment=False,
    )
    device = torch.device("cpu")
    args = (spec, cfg, 0, split, device)
    expected, expected_banks, expected_history = train_seed(*args)
    rng = torch.get_rng_state()
    folder = tmp_path / "seed_0"
    recorder = DriftRecorder(spec, split, cfg, 0, 20, folder, device)
    with pytest.raises(ValueError, match="Incomplete"):
        epoch_rows(tmp_path)
    net, banks, history = train_seed(*args, on_epoch_end=recorder)
    assert torch.equal(torch.get_rng_state(), rng)
    assert history == expected_history
    torch.testing.assert_close(net.state_dict(), expected.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(
        banks["ema"].state_dict(), expected_banks["ema"].state_dict(), atol=0, rtol=0
    )
    assert [m.training for m in net.modules()] == [
        m.training for m in expected.modules()
    ]

    run = json.loads((folder / "metrics.json").read_text())
    rows = epoch_rows(tmp_path)
    assert len(rows) == len(run["epochs"]) == 5
    assert rows[0]["live"] is None
    assert rows[-1]["live"] == run["epochs"][-1]["accuracy"]["live"]
    first = run["epochs"][0]
    assert first["since_previous"] is None and first["active"] == 0
    assert set(first["accuracy"]) == {"direct"}
    ready = run["epochs"][run["frozen_epoch"] - 1]
    assert ready["accuracy"]["live"] == ready["accuracy"]["frozen"]
    assert ready["accuracy"]["stale_examples"] == ready["accuracy"]["fresh_examples"]
    for row in run["epochs"]:
        blob = torch.load(folder / f"epoch_{row['epoch']:02d}.pt", weights_only=True)
        assert sum(s["writes"] for s in row["slots"]) == row["writes"]["ema"]
        assert blob["anchors"].shape == (20, 64)
        assert blob["values"].size(0) == row["active"]
        assert blob["validation_embeddings"].size(0) == 40
        logits = torch.nn.functional.linear(
            blob["validation_embeddings"],
            blob["head"]["fc.weight"],
            blob["head"]["fc.bias"],
        )
        assert torch.equal(logits.argmax(1), blob["predictions"]["direct"])
        for name, pred in blob["predictions"].items():
            correct = int((pred == split.val_labels).sum())
            assert row["accuracy"][name] == correct / 40
    with pytest.raises(FileExistsError):
        DriftRecorder(spec, split, cfg, 0, 20, folder, device)

    results = replay(tmp_path)
    ready_epochs = range(run["frozen_epoch"], cfg["epochs"] + 1)
    assert len(results) == 4 * len(ready_epochs)
    assert {r["epoch"] for r in results} == set(ready_epochs)
    for r in results:
        live = rows[r["epoch"] - 1]["live"]
        assert r["beta"] == cfg["hopfield_beta"]
        assert r["accuracy"] == pytest.approx(
            live + (r["helped_vs_fixed"] - r["harmed_vs_fixed"]) / r["queries"]
        )


def test_centering_replay_matches_cosine_and_raw_value_readout():
    values = torch.tensor([[3.0, 1.0], [1.0, 5.0], [-1.0, -2.0]])
    queries = torch.tensor([[1.0, 2.0], [-2.0, 0.0], [1.0, 0.5]])
    labels = torch.tensor([0, 1, 0])
    center = torch.tensor([0.5, 1.0])
    warmup = {
        "center": center,
        "anchors": torch.tensor([[0.0, 2.0], [0.0, 1.0]]),
        "validation_labels": labels,
    }
    current = {
        **warmup,
        "anchors": torch.tensor([[2.0, 1.0], [1.0, -1.0]]),
        "validation_embeddings": queries,
        "values": values,
        "head": {"fc.weight": torch.eye(2), "fc.bias": torch.tensor([0.5, -0.5])},
    }
    cfg = {
        "hopfield_beta": 5.0,
        "hopfield_num_updates": 1,
        "normalization_epsilon": 1e-8,
    }

    def expected(origin, beta):
        scores = F.cosine_similarity(queries[:, None] - origin, values - origin, dim=-1)
        weights = (beta * scores).softmax(1)
        logits = weights @ values + current["head"]["fc.bias"]
        return logits.argmax(1), weights.amax(1).mean().item()

    recorded, _ = expected(center, 5.0)
    current["predictions"] = {"live": recorded}
    results = compare(warmup, current, cfg, betas=[10, 10])
    origins = {
        "uncentered": 0,
        "fixed": center,
        "fixed_anchors": torch.tensor([0.0, 1.5]),
        "current_anchors": torch.tensor([1.5, 0.0]),
    }
    assert len(results) == 8
    for row in results:
        beta = row["beta"]
        pred, peak = expected(origins[row["center"]], beta)
        baseline, _ = expected(center, beta)
        assert row["mean_top_weight"] == pytest.approx(peak)
        assert row["accuracy"] == int((pred == labels).sum()) / len(labels)
        assert row["helped_vs_fixed"] == int(
            ((pred == labels) & (baseline != labels)).sum()
        )
        assert row["harmed_vs_fixed"] == int(
            ((pred != labels) & (baseline == labels)).sum()
        )

    with pytest.raises(ValueError, match="positive"):
        compare(warmup, current, cfg, betas=[0])
    current["predictions"]["live"] = 1 - recorded
    with pytest.raises(ValueError, match="recorded live"):
        compare(warmup, current, cfg)
