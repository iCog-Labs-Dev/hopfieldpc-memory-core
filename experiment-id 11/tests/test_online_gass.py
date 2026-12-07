import sys
from pathlib import Path

import pytest
import torch

from hopfieldpc.functional import hopfield_retrieve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online_gass import OnlineGASS
from run_mnist import (
    DigitModel,
    corrupt,
    evaluate,
    evaluate_banks,
    parse_args,
    train,
    train_banks,
)


def matrix(rows):
    return torch.tensor(rows, dtype=torch.float64)


@pytest.mark.parametrize("profile", ["proposal", "legacy"])
def test_write_toggle_controls_kalman_and_drift_evidence_only(profile):
    clean, cue = matrix([[-0.5], [0.25]]), matrix([[-0.1], [0.2]])
    for soft in (True, False):
        bank = OnlineGASS(capacity=2, profile=profile, process_noise="local", global_soft_write=soft)
        bank.warm_start(matrix([[-1.], [1.]]), seed=2)
        views = torch.cat((clean, cue)) if profile == "legacy" else cue
        read, weights = bank._retrieve(views, bank.centers)
        torch.testing.assert_close(bank.read(views), read)
        expected = weights.reshape(-1, 2, 2).mean(0)
        if not soft:
            expected = torch.nn.functional.one_hot(expected.argmax(1), 2).double()
        update = bank.observe(clean, cue)
        torch.testing.assert_close(update["drift_weights"], expected)
        drift = matrix([0.1, 0.8])
        expected_q = torch.lerp(bank.slot_process_noise, expected.T @ drift / expected.sum(0), bank.drift_beta)
        bank.update_process_noise(drift, update)
        torch.testing.assert_close(bank.slot_process_noise, expected_q)


def test_gaussian_equals_norm_corrected_hopfield():
    centers = matrix([[-2, 1], [0, 0.5], [4, 3]])
    cues = matrix([[0, 0], [1, -3], [2, 4]])
    R = 2.7
    bank = OnlineGASS(initial_variance=R, profile="legacy")
    bank.centers = centers
    prior = -centers.square().sum(1) / (2 * R)
    corrected, weights = hopfield_retrieve(cues, centers, beta=1/R, log_prior=prior)
    gaussian, gaussian_weights = bank._retrieve(cues, centers)
    torch.testing.assert_close(corrected, gaussian)
    torch.testing.assert_close(weights, gaussian_weights)
    norm_corrected_bank = OnlineGASS(initial_variance=R, retrieval="hopfield-corrected")
    norm_corrected_bank.centers = centers
    torch.testing.assert_close(norm_corrected_bank.read(cues), gaussian)
    _, raw_weights = hopfield_retrieve(cues, centers, beta=1/R)
    torch.testing.assert_close(raw_weights[0], matrix([1/3] * 3))
    assert not torch.allclose(raw_weights[0], gaussian_weights[0])


@pytest.mark.parametrize("rule,action,selected_values,variances", [
    ("gaussian", "keep", [-1, 3], [0.4, 1.2]),
    ("hopfield-corrected", "keep", [-1, 3], [0.4, 1.2]),
    ("hopfield", "prune", [-1], [0.4]),
    ("hopfield-r", "spawn", [-1, 3, 1], [0.4, 1.2, 2]),
])
def test_retrieval_drives_selection_routing_and_write_guard(rule, action, selected_values, variances):
    R, Q = 2., 0.1
    bank = OnlineGASS(capacity=3, initial_variance=R, process_variance=Q, retrieval=rule, profile="legacy")
    original = matrix([[-1], [3]])
    bank.centers, bank.variances, bank.pending_seed = original.clone(), matrix([0.4, 1.2]), matrix([1])
    y, q = matrix([[-2], [1]]), matrix([[-0.5], [1]])
    cues = torch.cat((y, q))

    def reference(p):
        dot = cues @ p.T
        gaussian = -((cues[:, None] - p).square().sum(2)) / (2 * R)
        logits = {"gaussian": gaussian, "hopfield-corrected": gaussian,
                  "hopfield": dot, "hopfield-r": dot / R}[rule]
        w = logits.softmax(1)
        reads = w @ p
        return w, reads, (reads.reshape(2, *y.shape) - y).square().mean(2)

    _, old_reads, old_errors = reference(original)
    torch.testing.assert_close(bank.read(cues), old_reads)
    p = matrix(selected_values)[:, None]
    weights, _, errors = reference(p)
    r = weights.reshape(2, len(y), len(p)).mean(0)
    prior = matrix(variances) + Q
    posterior = (prior.reciprocal() + r.sum(0) / R).reciprocal()
    residual = y[:, None] - p
    moved = p + posterior[:, None] / R * (r[:, :, None] * residual).sum(0)
    proposed = reference(moved)[2].mean().item()
    update = bank.observe(y, q)
    assert update["action"] == action
    assert update["prewrite_clean_mse"] == pytest.approx(old_errors[0].mean().item())
    assert update["selected_loss"] == pytest.approx(errors.mean().item())
    assert update["proposed_loss"] == pytest.approx(proposed)
    accepted = proposed <= errors.mean().item()
    assert update["accepted"] == accepted
    torch.testing.assert_close(bank.centers, moved if accepted else p)
    torch.testing.assert_close(bank.variances, posterior if accepted else prior)
    assert bank.R == pytest.approx((R + (r[:, :, None] * residual.square()).sum().item() / y.numel()) / 2)


def test_seed_once_and_lean_two_step_stream():
    bank = OnlineGASS(capacity=1, process_variance=0)
    zero, one = matrix([[0]]), matrix([[1]])
    assert bank.observe(zero, zero) is None
    first = bank.observe(one, one)
    assert first["accepted"] and first["examples"] == 1
    assert first["prewrite_clean_mse"] == 1
    assert first["proposed_loss"] == 0.25
    assert bank.centers.item() == bank.variances.item() == 0.5
    second = bank.observe(zero, zero)
    assert (first["prewrite_clean_mse"] + second["prewrite_clean_mse"]) / 2 == 5 / 8


@pytest.mark.parametrize("capacity,retain,n,allowed", [
    (3, 2, 1, {"spawn"}),
    (3, 2, 2, {"spawn"}),
    (3, 2, 3, {"prune", "merge", "replace", "merge_and_add"}),
    (2, 2, 2, {"replace", "merge_and_add"}),
    (2, 1, 2, {"prune", "merge", "replace", "merge_and_add"}),
])
def test_slot_protection_preserves_eligible_edits(capacity, retain, n, allowed):
    bank = OnlineGASS(capacity=capacity, retain_slots=retain)
    bank.centers = torch.arange(n, dtype=torch.float64)[:, None]
    bank.pending_seed = matrix([n])
    _, edits = bank._candidates()
    assert {name for name, _ in edits} == allowed
    assert all(min(n, retain) <= len(indices) <= capacity for _, indices in edits)


def test_retaining_slots_preserves_keep_and_does_not_force_a_bad_spawn():
    bank = OnlineGASS(capacity=3, retain_slots=2, retrieval="hopfield", profile="legacy")
    bank.centers, bank.variances, bank.pending_seed = matrix([[0]]), matrix([1]), matrix([10])
    y = matrix([[0]])
    update = bank.observe(y, y)
    assert update["slots"] == 1 and update["action"] == "keep"
    bank.centers, bank.variances, bank.pending_seed = matrix([[0], [0]]), matrix([1, 1]), matrix([0])
    update = bank.observe(y, y)
    assert update["slots"] == 2 and update["action"] == "keep" and update["selected_loss"] == 0


def test_lean_harmful_write_rejected_with_predicted_variance():
    bank = OnlineGASS(process_variance=0.25, profile="legacy")
    bank.centers = matrix([[-1], [1]])
    bank.variances = matrix([1.75, 0.25])
    y = matrix([[0]])
    update = bank.observe(y, y)
    assert update["selected_loss"] == 0 < update["proposed_loss"]
    assert not update["accepted"]
    torch.testing.assert_close(bank.centers, matrix([[-1], [1]]))
    torch.testing.assert_close(bank.variances, matrix([2, 0.5]))


def test_two_view_write_matches_direct_equations_and_prewrite_R():
    p = matrix([[0, 0], [2, -1]])
    variances = matrix([0.4, 1.2])
    clean = matrix([[0.5, 0.5], [2, 1], [1, -1]])
    damaged = matrix([[0, 0.5], [0, 1], [-1, 0]])
    R, Q = 1.5, 0.2
    bank = OnlineGASS(initial_variance=R, process_variance=Q, profile="legacy")
    bank.centers, bank.variances = p.clone(), variances.clone()

    def reference(points):
        views, errors = [], []
        for cues in (clean, damaged):
            raw = torch.exp(-(cues[:, None] - points).square().sum(2) / (2 * R))
            a = raw / raw.sum(1, keepdim=True)
            views.append(a)
            errors.append(((a[:, :, None] * points).sum(1) - clean).square().mean(1))
        return torch.stack(views).mean(0), torch.stack(errors)

    r, errors = reference(p)
    torch.testing.assert_close(r.sum(), matrix(3))
    prior = variances + Q
    posterior = 1 / (1 / prior + r.sum(0) / R)
    residual = clean[:, None] - p
    moved = p + posterior[:, None] / R * (r[:, :, None] * residual).sum(0)
    accepted = reference(moved)[1].mean() <= errors.mean()
    report = bank.observe(clean.requires_grad_(), damaged)
    torch.testing.assert_close(bank.centers, moved if accepted else p)
    torch.testing.assert_close(bank.variances, posterior if accepted else prior)
    assert bank.R == pytest.approx((R + (r[:, :, None] * residual.square()).sum().item() / clean.numel()) / 2)
    assert report["prewrite_corrupted_mse"] == pytest.approx(errors[1].mean().item())
    torch.testing.assert_close(bank.pending_seed, clean[errors.mean(0).argmax()])
    assert not bank.centers.requires_grad and not bank.pending_seed.requires_grad


@pytest.mark.parametrize("points,cap,seed,targets,action", [
    ([0], 2, 10, [10], "spawn"),
    ([0], 1, 10, [10], "replace"),
    ([0, 0], 2, 0, [0], "prune"),
    ([-1, 1], 2, 10, [0], "merge"),
    ([-1, 1], 2, 10, [0, 10], "merge_and_add"),
    ([0], 1, 0, [0], "keep"),
])
def test_fresh_batch_structural_decisions(points, cap, seed, targets, action):
    bank = OnlineGASS(capacity=cap, process_variance=0, profile="legacy")
    bank.centers = matrix(points)[:, None]
    bank.variances = torch.arange(2, 2 + len(points), dtype=torch.float64)
    bank.pending_seed = matrix([seed])
    y = matrix(targets)[:, None]
    report = bank.observe(y, y)
    assert report["action"] == action
    assert 1 <= report["slots"] <= cap
    assert report["selected_loss"] <= report["prewrite_clean_mse"]
    if action == "prune":  # Stable tie deletes slot zero, retaining slot one's P = 3.
        assert bank.variances.item() == pytest.approx(0.75)
    if action in ("replace", "merge"):
        assert bank.variances.item() == pytest.approx(0.5)


def test_previous_batch_nominates_seed_and_singleton_batches_work():
    bank = OnlineGASS(capacity=1, process_variance=0)
    y = matrix([[0], [10]])
    first = bank.observe(y, y)
    assert first["examples"] == 1 and first["action"] == "keep"
    assert bank.centers.item() == 5 and bank.pending_seed.item() == 10
    next_y = matrix([[10]])
    second = bank.observe(next_y, next_y)
    assert second["prewrite_clean_mse"] == 25
    assert second["action"] == "replace" and second["selected_loss"] == 0


@pytest.mark.parametrize("task", ["autoencoder", "classification"])
def test_training_isolation_and_frozen_paired_evaluation(task):
    args = parse_args(["--epochs", "1", "--batch-size", "3", "--erase-prob", "0", "--noise-std", "0"])
    rng = torch.Generator().manual_seed(12)
    data = (torch.rand(7, 1, 28, 28, generator=rng), torch.arange(7))
    torch.manual_seed(5)
    model = DigitModel(task, 4)
    direct = DigitModel(task, 4)
    direct.load_state_dict(model.state_dict())
    bank = OnlineGASS(capacity=2)
    history = train(model, bank, data, args)
    train(direct, None, data, args)
    assert history[0]["scored_examples"] == 6
    for name, value in model.state_dict().items():
        assert torch.equal(value, direct.state_dict()[name])
    before = (bank.centers.clone(), bank.variances.clone(), bank.pending_seed.clone(), bank.R, bank.steps)
    metrics = evaluate(model, bank, data, args)
    assert metrics["clean"] == metrics["corrupted"]
    assert metrics["clean"]["hidden_mse"]["bypass"] == 0
    if task == "classification":
        histograms = metrics["predicted_digit_counts"]
        assert histograms["clean"] == histograms["corrupted"]
        assert sum(histograms["clean"]) == len(data[0])
    for old, new in zip(before[:3], (bank.centers, bank.variances, bank.pending_seed)):
        assert torch.equal(old, new)
    assert before[3:] == (bank.R, bank.steps)


def test_global_drift_only_affects_subsequent_predictions():
    bank = OnlineGASS(capacity=1, process_variance=0.5, process_noise="global", drift_beta=0.25)
    y = matrix([[0], [1]])
    first = bank.observe(y, y)
    assert first["mean_Q_used"] == 0.5
    centers, posterior, prev_R = bank.centers.clone(), bank.variances.clone(), bank.R
    bank.update_process_noise(matrix([0, 4]), first)
    assert bank.Q == pytest.approx(0.875)
    assert torch.equal(bank.centers, centers) and torch.equal(bank.variances, posterior) and bank.R == prev_R
    second = bank.observe(centers, centers)
    assert second["mean_Q_used"] == 0.875 and second["accepted"]
    torch.testing.assert_close(bank.variances, (1 / (posterior + 0.875) + 1 / prev_R).reciprocal())
    bank.update_process_noise(matrix([0]), second)
    assert bank.Q == pytest.approx(0.875 * 0.75)


def test_local_drift_weights_follow_selection_and_exclude_bootstrap():
    bank = OnlineGASS(capacity=2, process_variance=0.25, process_noise="local", drift_beta=1)
    y = matrix([[0], [10]])
    first = bank.observe(y, y)
    bank.update_process_noise(matrix([100, 2]), first)
    assert bank.Q == 51 and bank.slot_process_noise.tolist() == [2]
    y = matrix([[8], [10]])
    second = bank.observe(y, y)
    assert second["action"] == "spawn"
    assert second["mean_Q_used"] == (2 + 51) / 2
    expected = (second["drift_weights"].T @ matrix([1, 4])) / second["drift_weights"].sum(0)
    bank.update_process_noise(matrix([1, 4]), second)
    torch.testing.assert_close(bank.slot_process_noise, expected)
    assert bank.Q == 2.5
    before = bank.slot_process_noise.clone()
    empty_mass = {"drift_weights": matrix([[0, 1]]), "seeded": 0}
    bank.update_process_noise(matrix([8]), empty_mass)
    assert bank.slot_process_noise.tolist() == [before[0].item(), 8]


def test_local_prune_preserves_survivor_noise_and_seed_only_update():
    bank = OnlineGASS(capacity=2, process_noise="local", drift_beta=1, profile="legacy")
    y = matrix([[0]])
    seed_only = bank.observe(y, y)
    bank.update_process_noise(matrix([1]), seed_only)
    assert bank.slot_process_noise.tolist() == [1] and bank.Q == 1
    bank.centers, bank.variances = matrix([[0], [0]]), matrix([1, 1])
    bank.slot_process_noise, bank.pending_seed = matrix([2, 3]), matrix([0])
    report = bank.observe(y, y)
    assert report["action"] == "prune" and report["mean_Q_used"] == 3


def test_shuffling_reassigns_only_the_write_noise_and_uses_private_randomness():
    bank = OnlineGASS(process_noise="local", shuffle_seed=9)
    bank.centers, bank.variances = matrix([[-2], [0], [2]]), matrix([1, 1, 1])
    estimates = matrix([0.01, 1, 5])
    bank.slot_process_noise = estimates.clone()
    y = bank.centers.clone()
    state = torch.get_rng_state().clone()
    expected = estimates[torch.randperm(3, generator=torch.Generator().manual_seed(9))]
    assert not torch.equal(estimates, expected)
    write = bank.observe(y, y)
    mass = write["drift_weights"].sum(0)
    prior = 1 + expected
    posterior = (1 / prior + mass).reciprocal()
    torch.testing.assert_close(bank.variances, posterior if write["accepted"] else prior)
    assert write["mean_gain"] == pytest.approx((mass * posterior).mean().item())
    assert write["mean_Q_used"] == pytest.approx(estimates.mean().item())
    assert torch.equal(bank.slot_process_noise, estimates)
    assert torch.equal(state, torch.get_rng_state())


def test_matched_control_copies_current_write_and_capacity_contrast_is_paired():
    args = parse_args(["--epochs", "1", "--batch-size", "3", "--seed", "5"])
    data = (torch.rand(14, 1, 28, 28, generator=torch.Generator().manual_seed(7)), torch.arange(14) % 10)
    model = DigitModel("classification", 4)
    banks = {"local": OnlineGASS(4, process_noise="local"), "matched": OnlineGASS(1, process_noise="fixed"),
             "fixed": OnlineGASS(4, process_noise="fixed"), "local16": OnlineGASS(2, process_noise="local")}
    histories = train_banks(model, banks, data, args, mean_q_sources={"matched": "local"})
    assert histories["matched"][0]["step_mean_Q"] == histories["local"][0]["step_mean_Q"]
    assert histories["matched"][0]["global_Q_end"] != 0.01
    contrast = {"interaction": (("local", "matched"), ("fixed", "local16"))}
    _, delta = evaluate_banks(model, banks, data, args, contrasts=contrast)
    generator = torch.Generator().manual_seed(args.seed + 3)
    diffs = []
    with torch.no_grad():
        for x, labels in zip(data[0].split(3), data[1].split(3)):
            clean = model.encoder(x)
            cue = corrupt(clean, generator, args.erase_prob, args.noise_std)
            hit = {k: (model.head(b.read(cue)).argmax(1) == labels).double() for k, b in banks.items()}
            diffs.append(hit["local"] + hit["matched"] - hit["fixed"] - hit["local16"])
    diffs = torch.cat(diffs)
    mean, margin = diffs.mean().item(), (1.96 * diffs.std() / len(diffs)**0.5).item()
    assert delta["interaction"]["corrupted"]["accuracy"]["delta"] == pytest.approx(mean)
    assert delta["interaction"]["corrupted"]["accuracy"]["ci95"] == pytest.approx([mean-margin, mean+margin])


def test_shared_model_no_drift_and_three_way_paired_evaluation():
    args = parse_args(["--epochs", "2", "--batch-size", "3", "--seed", "27"])
    args.lr = 0  # Hold the encoder still despite changing images and writes.
    data = (torch.rand(8, 1, 28, 28, generator=torch.Generator().manual_seed(41)), torch.arange(8))
    model = DigitModel("classification", 3)
    banks = {mode: OnlineGASS(2, process_noise=mode, drift_beta=1) for mode in ("fixed", "global", "local")}
    histories = train_banks(model, banks, data, args)
    for rows in histories.values():
        assert all(row["encoder_drift_mse"] == 0 for row in rows)
        assert all(row["epoch1_probe"]["count"] == 7 for row in rows)
    assert banks["fixed"].Q == 0.01 and banks["global"].Q == 0 and banks["local"].Q == 0
    results, diffs = evaluate_banks(model, banks, data, args)
    for mode in ("global", "local"):
        for view in ("clean", "corrupted"):
            for key, stats in diffs[mode][view].items():
                a, b = results[mode][view][key], results["fixed"][view][key]
                assert a["bypass"] == b["bypass"]
                assert stats["delta"] == pytest.approx(a["memory"] - b["memory"])


def test_warm_start_handles_duplicate_training_vectors_and_preserves_initial_noise():
    bank = OnlineGASS(5)
    x = matrix([[0, 1], [0, 1], [2, 3]]).requires_grad_()
    bank.warm_start(x, 17)
    torch.testing.assert_close(bank.centers, x.detach()[[0, 2]])
    assert not bank.centers.requires_grad and bank.steps == 0
    assert torch.all(bank.variances == bank.R) and torch.all(bank.slot_process_noise == bank.Q)
    with pytest.raises(ValueError, match="empty bank"):
        bank.warm_start(x, 17)
    write = bank.observe(x, x)
    assert write["seeded"] == 0 and write["examples"] == len(x)
    bank.update_process_noise(torch.zeros(len(x)), write)
    assert (bank.slot_process_noise < 0.01).all()


def test_warmup_branches_skip_epoch_one_writes_then_receive_the_same_cues():
    args = parse_args(["--epochs", "2", "--batch-size", "3", "--capacity", "2"])
    data = (torch.rand(8, 1, 28, 28, generator=torch.Generator().manual_seed(4)), torch.arange(8))
    modes = {name: name for name in ("none", "delay", "cluster")}

    class RecordingBank(OnlineGASS):
        def __init__(self):
            super().__init__(args.capacity)
            self.cues = []

        def observe(self, clean, corrupted):
            self.cues.append(corrupted.clone())
            return super().observe(clean, corrupted)

    banks = {name: RecordingBank() for name in modes}
    history = train_banks(DigitModel("autoencoder", 4), banks, data, args, warmup_modes=modes)
    assert history["none"][0]["scored_examples"] == 7
    assert history["delay"][0]["slots_end"] == 0 and history["cluster"][0]["slots_end"] == 2
    for name in ("delay", "cluster"):
        assert history[name][0]["scored_examples"] == 0
        assert history[name][0]["global_Q_end"] == 0.01
        torch.testing.assert_close(torch.cat(banks[name].cues), torch.cat(banks["none"].cues[3:]))
    assert history["delay"][1]["scored_examples"] == 7
    assert history["cluster"][1]["scored_examples"] == 8
