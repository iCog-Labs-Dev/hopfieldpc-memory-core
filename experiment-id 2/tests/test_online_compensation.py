"""Paired training and validation checks for online EMA compensation."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from centering_pairs import verify_seed
from compensation_report import epoch_rows
from datasets import get_dataset_spec, make_dataset_splits
from engine import train_seed
from multi_dataset_experiment import build_dataset_config
from online_centering import BETAS, CENTERS, CenteringComparison
from online_compensation import VARIANTS, OnlineComparison
from synthetic_helpers import synthetic_block_dataset


@pytest.fixture
def training_case():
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
        embed_dim=8,
        corruptions={"gaussian": [0.0, 0.2]},
    )
    return spec, split, cfg, torch.device("cpu")


def test_compensation_preserves_baseline_and_starts_after_enrollment(
    tmp_path, training_case
):
    spec, split, cfg, device = training_case
    _, banks, history = train_seed(spec, cfg, 0, split, device)
    rng = torch.get_rng_state()
    folder = tmp_path / "seed_0"
    experiment = OnlineComparison(spec, split, cfg, 0, 40, folder, device)
    experiment.train()
    assert torch.equal(rng, torch.get_rng_state())
    run = json.loads((folder / "metrics.json").read_text())
    rows = epoch_rows(tmp_path)
    assert rows[0]["method"] == "direct" and rows[0]["gaussian_auc"] is None
    last_ema = [row for row in rows if row["method"] == "ema"][-1]
    assert last_ema["gaussian_auc"] == run["robustness"]["gaussian"]["ema"]["auc"]
    start = run["reference_epoch"]
    assert 1 < start < cfg["epochs"]
    assert set(run["epochs"][0]["accuracy"]) == {"direct"}
    for row, expected in zip(run["epochs"], history, strict=True):
        assert row["mean_loss"] == expected["mean_loss"]
        assert row["writes"]["ema"] == expected["writes"]["ema"]
        assert ("corrections" in row) == (row["epoch"] > start)
        if row["epoch"] <= start + 1:
            assert len(set(row["writes"].values())) == 1
        if row["epoch"] > start:
            assert row["corrections"]["adaptive_center"]["mean_displacement"] == 0
            assert row["corrections"]["update_aware"]["center_shift"] == 0
            assert row["before"]["ema"] == row["accuracy"]["ema"]
        if row["epoch"] == start + 1:
            assert (
                row["accuracy"]["adaptive_center"]
                == row["accuracy"]["read_only_center"]
            )

    last = torch.load(folder / "epoch_05.pt", weights_only=True)
    torch.testing.assert_close(
        last["banks"]["ema"], banks["ema"].state_dict(), rtol=0, atol=0
    )
    for name in VARIANTS:
        if name in ("adaptive_center", "combined"):
            torch.testing.assert_close(
                last["banks"][name]["center"], last["anchors"].mean(0)
            )
        else:
            torch.testing.assert_close(
                last["banks"][name]["center"], banks["ema"].center
            )
        curve = run["robustness"]["gaussian"][name]["accuracies"]
        assert len(curve) == 2 and curve[0] == run["epochs"][-1]["accuracy"][name]


def test_online_centers_and_beta_match_individual_runs(tmp_path, training_case):
    spec, split, cfg, device = training_case
    folder = tmp_path / "seed_0"
    experiment = CenteringComparison(spec, split, cfg, 0, 40, folder, device)
    experiment.train()
    run = experiment.run
    start = run["reference_epoch"]
    states = [
        torch.load(folder / f"epoch_{epoch:02d}.pt", weights_only=True)
        for epoch in range(1, cfg["epochs"] + 1)
    ]
    rows = epoch_rows(tmp_path)
    last = {r["method"]: r for r in rows if r["epoch"] == cfg["epochs"]}
    assert len(last) == 9
    pairs = verify_seed(folder, run)
    assert len(pairs) == 6
    for pair in pairs:
        gain = last[pair["method"]]["accuracy"] - last[pair["baseline"]]["accuracy"]
        assert pair["accuracy_delta"] == pytest.approx(gain)
        assert pair["net_gain"] == pair["helped"] - pair["harmed"]
    for beta in BETAS:
        fixed, adaptive = f"fixed_b{beta}", f"adaptive_b{beta}"
        control = f"read_only_b{beta}"
        assert last[control]["writes"] is None
        assert last[control]["beta"] == beta
        assert torch.equal(
            states[start]["predictions"][adaptive],
            states[start]["predictions"][control],
        )
        for center in CENTERS:
            name = f"{center}_b{beta}"
            assert (last[name]["center"], last[name]["beta"]) == (center, beta)
            assert 0 < last[name]["mean_top_weight"] <= 1
            assert (
                last[name]["gaussian_auc"] == run["robustness"]["gaussian"][name]["auc"]
            )
            for epoch, data in enumerate(states, 1):
                initial = states[0]["banks"][fixed]["center"]
                if center == "uncentered":
                    expected = torch.zeros_like(initial)
                elif center == "adaptive" and epoch > start:
                    expected = data["anchors"].mean(0)
                else:
                    expected = initial
                assert torch.equal(data["banks"][name]["center"], expected)

        # A standalone training pass checks the beta used during admission.
        _, banks, history = train_seed(
            spec, {**cfg, "hopfield_beta": beta}, 0, split, device
        )
        torch.testing.assert_close(
            states[-1]["banks"][fixed], banks["ema"].state_dict(), rtol=0, atol=0
        )
        for epoch, baseline in zip(run["epochs"], history, strict=True):
            assert "fit_sec" not in epoch
            assert epoch["writes"][fixed] == baseline["writes"]["ema"]
            if epoch["epoch"] <= start + 1:
                assert epoch["writes"][adaptive] == epoch["writes"][fixed]
            else:
                assert epoch["corrections"][adaptive]["mean_displacement"] == 0

    with pytest.raises(ValueError, match="Unknown bank"):
        train_seed(spec, cfg, 0, split, device, uncentered_banks=frozenset({"missing"}))
    run["epochs"][-1]["accuracy"]["fixed_b5"] = -1
    with pytest.raises(ValueError, match="Could not reproduce fixed_b5"):
        verify_seed(folder, run)


def test_centering_resume_matches_uninterrupted_training(tmp_path, training_case):
    spec, split, cfg, device = training_case
    cfg.update(augment=True, epochs=8)

    def make(folder, *, resume=False, config=cfg):
        return CenteringComparison(
            spec, split, config, 0, 40, tmp_path / folder, device, resume=resume
        )

    reference = make("reference")
    reference.train()
    interrupted = make("experiment")
    save = interrupted._save_checkpoint

    def interrupt(state):
        save(state)
        if len(state["history"]) == 5:
            raise InterruptedError

    interrupted._save_checkpoint = interrupt
    with pytest.raises(InterruptedError):
        interrupted.train()
    with pytest.raises(FileExistsError):
        make("experiment")
    with pytest.raises(ValueError, match="settings"):
        make("experiment", resume=True, config={**cfg, "learning_rate": 0.02})

    torch.manual_seed(1234)
    resumed = make("experiment", resume=True)
    resumed.train()
    assert resumed.run["robustness"] == reference.run["robustness"]
    for epoch in range(6, cfg["epochs"] + 1):
        path = f"epoch_{epoch:02d}.pt"
        actual = torch.load(resumed.folder / path, weights_only=True)
        expected = torch.load(reference.folder / path, weights_only=True)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual = torch.load(resumed.checkpoint, weights_only=True)
    expected = torch.load(reference.checkpoint, weights_only=True)
    torch.testing.assert_close(actual["training"], expected["training"], atol=0, rtol=0)
    finished = make("experiment", resume=True)
    finished.train()
    assert len(finished.run["epochs"]) == cfg["epochs"]
    assert finished.run["robustness"] == reference.run["robustness"]
