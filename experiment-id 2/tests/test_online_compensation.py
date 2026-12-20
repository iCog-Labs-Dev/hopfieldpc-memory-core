"""Paired training and validation checks for online EMA compensation."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compensation_report import epoch_rows
from datasets import get_dataset_spec, make_dataset_splits
from engine import train_seed
from multi_dataset_experiment import build_dataset_config
from online_compensation import VARIANTS, OnlineComparison
from synthetic_helpers import synthetic_block_dataset


def test_compensation_preserves_baseline_and_starts_after_enrollment(tmp_path):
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
    device = torch.device("cpu")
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
