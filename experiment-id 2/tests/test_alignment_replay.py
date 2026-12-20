"""Offline replay checks using a known change of embedding coordinates."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alignment_replay import compare, replay_seed


def test_replay_uses_paired_anchors_and_checks_predictions(tmp_path):
    anchors = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    examples = torch.eye(2)
    source = {
        "anchors": anchors,
        "exemplars": examples,
        "values": examples.clone(),
        "center": torch.zeros(2),
        "validation_labels": torch.arange(2),
        "validation_embeddings": examples,
        "head": {"fc.weight": torch.eye(2), "fc.bias": torch.zeros(2)},
    }
    current = {
        **source,
        "anchors": anchors * 2 + 0.25,
        "exemplars": examples * 2 + 0.25,
        "predictions": {"stale_examples": torch.arange(2), "frozen": torch.arange(2)},
    }
    cfg = {
        "epochs": 2,
        "hopfield_beta": 5.0,
        "hopfield_num_updates": 1,
        "normalization_epsilon": 1e-8,
    }
    metadata = {
        "config": cfg,
        "seed": 3,
        "frozen_epoch": 1,
        "epochs": [{}, {}],
        "anchor_ids": [0, 1, 2, 3],
        "exemplar_ids": [4, 5],
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metadata))
    torch.save(source, tmp_path / "epoch_01.pt")
    torch.save(current, tmp_path / "epoch_02.pt")
    rows = replay_seed(tmp_path)
    assert len(rows) == 5
    assert all(r["seed"] == 3 and r["epoch"] == 2 for r in rows)
    methods = {r["method"]: r for r in rows}
    assert methods["unchanged"]["exemplar_rmse"] > 0
    assert methods["similarity"]["exemplar_rmse"] == pytest.approx(0)
    assert methods["similarity"]["scale"] == pytest.approx(2)
    assert methods["unchanged"]["frozen_ema_accuracy"] == 1

    # Exemplar targets are used for scoring only.
    altered = compare(source, {**current, "exemplars": examples * 5}, cfg)
    for old, new in zip(rows, altered):
        assert old["exemplar_rmse"] != new["exemplar_rmse"]
        for key in (
            "scale",
            "exemplar_accuracy",
            "frozen_ema_accuracy",
            "recentered_exemplar_accuracy",
            "recentered_frozen_ema_accuracy",
        ):
            assert old[key] == new[key]

    current["predictions"]["frozen"] = torch.tensor([1, 0])
    with pytest.raises(ValueError, match="recorded frozen"):
        compare(source, current, cfg)


def test_overlapping_anchor_and_exemplar_ids_rejected(tmp_path):
    (tmp_path / "metrics.json").write_text(
        json.dumps({"anchor_ids": [0, 1], "exemplar_ids": [1]})
    )
    with pytest.raises(ValueError, match="disjoint"):
        replay_seed(tmp_path)
