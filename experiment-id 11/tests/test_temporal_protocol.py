import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_encoder_drift import coherence, measures
from temporal_streams import temporal_stream
from temporal_report import alignment
import temporal_study


def test_coherence_identity_zero_energy_and_equal_region_weighting():
    p = torch.tensor([[0.0], [0.0], [0.0], [4.0]], dtype=torch.float64)
    d = torch.tensor([[1.0], [1.0], [1.0], [-1.0]], dtype=p.dtype)
    z = measures(p, p + d, p[[0, 3]])
    assert z["samples"]["C"] == 0.25 and z["equal_regions"]["C"] == 0.0
    for k in ("samples", "equal_regions"):
        assert abs(z[k]["C"] + z[k]["U"] - 1) < 1e-12
    assert coherence(0 * d, torch.ones(4))["C"] is None
    assert measures(p, p + 1, p)["samples"]["C"] == 1


def test_sparse_drift_and_interference_are_exactly_observationally_matched():
    p, a = temporal_stream(42, "sparse")
    _, b = temporal_stream(42, "sparse_coordinated")
    assert len(p) == 8 and len(a) == 80
    assert all(torch.equal(x, y) for (x, _), (y, _) in zip(a, b))
    assert not torch.equal(a[-1][1], b[-1][1])


def test_alignment_uses_full_window_endpoints_and_scores_abstention_as_zero():
    trace = [
        {"step": 1, "reason": "collecting"},
        {"step": 2, "reason": "accepted", "forecast": [2.0, 0.0]},
        {"step": 3, "reason": "collecting"},
        {"step": 4, "reason": "support", "forecast": [0.0, 0.0]},
    ]
    panel = {
        "intervals": {
            "2": [
                {"end": 2, "samples": {"mean": [1.0, 0.0]}},
                {"end": 4, "samples": {"mean": [0.0, 2.0]}},
            ]
        }
    }
    score = alignment(trace, panel, 2, "samples")
    assert score["aligned"] == 1 and score["cosine"] == 1.0 and score["ratio"] == 2.0
    assert score["nmse"] == 1.0 and score["accepted_nmse"] == 1.0


def test_promotion_accepts_exactly_four_lost_ids_out_of_eighty(monkeypatch):
    arms = {}
    for layout in ("live", "frozen"):
        arms[layout + "/temporal_q4"] = dict(
            damaged_task=0.6, current_anchor_mse=0.8, trace=[{"old_cue_id": 0.875}]
        )
        arms[layout + "/feasible_q"] = dict(
            damaged_task=0.5, current_anchor_mse=1.0, trace=[{"old_cue_id": 0.925}]
        )
    data = {
        "capacity": 80,
        "tasks": {task: {"arms": arms} for task in ("classification", "autoencoder")},
    }
    monkeypatch.setattr(temporal_study, "load", lambda _: data)
    result = temporal_study.encoder_decision(["temporal_q4"])
    assert result["frozen/classification/temporal_q4"]["passed"]
    assert not result["frozen/autoencoder/temporal_q4"]["passed"]
