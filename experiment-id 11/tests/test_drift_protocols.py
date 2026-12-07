import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_audit import Observer
from drift_challenges import synthetic_stream
from hopfield_writes import DRIFT_SETTINGS, selected_bank
from run_mnist import parse_args


def test_identical_observations_opposite_target_interpretations():
    p, drift = synthetic_stream(42, "abrupt")
    p2, interference = synthetic_stream(42, "persistent")
    assert torch.equal(p, p2)
    for (x, _), (z, _) in zip(drift, interference):
        assert torch.equal(x, z)
    assert not torch.equal(drift[-1][1], interference[-1][1])


def test_survival_and_attribution_denominators_and_ui_factory():
    p = torch.tensor([[0.0], [1.0], [10.0]])
    x = torch.tensor([[1.0], [10.0], [20.0], [21.0]])
    for layout in ("live", "frozen"):
        obs = Observer("bounded", layout, p, DRIFT_SETTINGS, p)
        obs.write(x, "distractors", sample=True)
        res = obs.result({"clean": p})
        stages = res["lineage"]["clean"]
        assert stages["initial"]["all"] == 1
        assert stages["actual"]["all"] == obs.trace[-1]["old_cue_id"]
        if layout == "frozen":
            assert not res["replacements"] and res["survivors"] == [0, 1, 2]
            assert stages["actual"]["evicted"] is None
            assert stages["birth_addresses_and_values"]["all"] == 1
        else:
            assert (
                res["survivors"] == [1, 2] and res["replacements"][0]["original"] == 0
            )
    assert (
        selected_bank(parse_args(["--hopfield-write", "bounded"])).q_max
        == DRIFT_SETTINGS["upper"]
    )
    assert not selected_bank(parse_args([])).global_soft_write
