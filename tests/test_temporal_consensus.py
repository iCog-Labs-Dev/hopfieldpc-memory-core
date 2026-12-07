import pytest
import torch

from hopfieldpc.gass import CompatibilityGatedHopfieldGASS, HopfieldGASS
from hopfieldpc.gass.consensus import ConsensusSettings
from hopfieldpc.gass.temporal import accumulate


def config(w, compact=False):
    return dict(
        mode="variance",
        confidence=0.55,
        min_distinct=2,
        min_fraction=0.5,
        min_power=0.001,
        max_rho=0.65,
        window=w,
        compact=compact,
    )


def anchors():
    return torch.tensor(
        [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]], dtype=torch.float64
    )


def evidence(e, p, ix, offset, w, move=None, replaced=None):
    x = p[ix] + torch.as_tensor(offset, dtype=p.dtype)
    r = torch.full((len(ix), len(p)), 0.05, dtype=p.dtype)
    r[torch.arange(len(ix)), ix] = torch.linspace(0.6, 0.95, len(ix), dtype=p.dtype)
    return accumulate(
        e,
        x,
        p,
        r,
        torch.ones(len(p), dtype=p.dtype),
        torch.zeros_like(p) if move is None else move,
        replaced,
        ConsensusSettings(**config(w)),
        1e-12,
    )


def test_distinct_unweighted_window_votes_and_one_use():
    p = anchors()
    b, d, e = evidence(None, p, [0, 1, 2, 3], [0.2, 0.1], 2)
    assert not b.any() and d["reason"] == "collecting" and d["batch_supported"] == 0
    ix = [0, 1, 2, 3] * 2
    offsets = [[0.2, 0.1]] * 4 + [[0.4, 0.3]] * 4
    b, d, e = evidence(e, p, ix, offsets, 2)
    assert d["duplicates_across"] == 4 and d["oldest_age"] == 1 and e is None
    torch.testing.assert_close(
        d["innovations"], p.new_tensor([[0.3, 0.2]]).expand_as(p)
    )
    torch.testing.assert_close(b, p.new_tensor([0.3, 0.2]))
    assert d["reason"] == "accepted" and d["counts"].tolist() == [2] * 4
    b, d, _ = evidence(e, p, ix, offsets, 2)
    assert d["duplicates_across"] == 0 and not b.any()


def test_stale_and_replaced_votes_are_cleared_before_decision():
    p = anchors()
    m = torch.zeros_like(p)
    m[1] = 2.0
    _, _, e = evidence(None, p, [0, 1, 2, 3], [0.2, 0.1], 2, move=m)
    _, d, _ = evidence(e, p + m, [0, 1, 2, 3], [0.21, 0.11], 2, replaced=0)
    assert d["discarded_votes"] == 2 and d["stale_slots"] == 1
    assert d["counts"].tolist() == [1, 1, 2, 2] and d["reason"] == "support"
    # The original state is reusable and cannot have been mutated in place.
    assert e.counts.tolist() == [1] * 4


@pytest.mark.parametrize("compact", [True, False])
def test_resume_partial_window_and_bonus_is_delayed_nonrecursive(compact):
    b = CompatibilityGatedHopfieldGASS(
        4,
        write_beta=100,
        uncertainty_aware=True,
        consensus=config(2, compact),
        min_mass=1000,
    )
    p = anchors()
    b.write(p)
    first = b.write(p + 0.2, freeze_layout=True, diagnostics=True)["consensus"]
    first["counts"].zero_()
    restored = HopfieldGASS.from_state_dict(b.state_dict())
    assert restored.window_evidence.sums.dtype == (
        torch.float32 if compact else torch.float64
    )
    for m in (b, restored):
        second = m.write(p + 0.25, freeze_layout=True, diagnostics=True)["consensus"]
        assert second["reason"] == "accepted" and not second["q_used"].any()
        assert m.window_evidence is None
        stored = m.shared_displacement.clone()
        d = m.write(p, freeze_layout=True, diagnostics=True)["consensus"]
        torch.testing.assert_close(d["q_used"], stored.square().mean().expand(4))
        assert not m.slot_process_noise.any() and not m.shared_displacement.any()
        assert not m.write(p, freeze_layout=True, diagnostics=True)["consensus"][
            "q_used"
        ].any()
    torch.testing.assert_close(b.read(p), restored.read(p))


def test_feasible_batch_quorum_keeps_an_absolute_minimum_and_exact_duplicates():
    p = anchors()
    b, d, e = evidence(None, p, [0, 0, 1, 1], [0.2, 0.2], 1)
    assert (
        e is None and not b.any() and d["required"] == 3 and d["duplicates_within"] == 2
    )
    _, _, e = evidence(None, p, [0, 1, 2], [0.0, 0.0], 2)
    _, d, _ = evidence(e, p, [0, 1, 2], [-0.0, -0.0], 2)
    assert d["duplicates_across"] == 3 and not d["slots"].numel()


def test_bad_window_checkpoint_is_rejected_and_diagnostics_are_external():
    b = CompatibilityGatedHopfieldGASS(4, uncertainty_aware=True, consensus=config(4))
    p = anchors()
    b.write(p)
    b.write(p + 0.2, freeze_layout=True)
    state = b.state_dict()
    state["window_evidence"]["sums"].zero_()
    assert b.window_evidence.sums.any()
    state["window_evidence"]["elapsed"] = 4
    with pytest.raises(ValueError):
        HopfieldGASS.from_state_dict(state)


def test_retention_veto_discards_partial_window_and_outgoing_forecast():
    b = CompatibilityGatedHopfieldGASS(4, uncertainty_aware=True, consensus=config(4))
    p = anchors()
    b.write(p)
    b.write(p + 0.15, freeze_layout=True)
    assert b.window_evidence is not None
    b.retention = (0.0, 0.0)
    d = b.write(p + 0.2, freeze_layout=True, diagnostics=True)
    assert not d["accepted"] and d["consensus"]["reason"] == "veto"
    assert b.window_evidence is None and not b.shared_displacement.any()
