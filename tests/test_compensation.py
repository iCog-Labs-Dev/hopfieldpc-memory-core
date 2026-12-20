"""Epoch-boundary changes to fixed-rate EMA banks."""

from copy import deepcopy

import pytest
import torch

from hopfieldpc import EMAOnlineBank, HybridOnlineBank, fit_procrustes
from hopfieldpc.compensation import EMAReference, compensate_ema


def write(bank, x, label, bootstrap=False):
    proposal = bank.plan_candidate(
        torch.tensor(x, dtype=torch.float32), label, bootstrap=bootstrap
    )
    bank.commit(proposal, example_id=bank.version, step=bank.version, epoch=1)
    return proposal.action


def ready_bank(alpha=0.25):
    bank = EMAOnlineBank(2, 2, 2, ema_alpha=alpha)
    bank.initialize_center(torch.zeros(2))
    write(bank, [1, 0], 0, True)
    write(bank, [0, 1], 1, True)
    return bank


def transform():
    anchors = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    return fit_procrustes(anchors, 2 * anchors.flip(1) + 3)


@pytest.mark.parametrize("alpha", [0.1, 0.25, 1.0])
def test_historical_correction_matches_transform_then_replay(alpha):
    bank = ready_bank(alpha)
    ref = EMAReference.capture(bank)
    fit = transform()
    expected = fit.apply(ref.values)
    for x in ([2, 0], [3, 0]):
        assert write(bank, x, 0) == "merge"
        expected[0] = (1 - alpha) * expected[0] + alpha * torch.tensor(x)
    assert write(bank, [-1, 0], 0) == "add"
    old = bank.snapshot()
    compensate_ema(bank, transform=fit, reference=ref, center=torch.ones(2))
    torch.testing.assert_close(bank.values[:2], expected)
    torch.testing.assert_close(bank.values[2], old.values[2])
    assert not bank.values[3].any()
    assert torch.equal(bank.center, torch.ones(2))
    assert torch.equal(bank.snapshot().entry_ids, old.entry_ids)
    assert torch.equal(bank.snapshot().labels, old.labels)
    assert bank.version == old.version + 1
    with pytest.raises(ValueError, match="another compensation"):
        compensate_ema(bank, transform=fit, reference=ref)


def test_global_correction_and_recenter_invalidate_pending_writes():
    bank = ready_bank()
    old = bank.snapshot()
    fit = transform()
    compensate_ema(bank, transform=fit)
    torch.testing.assert_close(bank.snapshot().values, fit.apply(old.values))
    assert torch.equal(bank.center, old.center)
    assert not bank.values[~bank.active].any()
    proposal = bank.plan_candidate(bank.values[0], 0)
    old = bank.snapshot()
    compensate_ema(bank, center=torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(bank.snapshot().values, old.values)
    with pytest.raises(ValueError, match="Stale"):
        bank.commit(proposal, example_id=0, step=0, epoch=2)


def test_invalid_correction_leaves_state_unchanged():
    bank = ready_bank()
    before = deepcopy(bank.state_dict())
    fit = transform()
    for center in [
        torch.full((2,), float("nan")),
        fit.apply(bank.values[0]),
        torch.ones(3),
    ]:
        with pytest.raises(ValueError):
            compensate_ema(bank, transform=fit, center=center)
        torch.testing.assert_close(bank.state_dict(), before)
    with pytest.raises(ValueError, match="match the bank"):
        compensate_ema(
            bank, transform=fit, reference=EMAReference.capture(ready_bank())
        )
    torch.testing.assert_close(bank.state_dict(), before)


def test_require_ready_ema_bank():
    with pytest.raises(ValueError, match="full class coverage"):
        compensate_ema(EMAOnlineBank(2), center=torch.zeros(2))
    with pytest.raises(ValueError, match="fixed-rate"):
        compensate_ema(HybridOnlineBank(2, method="hybrid"), center=torch.zeros(2))
