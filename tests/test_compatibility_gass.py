import inspect
import math

import pytest
import torch

from hopfieldpc.gass import CompatibilityGatedHopfieldGASS as Bank, HopfieldGASS


def rows(x):
    return torch.tensor(x, dtype=torch.float64)


def same_state(left, right):
    for k, v in left.items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(v, right[k]), k
        else:
            assert v == right[k], k


def test_unrenormalized_augmented_responsibility_and_fractional_kalman_equations():
    b = Bank(3, write_beta=3.0, initial_scale=2.0, dispersion_rate=0.2, min_mass=0.001)
    p = rows([[-2.0, 0.0], [1.0, -1.0], [1.0, 1.0]])
    x = rows([[0.4, 0.2], [0.2, -0.3], [0.6, 0.1]])
    b.write(p)
    s = b.dispersion.clone()
    old_read = b.read(x)
    raw, keys, _ = b._addresses(x)
    r = (3 * (raw @ keys.T)).softmax(1)
    residual = (x[:, None] - p).square().mean(2)
    expected = r * (-residual / (2 * s)).exp()
    mass = expected.sum(0)
    mean = expected.T @ x / mass[:, None]
    noise = (expected * residual).sum(0) / mass
    gain = mass / (1 + mass)  # Fresh slots bootstrap prior from the first innovation.
    report = b.write(x.requires_grad_(), freeze_layout=True, diagnostics=True)
    torch.testing.assert_close(report["responsibility"], r)
    torch.testing.assert_close(
        report["responsibility"].sum(1), torch.ones(len(x)).double()
    )
    torch.testing.assert_close(report["effective"], expected)
    torch.testing.assert_close(report["novelty"], 1 - expected.sum(1))
    assert (expected >= 0).all() and (expected.sum(1) < 1).all()
    assert (mass > 0.001).all() and (report["movement"] > 0).all()
    torch.testing.assert_close(b.centers, p + gain[:, None] * (mean - p))
    torch.testing.assert_close(b.variances, (1 - gain) * noise)
    torch.testing.assert_close(b.dispersion, torch.lerp(s, noise, 0.2))
    torch.testing.assert_close(
        b.slot_process_noise, 0.1 * (b.centers - p).square().mean(1)
    )
    assert not b.centers.requires_grad and not torch.equal(old_read, b.read(x))


def test_novelty_underflow_and_no_meaningful_evidence_are_inert():
    b = Bank(2)
    b.write(rows([[-1.0], [1.0]]))

    def probe(x):
        bank = Bank.from_state_dict(b.state_dict())
        result = bank.write(rows([[x]]), freeze_layout=True, diagnostics=True)
        return bank, result

    _, near = probe(0.95)
    untouched, far = probe(1000.0)
    assert near["novelty"].item() < 0.2 < far["novelty"].item()
    assert far["effective"].sum() == 0
    same_state(b.state_dict(), untouched.state_dict())
    tiny, report = probe(6.0)
    assert 0 < report["mass"].max() < b.min_mass
    same_state(tiny.state_dict(), b.state_dict())


def test_weak_evidence_accumulates_and_cutoff_blocks_it():
    x = rows([[math.sqrt(2 * math.log(1000.0))]])
    for cutoff in (0.0, 0.1):
        b = Bank(1, cutoff=cutoff)
        b.write(rows([[0.0]]))
        b.dispersion.fill_(1.0)
        b.variances.fill_(1.0)
        initial = b.state_dict()
        b.write(x, freeze_layout=True)
        same_state(initial, b.state_dict())
        report = b.write(x.repeat(128, 1), freeze_layout=True, diagnostics=True)
        if cutoff:
            assert report["effective"].sum() == 0
            same_state(initial, b.state_dict())
        else:
            assert float(report["mass"]) == pytest.approx(0.128)
            assert b.centers[0, 0] > 0 and b.dispersion.item() > 1


def test_zero_dispersion_singleton_and_exact_measurements():
    b = Bank(1)
    b.write(rows([[0.0], [0.0]]))
    assert b.dispersion.item() == 0  # Wait for a real distance before estimating scale.
    b.write(rows([[2.0]]))
    assert 0 < b.centers.item() < 2 and b.dispersion.item() > 0
    q = b.slot_process_noise.clone()
    result = b.write(b.centers.clone(), diagnostics=True)
    assert result["R"].item() == 0 and result["gain"].item() == 1
    assert b.variances.item() == 0
    torch.testing.assert_close(b.slot_process_noise, 0.9 * q)


@pytest.mark.parametrize("initial_scale", [0.25, 1.0, 4.0])
def test_dispersion_initialization_and_replacement_alignment(initial_scale):
    b = Bank(3, initial_scale=initial_scale, min_mass=1000.0)
    base = HopfieldGASS(3)
    for v in (0.0, 1.0, 10.0):
        for bank in (b, base):
            bank.write(rows([[v]]))
    # The first two slots acquired spacing 1 during sequential enrollment.
    torch.testing.assert_close(b.dispersion, rows([1.0, 1.0, 81.0]) * initial_scale / 4)
    stream = rows([[1.0], [10.0], [20.0], [21.0]])
    previous = b.dispersion.clone()
    r = b.write(stream, diagnostics=True)
    h = base.write(stream, diagnostics=True)
    assert r["replaced"] == h["replaced"] == 0
    assert b.centers[0, 0] == 21
    torch.testing.assert_close(b.dispersion[1:], previous[1:])
    assert b.dispersion[0] == 121 * initial_scale / 4
    for bank in (b, base):
        info = bank.write(stream, freeze_layout=True, diagnostics=True)
        assert info["replaced"] is None


def test_retention_rejection_discards_all_local_state_and_cutoff_is_independent():
    b = Bank(2, retention=(0.0, 0.0))
    b.write(rows([[-1.0], [1.0]]))
    initial = b.state_dict()
    sample = rows([[0.0]])
    update = b.write(sample, freeze_layout=True, diagnostics=True)
    assert not update["accepted"] and update["guard"]["coverage_proposed"] > 0
    assert not update["movement"].any()
    same_state(initial, b.state_dict())
    other = Bank(2, gated=False, retention=(1.0, 1.0))
    other.write(initial["centers"])
    assert other.write(sample, freeze_layout=True, diagnostics=True)["accepted"]


def test_checkpoints_reader_and_numerical_failures_are_atomic():
    b = Bank(3, cutoff=0.05, retention=(0.2, 0.3))
    same_state(
        b.state_dict(), HopfieldGASS.from_state_dict(b.state_dict()).state_dict()
    )
    g = torch.Generator().manual_seed(42)
    for batch in torch.randn(120, 7, generator=g).split(8):
        result = b.write(batch, diagnostics=True)
        assert ((result["gain"] >= 0) & (result["gain"] <= 1)).all()
        for t in (b.variances, b.slot_process_noise, b.dispersion):
            assert t.isfinite().all() and (t >= 0).all()
    restored = HopfieldGASS.from_state_dict(b.state_dict())
    assert isinstance(restored, Bank)
    for bank in (restored, b):
        bank.write(rows([[0.2] * 7]))
    same_state(restored.state_dict(), b.state_dict())
    assert list(inspect.signature(b.read).parameters) == ["cue"]
    initial = b.state_dict()
    with pytest.raises(FloatingPointError):
        b.write(rows([[1e250] * 7]))
    same_state(initial, b.state_dict())
    with pytest.raises(ValueError):
        Bank.from_state_dict(dict(initial, dispersion=rows([-1.0, 0.0, 1.0])))
