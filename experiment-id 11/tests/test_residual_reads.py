import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_residual_reads import (
    LEVELS,
    calibrate,
    residual_reads,
    score_level,
    variance_gain,
)
from run_mnist import DigitModel, OnlineGASS


def fixture_bank():
    bank = OnlineGASS(3, retrieval="hopfield-corrected")
    bank.centers = torch.tensor([[-2., 0.], [1., 3.]], dtype=torch.float64)
    bank.R = 1.25
    rng = torch.Generator().manual_seed(19)
    clean = torch.randn(96, 2, generator=rng)
    damaged = clean + 0.5 * torch.randn(clean.shape, generator=rng)
    damaged[::3, 0] = 0.
    fit = calibrate(bank, clean[:32], clean[32:], damaged[32:], 8)
    return bank, clean, damaged, fit


def test_train_only_variances_and_fixed_gain_match_direct_calculation():
    bank, h, q, fit = fixture_bank()
    err = (h[:32, None].double() - bank.centers).square().mean(2)
    w = torch.softmax(-err * h.shape[1] / (2 * bank.R), 1)
    assert torch.allclose(fit["slot_signal"], (w * err).sum(0) / w.sum(0))
    assert fit["signal"].item() == pytest.approx((w * err).sum().item() / 32)
    d = bank.read(q[32:]).double() - q[32:]
    expected = (((h[32:].double() - q[32:]) * d).sum() / d.square().sum()).clamp(0., 1.)
    torch.testing.assert_close(fit["fixed_gain"], expected)


def test_known_clean_is_identity_and_unknown_reader_is_blind_to_level():
    bank, h, _, fit = fixture_bank()
    clean, clean_gains, estimated = residual_reads(bank, h, fit, LEVELS["clean"])
    severe, gains, other_estimated = residual_reads(bank, h, fit, LEVELS["severe"])
    for name in ("known_global", "known_local"):
        assert torch.equal(h, clean[name])
        assert (clean_gains[name] == 0).all()
        assert (gains[name] > 0).all()
        assert (gains[name] <= 1).all()
    torch.testing.assert_close(clean["full"], bank.read(h))
    assert torch.equal(severe["unknown"], clean["unknown"])
    assert torch.equal(estimated, other_estimated)
    assert (estimated >= 0).all()
    assert variance_gain(torch.tensor(0.), torch.tensor(0.)).item() == 0.


def test_classifier_geometry_and_paired_evaluation():
    bank, h, _, fit = fixture_bank()
    model = DigitModel("classification", 2).eval()
    x, labels = torch.zeros(len(h), 1, 28, 28), torch.arange(len(h)) % 10
    with torch.no_grad():
        level = score_level(model, bank, fit, h, x, labels, "standard", 42, 8)
    assert level["full_read_geometry"]["linearization_relative_rms_error"] < 1e-5
    assert level["full_read_geometry"]["linearized_vs_output_correlation"] == pytest.approx(1.)
    means = level["reads"]
    for metric in ("hidden_mse", "accuracy"):
        expected = means["unknown"][metric] - means["known_local"][metric]
        assert level["paired"]["unknown_minus_known_local"][metric]["delta"] == pytest.approx(expected)
