import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_masked_reads import (
    class_diagnostics,
    likelihood_weights,
    read_all,
    reconstruction_read,
    selective_read,
)
from compare_residual_reads import variance_gain
from run_mnist import DigitModel, OnlineGASS


def test_diagonal_mixture_posterior_and_missing_sentinel_invariance():
    p = torch.tensor([[1.0, 2.0], [4.0, -3.0]], dtype=torch.float64)
    s = torch.tensor([[1.0, 2.0], [4.0, 3.0]], dtype=torch.float64)
    nu = torch.tensor([1.0, 2.0], dtype=torch.float64)
    q = torch.tensor([[2.0, 0.0], [2.0, 500.0]], dtype=torch.float64)
    observed = torch.tensor([[True, False], [True, False]])
    w = likelihood_weights(p - q[:, None], s, nu, observed)
    densities = (
        torch.exp(-0.5 * (p[:, 0] - 2.0) ** 2 / (s[:, 0] + 1.0))
        / (s[:, 0] + 1.0).sqrt()
    )
    probs = densities / densities.sum()
    torch.testing.assert_close(w, probs.expand(2, -1))
    actual = selective_read(q, p, w, variance_gain(nu, s), observed)
    expected = torch.stack(
        ((probs * (2.0 + (p[:, 0] - 2.0) / (s[:, 0] + 1.0))).sum(), probs @ p[:, 1])
    )
    torch.testing.assert_close(actual, expected.expand(2, -1))
    empty = torch.zeros_like(observed)
    prior = likelihood_weights(p - q[:, None], s, nu, empty)
    torch.testing.assert_close(
        selective_read(q, p, prior, variance_gain(nu, s), empty),
        p.mean(0).expand(2, -1),
    )
    mixed = selective_read(q, p, w, variance_gain(nu * 0.0, s), observed)
    assert torch.equal(mixed[:, 0], q[:, 0])


def test_cue_only_results_ignore_external_mask_and_severity():
    bank = OnlineGASS(2, retrieval="hopfield-corrected")
    bank.centers = torch.tensor([[1.0, 4.0], [-1.0, 3.0]], dtype=torch.float64)
    cue = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    fit = {
        "diagonal": torch.ones_like(bank.centers),
        "slot_signal": torch.ones(2, dtype=torch.float64),
        "power": torch.tensor(1.0, dtype=torch.float64),
        "coef": torch.ones(10, dtype=torch.float64),
        "observed_coef": torch.ones(10, dtype=torch.float64),
    }
    mask = torch.ones_like(cue, dtype=torch.bool)
    zero = torch.tensor(0.0, dtype=torch.float64)
    a, _, _ = read_all(bank, cue, mask, zero, zero, zero, fit)
    b, _, _ = read_all(bank, cue, ~mask, zero + 2, zero + 5, zero + 4, fit)
    assert torch.equal(a["mask_blind"], b["mask_blind"])
    assert torch.equal(a["scalar_blind"], b["scalar_blind"])
    assert torch.equal(a["mask_known"], cue)
    assert not torch.equal(a["mask_known"], a["detected_known"])
    assert torch.equal(reconstruction_read(bank, cue, fit), a["scalar_blind"])
    assert torch.equal(
        reconstruction_read(bank, cue, fit, zero_fill=True), a["mask_blind"]
    )
    assert torch.equal(
        reconstruction_read(bank, cue, fit, observed=mask, observed_variance=0.0),
        a["mask_known"],
    )
    actual = cue != 0
    assert torch.equal(
        reconstruction_read(
            bank, cue.masked_fill(~actual, 100.0), fit, observed=actual
        ),
        a["mask_blind"],
    )


def test_logit_and_boundary_crossing_diagnostic():
    model = DigitModel("classification", 2).eval()
    with torch.no_grad():
        model.head.fc.weight.zero_()
        model.head.fc.bias.fill_(-10.0)
        model.head.fc.bias[:2].zero_()
        model.head.fc.weight[:2].copy_(torch.eye(2))
        clean = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        cue = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
        out = cue.flip(1)
        d = class_diagnostics(
            model,
            model.head(out),
            model.head(clean),
            model.head(cue),
            (out - clean).double(),
            torch.tensor([0, 1]),
        )
    assert d["lost"].tolist() == [True, False]
    assert d["recovered"].tolist() == [False, True]
    assert d["lost_gap_sum"].sum().item() == 2
    assert d["lost_shift_sum"].sum().item() == -4
    torch.testing.assert_close(
        d["logit_mse"], torch.tensor([0.8, 0.0], dtype=torch.float64)
    )
