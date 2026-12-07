import pytest
import torch

from hopfieldpc.gass import CompatibilityGatedHopfieldGASS, HopfieldGASS
from hopfieldpc.gass.consensus import (
    ConsensusSettings,
    estimate_shared,
    geometric_median,
)


def settings(mode="variance"):
    return dict(
        mode=mode,
        confidence=0.8,
        min_distinct=2,
        min_fraction=0.6,
        min_power=0.01,
        max_rho=0.65,
    )


def bank(mode="variance", **kwargs):
    return CompatibilityGatedHopfieldGASS(
        4, consensus=settings(mode), uncertainty_aware=True, write_beta=100, **kwargs
    )


def pattern():
    return torch.tensor(
        [[-2.0, -2.0], [2.0, -2.0], [-2.0, 2.0], [2.0, 2.0]], dtype=torch.float64
    )


def test_geometric_median_outlier_coincidence_and_equivariance():
    z = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [4.0, 0.0], [-4.0, 0.0]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(geometric_median(z), z[0])
    triangle = torch.tensor([[0.0, 0.0], [2.0, 0.0], [1.0, 3**0.5]], dtype=z.dtype)
    torch.testing.assert_close(geometric_median(triangle), triangle.mean(0))
    majority = torch.cat((z[:3], z[3:4]))
    torch.testing.assert_close(geometric_median(majority), z[0], atol=1e-6, rtol=0)
    torch.testing.assert_close(
        geometric_median(3 * majority.flip(0) + 2),
        2 + 3 * geometric_median(majority),
        atol=1e-10,
        rtol=1e-8,
    )


def test_unique_winners_equal_slot_influence_and_abstention():
    p = pattern()
    shift = p.new_tensor([0.3, 0.2])
    d = p.new_tensor([0.001, -0.001])
    x = torch.stack([p + shift + d, p + shift - d]).flatten(0, 1)
    r = torch.eye(4, dtype=p.dtype).repeat(2, 1)
    cfg = ConsensusSettings(**settings())
    b, info = estimate_shared(x, p, r, p.new_ones(4), cfg, 1e-12)
    torch.testing.assert_close(b, shift)
    assert info["reason"] == "accepted" and info["counts"].tolist() == [2] * 4
    # Many distinct votes for one outlying slot do not outweigh three other slots.
    extra = (
        p[0]
        + p.new_tensor([2.0, 0.0])
        + torch.arange(50, dtype=p.dtype)[:, None] * 0.001
    )
    b, _ = estimate_shared(
        torch.cat((x, extra)),
        p,
        torch.cat((r, r[:1].repeat(50, 1))),
        p.new_ones(4),
        cfg,
        1e-12,
    )
    torch.testing.assert_close(b, shift, atol=1e-6, rtol=0)
    for xx, rr in (
        (x[:1].repeat(128, 1), r[:1].repeat(128, 1)),
        (x, torch.full_like(r, 0.25)),
    ):
        b, info = estimate_shared(xx, p, rr, p.new_ones(4), cfg, 1e-12)
        assert info["reason"] == "support" and not b.any() and not len(info["slots"])


def test_first_influence_is_delayed_and_bonus_never_enters_base_recursively():
    b = bank()
    plain = CompatibilityGatedHopfieldGASS(4, uncertainty_aware=True, write_beta=100)
    p = pattern()
    for m in (plain, b):
        m.write(p)
    x = torch.cat((p + 0.30, p + 0.32))
    a = plain.write(x, freeze_layout=True, diagnostics=True)
    c = b.write(x, freeze_layout=True, diagnostics=True)
    torch.testing.assert_close(a["effective"], c["effective"])
    torch.testing.assert_close(b.centers, plain.centers)
    assert c["consensus"]["reason"] == "accepted"
    base = b.slot_process_noise.clone()
    shared = b.shared_displacement.clone()
    old = b.centers.clone()
    update = b.write(old, freeze_layout=True, diagnostics=True)
    torch.testing.assert_close(
        update["consensus"]["q_used"], base + shared.square().mean()
    )
    torch.testing.assert_close(
        b.slot_process_noise, 0.9 * base + 0.1 * (b.centers - old).square().mean(1)
    )
    assert not b.shared_displacement.any()
    assert (update["effective"].sum(1) <= 1 + 1e-12).all()


def test_prediction_uses_forecast_residuals_and_only_moves_supported_slots():
    b = bank("prediction")
    p = pattern()
    b.write(p)
    b.variances.fill_(0.2)
    shift = p.new_tensor([0.3, -0.1])
    b.shared_displacement = shift.clone()
    x = (p[0] + shift + 0.05).repeat(8, 1)
    s = b.dispersion.clone()
    out = b.write(x, freeze_layout=True, diagnostics=True)
    residual = (x[:, None] - p - shift).square().mean(2)
    torch.testing.assert_close(out["squared_residual"], residual)
    torch.testing.assert_close(
        out["compatibility"], (-0.5 * residual / (s + 0.2 + 1e-12)).exp()
    )
    torch.testing.assert_close(b.centers[1:], p[1:])
    torch.testing.assert_close(b.centers[0], p[0] + shift + out["gain"][0] * 0.05)
    assert not b.shared_displacement.any()


@pytest.mark.parametrize("mode", ["variance", "prediction", "both"])
def test_new_identity_exemption_checkpoint_and_cue_only_read(mode):
    cfg = settings(mode)
    b = CompatibilityGatedHopfieldGASS(
        3, consensus=cfg, uncertainty_aware=True, min_mass=1000
    )
    p = torch.tensor([[0.0], [1.0], [10.0]], dtype=torch.float64)
    b.write(p)
    b.shared_displacement.fill_(3.0)
    restored = HopfieldGASS.from_state_dict(b.state_dict())
    x = p.new_tensor([[1.0], [10.0], [20.0], [21.0]])
    for m in (b, restored):
        d = m.write(x, diagnostics=True)
        j = d["replaced"]
        assert j == 0 and d["consensus"]["q_used"][j] == 0
        torch.testing.assert_close(d["squared_residual"][:, j], (x[:, 0] - 21) ** 2)
        assert m.centers[j] == 21
    torch.testing.assert_close(b.read(p), restored.read(p))
    assert (
        sum(t.numel() for t in vars(b).values() if isinstance(t, torch.Tensor))
        == 3 * (1 + 3) + 1
    )
    empty = bank(mode)
    torch.testing.assert_close(b.shared_displacement, restored.shared_displacement)
    assert HopfieldGASS.from_state_dict(empty.state_dict()).shared_displacement is None
    with pytest.raises(ValueError):
        HopfieldGASS.from_state_dict(
            dict(b.state_dict(), shared_displacement=torch.ones(2))
        )


def test_duplicate_forecast_consumed_after_abstention_and_failure_is_atomic():
    b = bank("prediction")
    p = pattern()
    b.write(p)
    b.shared_displacement.fill_(0.15)
    saved = b.state_dict()
    with pytest.raises(FloatingPointError):
        b.write(torch.full_like(p, 1e250))
    torch.testing.assert_close(b.shared_displacement, saved["shared_displacement"])
    x = p[:1].repeat(24, 1)
    d = b.write(x, diagnostics=True, freeze_layout=True)
    assert d["consensus"]["reason"] == "support" and not b.shared_displacement.any()
    after = b.write(x, diagnostics=True, freeze_layout=True)
    assert not after["consensus"]["previous"].any()


def test_returned_forecast_cannot_mutate_persistent_state():
    b = bank("prediction")
    p = pattern()
    b.write(p)
    info = b.write(
        torch.cat((p + 0.3, p + 0.32)), freeze_layout=True, diagnostics=True
    )["consensus"]
    assert info["reason"] == "accepted"
    before = b.shared_displacement.clone()
    info["forecast"].zero_()
    info["candidate"].fill_(10.0)
    torch.testing.assert_close(b.shared_displacement, before)
