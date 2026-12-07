import math

import pytest
import torch
from torch.nn import functional as F

from hopfieldpc.gass import CompatibilityGatedHopfieldGASS, HopfieldGASS


def test_global_soft_write_uses_fractional_mass_and_preserves_read_rule():
    patterns = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
    cue = torch.zeros_like(patterns[:1])
    soft = HopfieldGASS(2, global_soft_write=True)
    soft.write(patterns)
    legacy = soft.state_dict()
    legacy.pop("global_soft_write")
    hard = HopfieldGASS.from_state_dict(legacy)
    assert not hard.global_soft_write
    torch.testing.assert_close(hard.read(cue), soft.read(cue))
    hard.write(cue)
    soft.write(cue.requires_grad_())
    # Each slot gets mass 1/2, R=1 and gain 1/3. Nearest-slot writing moves only one.
    torch.testing.assert_close(soft.centers, patterns * (2 / 3))
    torch.testing.assert_close(soft.variances, torch.full_like(soft.variances, 2 / 3))
    torch.testing.assert_close(soft.slot_process_noise, torch.full_like(soft.variances, 1 / 90))
    assert (hard.centers == patterns).sum() == 1
    assert not soft.centers.requires_grad
    restored = HopfieldGASS.from_state_dict(soft.state_dict())
    assert restored.global_soft_write
    for bank in (soft, restored):
        bank.write(patterns)
    torch.testing.assert_close(restored.centers, soft.centers)


def test_global_soft_write_routes_against_the_bank_after_replacement():
    bank = HopfieldGASS(3, global_soft_write=True)
    bank.write(torch.tensor([[0.], [1.], [10.]]))
    rows = torch.tensor([[1.], [10.], [20.], [21.]], dtype=torch.float64)
    # The coverage rule replaces slot 0 with 21 before Kalman evidence is computed.
    p = torch.tensor([[21.], [1.], [10.]], dtype=rows.dtype)
    query = F.normalize(rows - p.mean(0), dim=1)
    keys = F.normalize(p - p.mean(0), dim=1)
    weights = ((1.5 + math.log(3)) * (query @ keys.T)).softmax(1)
    mass = weights.sum(0)
    residual = rows[:, None] - p
    delta = (weights[:, :, None] * residual).sum(0) / mass[:, None]
    noise = (weights * residual.square().mean(2)).sum(0) / mass
    gain = mass / (1 + mass)  # First innovation for each slot seeds its prior to its noise.
    bank.write(rows)
    torch.testing.assert_close(bank.centers, p + gain[:, None] * delta)
    torch.testing.assert_close(bank.variances, gain * noise / mass)
    torch.testing.assert_close(bank.slot_process_noise, 0.1 * (gain[:, None] * delta).square().mean(1))


def test_tiny_soft_write_mass_preserves_existing_uncertainty():
    # With this dimension the competing responsibility is positive but subnormal
    # in float64. R / mass would overflow for the distant slot.
    x = torch.ones(58_000, dtype=torch.float64)
    bank = HopfieldGASS(2, global_soft_write=True)
    bank.write(torch.stack((-x, x)))
    bank.variances.fill_(1.)
    bank.write(x)
    torch.testing.assert_close(bank.variances, torch.ones_like(bank.variances))
    assert torch.isfinite(bank.centers).all()


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_first_pass_recovers_independent_signed_patterns(seed):
    gen = torch.Generator().manual_seed(seed)
    patterns = torch.randn(80, 96, generator=gen)
    bank = HopfieldGASS(80)
    for batch in patterns.split(7):
        bank.write(batch.requires_grad_())
    torch.testing.assert_close(bank.centers.float(), patterns)
    cues = patterns + 0.3 * torch.randn(patterns.shape, generator=gen)
    cues[torch.rand(cues.shape, generator=gen) < 0.4] = 0
    recalled = bank.read(cues.requires_grad_())
    assert not recalled.requires_grad and not bank.centers.requires_grad
    assert torch.equal(torch.cdist(recalled, patterns).argmin(1), torch.arange(80))
    assert (recalled - patterns).square().mean() < 0.01 * (
        cues - patterns
    ).square().mean()


@pytest.mark.parametrize("bank_type,settings", [(HopfieldGASS, {}), (CompatibilityGatedHopfieldGASS, {}),
    (CompatibilityGatedHopfieldGASS, {"innovation_rate": 0.2, "uncertainty_aware": True, "q_max": 0.1}),
    (CompatibilityGatedHopfieldGASS, {"uncertainty_aware":True,"consensus":dict(mode="prediction",confidence=.8,
          min_distinct=2,min_fraction=.5,min_power=.1,max_rho=.65)}),
    (CompatibilityGatedHopfieldGASS, {"uncertainty_aware": True, "consensus": dict(mode="variance",
         window=2, confidence=.8, min_distinct=2, min_fraction=.5, min_power=.01, max_rho=.65)})])
def test_same_static_update_as_official_jku_and_closed_form(bank_type, settings):
    Hopfield = pytest.importorskip("hflayers").Hopfield
    gen = torch.Generator().manual_seed(17)
    p = torch.randn(24, 13, dtype=torch.float64, generator=gen)
    bank = bank_type(len(p), **settings)
    bank.write(p)
    if bank_type is CompatibilityGatedHopfieldGASS:
        if bank.consensus:
            if bank.consensus.window:
                bank.write(p+.2, freeze_layout=True)
                bank.write(p+.21, freeze_layout=True)
            else:
                bank.write(torch.cat((p+.2,p+.21)),freeze_layout=True)
            assert bank.shared_displacement.any()
        bank.write(p + .05, freeze_layout=True)
        p = bank.centers
    # Out-of-bank queries include an ambiguous midpoint to exercise soft mixtures.
    cue = torch.cat(
        (torch.randn(20, 13, dtype=p.dtype, generator=gen), p.mean(0, keepdim=True))
    )
    center = p.mean(0)
    scale = (p - center).square().sum(1).mean().sqrt()

    def key(x):
        return F.normalize(F.pad((x - center) / scale, (0, 1), value=1.0), dim=-1)

    k, q = key(p), key(cue)
    beta = math.log((len(p) - 1) / 1e-4) / (torch.pdist(k).min().item() ** 2 / 2)
    reference = (
        Hopfield(
            stored_pattern_as_static=True,
            state_pattern_as_static=True,
            pattern_projection_as_static=True,
            normalize_stored_pattern=False,
            normalize_state_pattern=False,
            normalize_pattern_projection=False,
            normalize_stored_pattern_affine=False,
            normalize_state_pattern_affine=False,
            normalize_pattern_projection_affine=False,
            disable_out_projection=True,
            scaling=beta,
            update_steps_max=0,
        )
        .double()
        .eval()
    )
    assert sum(i.numel() for i in reference.parameters()) == 0
    weights = (beta * (q @ k.T)).softmax(1)
    assert ((weights.max(1).values > 0.5) & (weights.max(1).values < 0.95)).any()
    # Pad values for the static layer's head layout. The extra output is always zero.
    official = reference((k[None], q[None], F.pad(p, (0, 1))[None]))[0, :, :-1]
    torch.testing.assert_close(bank.read(cue), weights @ p, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(bank.read(cue), official, atol=1e-10, rtol=1e-10)


def test_read_only_no_input_skip_no_mask_assumption_and_reload():
    bank = HopfieldGASS(3)
    with pytest.raises(ValueError, match="Write"):
        bank.read(torch.zeros(4))
    patterns = torch.tensor([[0, 0, 4], [0, 2, 4], [0, 5, 4]])
    bank.write(patterns[[0, 0]])
    assert len(bank.centers) == 1
    bank.write(patterns)
    frozen = HopfieldGASS.from_state_dict(bank.state_dict())
    probes = torch.tensor([[20.0, 1.0, -9.0], [0.0, 3.0, 4.0]])
    prediction = bank.read(probes)
    torch.testing.assert_close(prediction[:, 0], torch.zeros(2))
    torch.testing.assert_close(prediction[:, 2], torch.full((2,), 4.0))
    assert torch.equal(bank.read(patterns).round().int(), patterns)
    torch.testing.assert_close(bank.read(probes[0]), prediction[0])
    bank.write(torch.tensor([[0.0, 2.2, 4.0], [0.0, 2.8, 4.0]]))
    assert not torch.equal(bank.centers, frozen.centers)
    assert (bank.slot_process_noise > 0).any() and (bank.variances > 0).any()
    assert torch.equal(frozen.read(probes), prediction)


def test_overflow_update_and_read_are_equivariant_to_coordinates():
    gen = torch.Generator().manual_seed(9)
    x = torch.randn(200, 8, dtype=torch.float64, generator=gen)
    rotation, _ = torch.linalg.qr(torch.randn(8, 8, dtype=x.dtype, generator=gen))

    def transform(t):
        return 3.7 * (t @ rotation) + 15

    a, b = HopfieldGASS(16), HopfieldGASS(16)
    for batch in x[:180].split(15):
        a.write(batch)
        b.write(transform(batch))
    assert len(a.centers) == len(b.centers) == 16
    torch.testing.assert_close(transform(a.read(x[180:])), b.read(transform(x[180:])))


def test_ambiguous_cues_cannot_reveal_which_pattern_was_erased():
    bank = HopfieldGASS(2)
    p = torch.tensor([[-1.0, 1.0], [1.0, 1.0]])
    bank.write(p)
    cue = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    torch.testing.assert_close(bank.read(cue), p.mean(0).expand_as(p))
    prior = bank.centers.clone()
    with pytest.raises(ValueError):
        bank.write(torch.tensor([[4.0, 5.0], [torch.nan, 1.0]]))
    assert torch.equal(bank.centers, prior)


def test_full_bank_acquires_separated_new_modes_after_representation_shift():
    gen = torch.Generator().manual_seed(51)
    bank = HopfieldGASS(16)
    bank.write(torch.randn(16, 32, generator=gen) * 0.01)
    moved = torch.randn(12, 32, generator=gen) + 15
    for _ in range(30):
        bank.write(moved)
    prediction = bank.read(moved)
    assert torch.equal(torch.cdist(prediction, moved).argmin(1), torch.arange(12))
    assert (prediction - moved).square().mean() < 0.005
