import pytest
import torch

from hopfieldpc.gass import CompatibilityGatedHopfieldGASS as Bank, HopfieldGASS


def vec(rows):
    return torch.tensor(rows, dtype=torch.float64)


def test_lagged_uncertainty_gate_and_pre_gate_innovation_when_plasticity_is_zero():
    anchors = vec([[-1.0, 0.0], [1.0, 0.0]])
    x = vec([[3.0, 1.0], [4.0, 2.0]])
    b = Bank(
        2,
        write_beta=3,
        uncertainty_aware=True,
        innovation_rate=0.2,
        q_min=0.001,
        min_mass=1000,
    )
    b.write(anchors)
    prior_s = b.dispersion.clone()
    prior_q = b.slot_process_noise.clone()
    d = b.write(x, freeze_layout=True, diagnostics=True)
    dist = (x[:, None] - anchors).square().mean(2)
    expected_c = torch.exp(-dist / (2 * (prior_s + prior_q + b.variance_floor)))
    torch.testing.assert_close(d["compatibility"], expected_c)
    torch.testing.assert_close(d["effective"], d["responsibility"] * expected_c)
    r = d["responsibility"]
    expected_b = 0.2 * ((r / r.sum(0)).T @ x - anchors)
    torch.testing.assert_close(b.innovation, expected_b)
    torch.testing.assert_close(
        b.slot_process_noise, 0.001 + expected_b.square().mean(1)
    )
    torch.testing.assert_close(b.centers, anchors)
    assert not b.variances.any() and not d["gain"].any()
    old_q = b.slot_process_noise.clone()
    second = b.write(x, freeze_layout=True, diagnostics=True)
    torch.testing.assert_close(
        second["compatibility"],
        torch.exp(-dist / (2 * (prior_s + old_q + b.variance_floor))),
    )
    assert torch.all(second["compatibility"] > d["compatibility"])


def test_gate_and_process_estimator_are_independent_and_bound_only_q():
    anchors = vec([[-2.0], [2.0]])
    x = vec([[4.0], [4.0]])
    banks = [
        Bank(2, uncertainty_aware=u, innovation_rate=e, q_max=m, min_mass=1000)
        for u, e, m in (
            (False, None, None),
            (True, None, None),
            (False, 0.5, None),
            (True, 0.5, None),
            (True, 0.5, 0.01),
        )
    ]
    outputs = []
    for b in banks:
        b.write(anchors)
        b.variances.fill_(0.25)
        b.write(x, freeze_layout=True)
        outputs.append(b.write(x, freeze_layout=True, diagnostics=True))
    torch.testing.assert_close(outputs[0]["compatibility"], outputs[2]["compatibility"])
    for i in (0, 1):
        assert banks[i].innovation is None and not banks[i].slot_process_noise.any()
    torch.testing.assert_close(banks[3].innovation, banks[4].innovation)
    torch.testing.assert_close(
        banks[4].slot_process_noise, banks[3].slot_process_noise.clamp_max(0.01)
    )
    assert torch.all(outputs[1]["compatibility"] > outputs[0]["compatibility"])
    assert outputs[3]["compatibility"][0, 1] > outputs[4]["compatibility"][0, 1]


def test_gradient_is_detached_checkpoint_resumes_and_old_checkpoint_loads():
    b = Bank(3, innovation_rate=0.2, q_min=0.001, q_max=0.1, uncertainty_aware=True)
    gen = torch.Generator().manual_seed(32)
    x = torch.randn(48, 7, generator=gen, requires_grad=True)
    b.write(x[:3])
    b.write(x[3:12])
    restored = HopfieldGASS.from_state_dict(b.state_dict())
    for batch in x[12:].split(6):
        for bank in (b, restored):
            bank.write(batch)
        for attr in (
            "centers",
            "variances",
            "slot_process_noise",
            "dispersion",
            "innovation",
        ):
            t = getattr(b, attr)
            assert not t.requires_grad
            torch.testing.assert_close(t, getattr(restored, attr))
    torch.testing.assert_close(b.read(x[:4]), restored.read(x[:4]))
    assert not b.read(x[:4]).requires_grad
    state = b.state_dict()
    with pytest.raises(ValueError):
        HopfieldGASS.from_state_dict(dict(state, innovation=torch.zeros(1, 7)))
    old = Bank(3)
    old.write(x[:3])
    old_state = old.state_dict()
    for name in ("innovation_rate", "uncertainty_aware", "q_min", "q_max"):
        del old_state["settings"][name]
    torch.testing.assert_close(
        HopfieldGASS.from_state_dict(old_state).read(x), old.read(x)
    )


def test_replacement_objective_matches_direct_coverage_and_resets_estimator():
    p = vec([[0.0], [1.0], [10.0]])
    x = vec([[1.0], [10.0], [20.0], [21.0]])
    b = Bank(3, innovation_rate=0.1, q_min=0.001, min_mass=1000)
    b.write(p)
    b.innovation.fill_(100.0)
    result = b.write(x, diagnostics=True)
    slot = result["replaced"]
    assert slot == 0
    replaced = p.clone()
    replaced[slot] = x[result["replacement"]["candidate_row"]]
    for key, centers in (("before", p), ("after", replaced)):
        cost = torch.cdist(torch.cat((x, p)), centers).square().amin(1).sum()
        assert result["replacement"][key] == pytest.approx(float(cost))
    assert result["replacement"]["after"] < result["replacement"]["before"]
    r = result["responsibility"][:, slot]
    delta = ((r / r.sum()) @ x) - replaced[slot]
    torch.testing.assert_close(b.innovation[slot], 0.1 * delta)
    assert result["gain"].sum() == 0


def test_guard_rejection_and_invalid_variances_leave_no_partial_innovation():
    b = Bank(2, retention=(0, 0), uncertainty_aware=True, innovation_rate=0.2)
    b.write(vec([[-1.0], [1.0]]))
    saved = b.state_dict()
    assert not b.write(vec([[0.0]]), freeze_layout=True, diagnostics=True)["accepted"]
    for name in (
        "centers",
        "variances",
        "slot_process_noise",
        "dispersion",
        "innovation",
    ):
        torch.testing.assert_close(b.state_dict()[name], saved[name])
    for opts in (
        {"innovation_rate": float("nan")},
        {"q_max": -1},
        {"innovation_rate": 0.1, "q_min": 1, "q_max": 0.5},
    ):
        with pytest.raises(ValueError):
            Bank(2, **opts)


def test_candidate_row_refers_to_the_original_minibatch_after_enrollment():
    b = Bank(3, innovation_rate=0.2, min_mass=1000)
    x = vec([[0.0], [1.0], [10.0], [1.0], [10.0], [20.0], [21.0]])
    info = b.write(x, diagnostics=True)
    assert info["enrolled"] == 3 and info["replaced"] == 0
    assert info["replacement"]["candidate_row"] == 6
    torch.testing.assert_close(b.centers[0], x[info["replacement"]["candidate_row"]])
