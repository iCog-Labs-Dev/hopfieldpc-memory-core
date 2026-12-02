"""Independent checks on the frozen reader, the Dice baseline, and the target-aware oracle."""
from importlib import import_module
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
benchmark = import_module("experiment-id 7.experiment")
from gass.geometry import AssociationGeometry
from hopfieldpc.gass.matrix import FrozenMatrixReader


def test_two_slot_reader_against_closed_form_and_gap():
    keys = torch.tensor([[0.], [1.]], dtype=torch.float64)
    priors = torch.tensor([.25, .75], dtype=keys.dtype)
    queries = torch.tensor([[-1.], [.3], [1.], [3.]], dtype=keys.dtype)
    tau = .17
    reader = FrozenMatrixReader(keys, priors, tau)
    right = ((queries[:, 0] + tau / priors[0]) / (1 + tau * priors.reciprocal().sum())).clamp(0, 1)
    optimum = torch.stack((1 - right, right), dim=1)
    code = reader.coefficients(queries, 90)
    torch.testing.assert_close(code, optimum)
    def objective(code):
        return .5 * ((code @ keys - queries).square().sum(1) + tau * (code.square() / priors).sum(1))
    early = reader.coefficients(queries, 1)
    assert (objective(early) - objective(optimum) <= reader.gap(queries, early) + 1e-12).all()


def test_duplicate_split_preserves_retrieved_values():
    keys = torch.tensor([[0., 2.], [1., 0.]], dtype=torch.float64)
    priors = torch.tensor([.4, .6], dtype=keys.dtype)
    values = torch.tensor([[.5], [2.]], dtype=keys.dtype)
    queries = torch.tensor([[0., 0.], [.5, 1.]], dtype=keys.dtype)
    original = FrozenMatrixReader(keys, priors, .025)
    split = FrozenMatrixReader(keys[[0, 0, 1]], priors.new_tensor([.1, .3, .6]), .025)
    split_values = values.new_tensor([[-1.], [1.], [2.]])
    torch.testing.assert_close(original.coefficients(queries, 128) @ values,
                               split.coefficients(queries, 128) @ split_values)


def test_oracle_recovers_in_hull_target_and_bounds_unreachable_target():
    values = torch.tensor([[-2., 1.], [2., -1.]], dtype=torch.float64)
    priors = values.new_tensor([.3, .7])
    targets = values.new_tensor([[1., -.5], [5., -2.5]])
    oracle, gaps = benchmark.oracle_blend(targets, values, priors)
    torch.testing.assert_close(oracle, torch.stack((targets[0], values[1])))
    assert gaps.max() < 1e-7


def test_cached_dice_matches_experiment6():
    args, _ = benchmark.configuration()
    rng = torch.Generator().manual_seed(5)
    keys, queries, values = [torch.randn(4, 8, generator=rng) for _ in range(3)]
    priors = torch.tensor([.1, .2, .3, .4])
    geometry = AssociationGeometry(args.gass, keys.shape[1])
    expected = (80 * geometry.read_similarity(queries, keys) + priors.log()).softmax(1) @ values
    torch.testing.assert_close(benchmark.DiceReader(keys, priors, values).read(queries, 80), expected)
