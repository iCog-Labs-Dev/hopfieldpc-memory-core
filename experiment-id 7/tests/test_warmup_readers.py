"""Algebra, data isolation, and training-profile checks for the full warm-up experiment."""
from importlib import import_module
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_warmup import configuration, split_indices
from warmup_readers import DiceAnchoredReadout, DiceKernelFeatures, LearnedRoutingMatrix, LocalAffineReadout, ResidualRidgeFit

frozen = import_module("experiment-id 7.experiment")


def example():
    rng = torch.Generator().manual_seed(15)
    keys = torch.randn(4, 7, generator=rng, dtype=torch.float64)
    values = torch.randn(4, 6, generator=rng, dtype=keys.dtype)
    priors = torch.tensor([.1, .1, .3, .5], dtype=keys.dtype)
    return keys, values, frozen.DiceReader(keys, priors, values)


def test_full_warmup_schedule_and_split():
    args, cfg = configuration()
    settings = args.gass
    assert not args.quick and settings.bank_init == "warm-up" and settings.warmup_epochs == 1
    assert (cfg.epochs, cfg.batch_size, cfg.memory.initial_memories, cfg.memory.min_active_memories,
            cfg.memory.max_memories) == (20, 128, 20, 2, 80)
    assert (settings.window_size, settings.patience, settings.merge_cosine, settings.support_fraction,
            settings.min_child_mass, settings.edit_budget, settings.beta_r) == (256, 2, .9, .1, 1., 5, 80.)
    train, validation = split_indices()
    assert (len(train), len(validation), torch.cat((train, validation)).unique().numel()) == (55000, 5000, 60000)


def test_dice_kernel_embedding_preserves_fit_cross_terms():
    keys, _, dice = example()
    kernel = DiceKernelFeatures(dice, keys)
    rank = kernel.keys.shape[1]
    torch.testing.assert_close(kernel.keys @ kernel.keys.T / rank, dice.similarity(keys))
    q = keys * 2 - .5
    torch.testing.assert_close(kernel(q) @ kernel.keys.T / rank, dice.similarity(q))


def test_local_affine_satisfies_equality_constrained_normal_equations():
    keys, _, dice = example()
    reader = LocalAffineReadout(dice, keys, 3, .01, 16.)
    q = keys * 1.5
    slots, code = reader.coefficients(q)
    torch.testing.assert_close(code.sum(1), torch.ones_like(code[:, 0]))
    kernel = dice.similarity(keys)
    gram = kernel[slots[:, :, None], slots[:, None, :]]
    cross = dice.similarity(q).gather(1, slots)
    gradient = (gram @ code.unsqueeze(-1)).squeeze(-1) + .01 * code - cross
    torch.testing.assert_close(gradient - gradient[:, :1], torch.zeros_like(code))


def test_fitted_readers_zero_residual_and_convex_output():
    keys, values, dice = example()
    features = dice.similarity(keys)
    residuals = torch.zeros_like(keys) + .01
    corrected = ResidualRidgeFit(features, residuals).reader(dice, .01)(keys)
    torch.testing.assert_close(corrected.sigmoid(), keys.sigmoid() + .01)
    # Targets deliberately disagree with the initial highest-scoring key.
    targets = values.roll(1, 0)
    model = LearnedRoutingMatrix(dice, features, targets, 2)
    output = model(keys)
    assert (output >= values.amin(0) - 1e-8).all() and (output <= values.amax(0) + 1e-8).all()
    assert frozen.retrieval_kl(targets, output).mean() < frozen.retrieval_kl(targets, dice.read(keys, 80)).mean()


def test_anchored_kernel_reader_respects_simplex_and_reduces_its_objective():
    keys, _, original = example()
    values = torch.eye(len(keys), dtype=keys.dtype)
    dice = frozen.DiceReader(keys, original.log_priors.exp(), values)
    q = keys * 2. + 1.
    anchor = dice.read(q, 80)
    reader = DiceAnchoredReadout(dice, keys, .01, 64)
    code = reader(q)
    def cost(w):
        return (.5 * (w @ reader.gram * w).sum(1) - (dice.similarity(q) * w).sum(1)
                + .005 * (w - anchor).square().sum(1))
    assert (cost(code) <= cost(anchor) + 1e-10).all()
    torch.testing.assert_close(code.sum(1), torch.ones_like(code[:, 0]))
    assert code.min() >= 0


def test_suite_selects_validation_minima_and_audits_independent_values():
    suite = import_module("experiment-id 7.evaluate_warmup")
    keys, _, geometry = example()
    priors = geometry.log_priors.exp()
    values = keys.flip((0,))
    rng = torch.Generator().manual_seed(24)
    clean = torch.randn(32, keys.shape[1], generator=rng, dtype=keys.dtype)
    noisy = .75 * clean + .2
    families = suite.build_families({"keys": keys, "values": values, "priors": priors},
                                    clean[:20], noisy[:20], 0, 16.)
    selected, validation = suite.select_readers(families, noisy[20:], clean[20:])
    assert len(selected) == 14
    assert validation["matrix_keys_learned"]["selected"]["settings"]["key_rms"] > 0
    for choices in validation.values():
        assert choices["selected"]["kl"] == min(c["kl"] for c in choices["candidates"])
    for name in ("simplex_logits", "simplex_dice_kernel", "dice_anchored"):
        audit = suite.audit_matrix(selected[name], noisy[20:], clean[20:])
        assert audit["max_sum_error"] < 1e-8
        assert audit["reference_gap"]["mean"] < 1e-5
