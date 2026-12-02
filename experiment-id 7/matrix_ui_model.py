"""Switchable Experiment 7 readouts on snapshots of the UI's adaptive GASS bank."""
import torch

from marc_mnist.model import BottleneckGASSVariant, GASSVariant
from mnist_reconstruction.model import build_sample_corruption
from warmup_readers import (DiceAnchoredReadout, DiceKernelFeatures, DiceReader, LearnedRoutingMatrix,
                            LocalAffineReadout, ResidualRidgeFit, SimplexReadout, fit_matrix_keys)


MATRIX_LABELS = {
    "simplex_logits": "Raw-logit matrix",
    "simplex_sigmoid": "Sigmoid matrix",
    "simplex_dice_kernel": "Dice-kernel matrix",
    "dice_anchored": "Dice-anchored matrix",
    "local_affine": "Local affine matrix",
    "learned_simplex": "Learned routing matrix",
    "matrix_keys_learned": "Matrix with learned keys",
    "residual_gass": "Residual ridge (GASS landmarks)",
    "residual_random": "Residual ridge (random landmarks)",
}


class EpochReaders:
    """Build only the requested heads. All fitting examples belong to the training window."""
    def __init__(self, bank, clean, noisy, seed, epoch):
        active = bank.mask
        self.keys, self.priors, self.values = (buf[active].detach() for buf in (bank.keys, bank.weights, bank.values))
        self.dice = DiceReader(self.keys, self.priors, self.values)
        self.bound = bank.cfg.logit_bound
        self.clean, self.noisy = clean, noisy
        self.seed, self.epoch = seed, epoch
        self.cache = {}

    def read(self, name, features):
        if name not in self.cache:
            self.cache[name] = self.build(name)
        return self.cache[name](features.flatten(1)).reshape_as(features)

    def build(self, name):
        # Fixed seed-0 validation presets from the full MNIST comparison.
        keys, values, priors, dice = self.keys, self.values, self.priors, self.dice
        if name == "simplex_logits":
            limit = self.bound
            return SimplexReadout(keys, values, priors, lambda q: q.clamp(-limit, limit), .05, 8)
        if name == "simplex_sigmoid":
            return SimplexReadout(keys.sigmoid(), values, priors, torch.sigmoid, 1e-6, 64)
        if name == "simplex_dice_kernel":
            kernel = DiceKernelFeatures(dice, keys)
            return SimplexReadout(kernel.keys, values, priors, kernel, 1e-5, 64)
        if name == "dice_anchored":
            return DiceAnchoredReadout(dice, keys, 1., 64)
        if name == "local_affine":
            return LocalAffineReadout(dice, keys, 8, .001, self.bound)
        if name == "matrix_keys_learned":
            with torch.enable_grad():
                learned = fit_matrix_keys(keys, priors, values, self.noisy, self.clean, self.seed, self.bound)
            return DiceAnchoredReadout.for_key_learning(learned, priors, values)
        if name == "learned_simplex":
            with torch.enable_grad():
                return LearnedRoutingMatrix(dice, dice.similarity(self.noisy), self.clean, self.seed)
        if name in ("residual_gass", "residual_random"):
            if name == "residual_random":
                generator = torch.Generator().manual_seed(72000 + self.seed)
                order = torch.randperm(len(self.clean), generator=generator)
                ids = order.repeat((len(keys) + len(order) - 1) // len(order))[:len(keys)]
                dice = DiceReader(self.clean[ids].clamp(-self.bound, self.bound), priors, values)
            fit = ResidualRidgeFit(dice.similarity(self.noisy), self.clean.sigmoid() - self.noisy.sigmoid())
            return fit.reader(dice, .001 if name == "residual_gass" else .01)
        raise ValueError(f"Unknown matrix reader {name!r}")


class SwitchableReadout:
    reader_name = "similarity"
    epoch_readers = None

    @torch.no_grad()
    def capture_reader_bank(self, images, cfg, device, epoch):
        if self.bank.ready:
            noisy = build_sample_corruption(images, "gaussian", .3, 61000 + self.seed)
            clean_features = self.training_embeddings(images, cfg, device)
            noisy_features = self.training_embeddings(noisy, cfg, device)
            self.epoch_readers = EpochReaders(self.bank, clean_features, noisy_features, self.seed, epoch)

    def finish_bank_epoch(self, images, cfg, device, epoch, score):
        report = super().finish_bank_epoch(images, cfg, device, epoch, score)
        self.capture_reader_bank(images, cfg, device, epoch)
        return report

    def retrieve_logits(self, features):
        name = self.reader_name
        self.last_reader_name = name
        if name == "similarity" or not self.bank.ready:
            return super().retrieve_logits(features)
        return self.epoch_readers.read(name, features)


class MatrixGASSVariant(SwitchableReadout, GASSVariant):
    """Read decoder-output logits with the chosen reader."""


class BottleneckMatrixGASSVariant(SwitchableReadout, BottleneckGASSVariant):
    """Read latent features with the chosen reader, then run the decoder."""
