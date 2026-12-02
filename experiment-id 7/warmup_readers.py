"""Matrix retrieval alternatives and train-only fitted readouts for frozen MNIST banks."""
import math

import torch

from gass.geometry import dice_loss_parts
from hopfieldpc.gass.matrix import FrozenMatrixReader, simplex_projection


class DiceReader:
    def __init__(self, keys, priors, values):
        self.keys = keys.sigmoid()
        self.norms = self.keys.square().sum(-1)
        self.log_priors = priors.log()
        self.values = values

    def similarity(self, queries):
        probabilities = queries.sigmoid()
        return dice_loss_parts(probabilities @ self.keys.T, probabilities.square().sum(-1, keepdim=True) + self.norms)

    def read(self, queries, beta):
        return (beta * self.similarity(queries) + self.log_priors).softmax(-1) @ self.values


class DiceKernelFeatures:
    """Finite feature map for the restriction of the Dice kernel to the key span."""
    def __init__(self, dice, keys):
        self.dice = dice
        gram = dice.similarity(keys).double()
        eigenvalues, basis = torch.linalg.eigh((gram + gram.T) * .5)
        keep = eigenvalues > 1e-7 * eigenvalues[-1]
        root = eigenvalues[keep].sqrt()
        scale = math.sqrt(len(root))
        # FrozenMatrixReader averages squared fit by dimension. Restore kernel units.
        self.keys = (basis[:, keep] * (root * scale)).to(keys)
        self.projection = (basis[:, keep] * (scale / root)).to(keys)

    def __call__(self, queries):
        return self.dice.similarity(queries) @ self.projection


class SimplexReadout:
    def __init__(self, keys, values, priors, transform, tau, steps):
        self.solver = FrozenMatrixReader(keys, priors, tau)
        self.transform = transform
        self.values = values
        self.steps = steps

    def __call__(self, queries):
        return self.solver.coefficients(self.transform(queries), self.steps) @ self.values


class LocalAffineReadout:
    """Signed affine reconstruction in the Dice feature space of nearby keys."""
    def __init__(self, dice, keys, count, ridge, bound):
        self.dice = dice
        self.gram = dice.similarity(keys)
        self.count = min(count, len(keys))
        self.penalty = ridge * torch.eye(self.count, device=keys.device, dtype=keys.dtype)
        self.bound = bound

    def coefficients(self, queries):
        matches, slots = self.dice.similarity(queries).topk(self.count, dim=1)
        gram = self.gram[slots[:, :, None], slots[:, None, :]]
        # ||phi(q)||^2 = 1. Solve the equality-constrained local ridge problem.
        offsets = gram - matches[:, :, None] - matches[:, None, :] + 1
        ones = torch.ones_like(matches).unsqueeze(-1)
        solution = torch.linalg.solve(offsets + self.penalty, ones).squeeze(-1)
        return slots, solution / solution.sum(1, keepdim=True)

    def __call__(self, queries):
        slots, weights = self.coefficients(queries)
        return torch.bmm(weights[:, None, :], self.dice.values[slots]).squeeze(1).clamp(-self.bound, self.bound)


class DiceAnchoredReadout:
    """Fit the query in Dice kernel space with an L2 penalty around its own β=80 Dice code."""
    def __init__(self, dice, keys, strength, steps, *, trace_bound=False):
        self.dice = dice
        self.gram = dice.similarity(keys)
        self.strength = strength
        self.steps = steps
        # A normalized Dice Gram is PSD with diagonal one, so its trace bounds its largest eigenvalue.
        self.lipschitz = (len(keys) if trace_bound else torch.linalg.eigvalsh(self.gram.double())[-1].to(keys)) + strength
        self.ranks = torch.arange(1, len(keys) + 1, device=keys.device, dtype=keys.dtype)

    @classmethod
    def for_key_learning(cls, keys, priors, values):
        return cls(DiceReader(keys, priors, values), keys, strength=1., steps=8, trace_bound=True)

    def coefficients(self, cross, steps):
        anchor = (self.dice.log_priors + 80 * cross).softmax(-1)
        code = anchor
        extrapolated = code
        for iteration in range(steps):
            gradient = extrapolated @ self.gram - cross + self.strength * (extrapolated - anchor)
            trial = extrapolated - gradient / self.lipschitz
            next_code = simplex_projection(trial, self.ranks)
            extrapolated = next_code + iteration / (iteration + 3) * (next_code - code)
            code = next_code
        return code

    def __call__(self, queries):
        return self.coefficients(self.dice.similarity(queries), self.steps) @ self.dice.values


def fit_matrix_keys(keys, priors, values, noisy, clean, seed, bound):
    """Backpropagate clean-target KL through eight coupled kernel-simplex iterations."""
    learned = torch.nn.Parameter(keys.detach().clone())
    optimizer = torch.optim.Adam([learned], lr=.01)
    targets = clean.sigmoid()
    generator = torch.Generator().manual_seed(53000 + seed)

    for _ in range(20):
        for ids in torch.randperm(len(noisy), generator=generator).split(512):
            ids = ids.to(noisy.device)
            output = DiceAnchoredReadout.for_key_learning(learned, priors, values)(noisy[ids])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(output, targets[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                learned.clamp_(-bound, bound)
    learned = learned.detach()
    if not learned.isfinite().all():
        raise ArithmeticError("Nonfinite learned matrix keys.")
    return learned


class LearnedRoutingMatrix:
    """Train a linear correction to Dice slot logits while retaining a convex value read."""
    def __init__(self, dice, features, targets, seed):
        self.dice = dice
        self.center = features.mean(0)
        self.scale = features.std(0, unbiased=False).clamp_min(1e-5)
        standardized = (features - self.center) / self.scale
        n = features.shape[1]
        weights = features.new_zeros(n, n, requires_grad=True)
        bias = features.new_zeros(n, requires_grad=True)
        optimizer = torch.optim.AdamW([weights, bias], lr=.003, weight_decay=.01)
        generator = torch.Generator().manual_seed(51000 + seed)
        base_logits = 80 * features + dice.log_priors
        probabilities = targets.sigmoid()
        for _ in range(20):
            for ids in torch.randperm(len(targets), generator=generator).split(512):
                ids = ids.to(features.device)
                slot_logits = base_logits[ids] + standardized[ids] @ weights + bias
                readout = slot_logits.softmax(-1) @ dice.values
                loss = torch.nn.functional.binary_cross_entropy_with_logits(readout, probabilities[ids])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        self.weights, self.bias = weights.detach(), bias.detach()

    def __call__(self, queries):
        features = self.dice.similarity(queries)
        logits = 80 * features + self.dice.log_priors + (features - self.center) / self.scale @ self.weights + self.bias
        return logits.softmax(-1) @ self.dice.values


class ResidualRidgeFit:
    """Sufficient statistics for probability-residual ridge with a free intercept."""
    def __init__(self, features, residuals):
        self.center = features.mean(0)
        self.scale = features.std(0, unbiased=False).clamp_min(1e-5)
        self.offset = residuals.mean(0)
        inputs = ((features - self.center) / self.scale).double()
        self.gram = inputs.T @ inputs / len(inputs)
        self.cross = inputs.T @ (residuals - self.offset).double() / len(inputs)

    def reader(self, dice, penalty):
        regularized = self.gram + penalty * torch.eye(len(self.gram), device=self.gram.device, dtype=self.gram.dtype)
        weights = torch.linalg.solve(regularized, self.cross).to(self.center)

        def read(queries):
            features = (dice.similarity(queries) - self.center) / self.scale
            probabilities = queries.sigmoid() + self.offset + features @ weights
            return torch.logit(probabilities.clamp(1e-6, 1 - 1e-6))
        return read
