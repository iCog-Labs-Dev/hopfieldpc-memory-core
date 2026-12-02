"""Prior-weighted simplex inference on a frozen key bank."""
import math

import torch


def simplex_projection(rows, ranks):
    """Project rows onto the probability simplex, using cached ranks 1 through N."""
    ordered = rows.sort(dim=-1, descending=True).values
    threshold = ((ordered.cumsum(-1) - 1) / ranks).amax(-1, keepdim=True)
    return (rows - threshold).clamp_min(0)


def weighted_simplex_projection(rows, weights):
    """Project each row to the simplex in the diagonal metric diag(1/weights)."""
    order = (rows / weights).argsort(dim=-1, descending=True)
    ordered_rows = rows.gather(-1, order)
    ordered_weights = weights.expand_as(rows).gather(-1, order)
    thresholds = (ordered_rows.cumsum(-1) - 1) / ordered_weights.cumsum(-1)
    return (rows - thresholds.amax(dim=-1, keepdim=True) * weights).clamp_min(0)


class FrozenMatrixReader:
    """Solve proposal Eq. 8 with s_q = key dimension and a cached small Gram matrix."""

    @torch.no_grad()
    def __init__(self, keys, priors, tau):
        if keys.ndim != 2 or min(keys.shape) == 0 or priors.shape != (len(keys),):
            raise ValueError("Supply a nonempty key matrix and one prior per key.")
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("Regularization must be finite and positive.")
        if (not keys.is_floating_point() or keys.dtype != priors.dtype or keys.device != priors.device
                or not keys.isfinite().all() or not priors.isfinite().all() or not (priors > 0).all()
                or not torch.isclose(priors.sum(), priors.new_tensor(1.))):
            raise ValueError("Use finite floating keys and positive normalized priors on the same device and dtype.")
        self.priors = priors.detach().clone()
        self.tau = tau
        self.center = self.priors @ keys
        # Subtracting the same center from keys and queries preserves simplex fit.
        self.keys = keys - self.center
        self.gram = self.keys @ self.keys.T / keys.shape[1]
        root = self.priors.sqrt()
        scaled_gram = root[:, None] * self.gram * root[None, :]
        self.smoothness = torch.linalg.eigvalsh(scaled_gram.double())[-1].clamp_min(0).to(keys) + tau

    def _query_term(self, queries):
        return (queries - self.center) @ self.keys.T / self.keys.shape[1]

    @torch.no_grad()
    def coefficients(self, queries, steps):
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("Use a positive iteration budget.")
        fit = self._query_term(queries)
        code = self.priors.expand_as(fit)
        extrapolated = code
        for iteration in range(steps):
            # In the prior metric the regularizer contributes tau * extrapolated.
            gradient = (extrapolated @ self.gram - fit) * self.priors + self.tau * extrapolated
            next_code = weighted_simplex_projection(extrapolated - gradient / self.smoothness, self.priors)
            extrapolated = next_code + (iteration / (iteration + 3)) * (next_code - code)
            code = next_code
        return code

    def gap(self, queries, code):
        """Per-query Frank–Wolfe upper bound on the objective error for a feasible code."""
        gradient = code @ self.gram - self._query_term(queries) + self.tau * code / self.priors
        return ((gradient * code).sum(-1) - gradient.amin(-1)).clamp_min(0)
