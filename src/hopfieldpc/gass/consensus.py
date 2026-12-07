"""Independent winner evidence for a shared, one-write displacement forecast."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class ConsensusSettings:
    mode: str
    confidence: float
    min_distinct: int
    min_fraction: float
    min_power: float
    max_rho: float
    strength: float = 1.0
    window: int = 0
    compact: bool = False

    def __post_init__(self):
        if self.mode not in ("variance", "prediction", "both"):
            raise ValueError("Unknown consensus mode")
        if (
            type(self.window) is not int
            or self.window not in (0, 1, 2, 4, 8, 16)
            or (self.window and self.mode != "variance")
        ):
            raise ValueError(
                "Temporal windows use variance mode and 1, 2, 4, 8 or 16 batches"
            )
        if type(self.compact) is not bool or (self.compact and not self.window):
            raise ValueError("Compact accumulation requires a temporal window")
        if not (0 < self.confidence <= 1 and 0 < self.min_fraction <= 1):
            raise ValueError("Confidence and population fraction must be in (0,1]")
        if type(self.min_distinct) is not int or self.min_distinct < 2:
            raise ValueError("At least two distinct observations per slot are required")
        if not all(
            math.isfinite(v) and v > 0
            for v in (self.min_power, self.max_rho, self.strength)
        ):
            raise ValueError("Consensus scales must be positive and finite")


def geometric_median(points):
    """Modified Weiszfeld iteration in rescaled coordinates, including coincident iterates."""
    if len(points) == 0:
        raise ValueError("The geometric median needs at least one point")
    origin = points.mean(0)
    offsets = points - origin
    scale = offsets.abs().amax()
    if scale == 0:
        return origin
    x = offsets / scale
    y = torch.zeros_like(origin)
    for _ in range(80):
        diff = x - y
        distance = diff.norm(dim=1)
        coincident = distance <= 1e-12
        inv = torch.where(coincident, 0.0, distance.clamp_min(1e-12).reciprocal())
        direction = (diff * inv[:, None]).sum(0)
        norm = direction.norm()
        n_same = coincident.sum()
        if norm <= n_same or inv.sum() == 0:
            break
        step = (1 - n_same / norm) * direction / inv.sum()
        y = y + step
        if step.norm() <= 1e-7:
            break
    return origin + scale * y


def independent_evidence(rows, centers, responsibility, config):
    # Select one occurrence per distinct input without recomputing its address.
    unique, inverse = torch.unique(rows, dim=0, return_inverse=True)
    first = torch.full((len(unique),), len(rows), device=rows.device, dtype=torch.long)
    first.scatter_reduce_(
        0, inverse, torch.arange(len(rows), device=rows.device), reduce="amin"
    )
    confidence, winner = responsibility[first].max(1)
    keep = confidence >= config.confidence
    slot = winner[keep]
    counts = torch.bincount(slot, minlength=len(centers))
    weights = confidence[keep]
    mass = rows.new_zeros(len(centers)).index_add_(0, slot, weights)
    offsets = unique[keep] - centers[slot]
    sums = torch.zeros_like(centers).index_add_(0, slot, weights[:, None] * offsets)
    eligible = counts >= config.min_distinct
    return counts, eligible, sums[eligible] / mass[eligible, None]


def estimate_shared(rows, centers, responsibility, dispersion, config, eps):
    counts, eligible, delta = independent_evidence(
        rows, centers, responsibility, config
    )
    return decide_shared(
        counts,
        eligible,
        delta,
        dispersion,
        config,
        eps,
        centers[0],
        max(3, math.ceil(config.min_fraction * len(centers))),
    )


def decide_shared(counts, eligible, delta, dispersion, config, eps, template, required):
    fraction = len(delta) / len(counts)
    zero = torch.zeros_like(template)
    shared = zero
    disagreement = rho = relative_power = None
    candidate = zero
    if len(delta) < required:
        reason = "support"
    else:
        candidate = geometric_median(delta)
        power = candidate.square().mean()
        disagreement = (delta - candidate).square().mean(1).median()
        rho = disagreement / (power + eps)
        relative_power = power / dispersion[eligible].median().clamp_min(eps)
        if relative_power < config.min_power:
            reason = "small"
        elif rho > config.max_rho:
            reason = "disagreement"
        else:
            reason = "accepted"
            shared = candidate
    return shared, dict(
        counts=counts,
        slots=eligible.nonzero().flatten(),
        innovations=delta,
        fraction=fraction,
        candidate=candidate,
        disagreement=disagreement,
        rho=rho,
        relative_power=relative_power,
        reason=reason,
    )
