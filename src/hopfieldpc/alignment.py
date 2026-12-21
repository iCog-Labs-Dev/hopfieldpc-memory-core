"""Least-squares alignment of paired encoder embeddings."""

from dataclasses import dataclass
from typing import Literal

import torch

AlignmentMode = Literal["translation", "scale", "orthogonal", "similarity"]


@dataclass(frozen=True)
class ProcrustesTransform:
    """Row-vector map T(x) = scale * (x - source_mean) @ rotation + target_mean."""

    source_mean: torch.Tensor
    target_mean: torch.Tensor
    rotation: torch.Tensor
    scale: float

    @torch.no_grad()
    def apply(self, values: torch.Tensor) -> torch.Tensor:
        """Transform a center [D] or a bank [N, D] without modifying the input."""
        if not isinstance(values, torch.Tensor) or not values.is_floating_point():
            raise TypeError("values must be a floating-point tensor.")
        if values.ndim not in (1, 2) or values.shape[-1] != self.source_mean.numel():
            raise ValueError("Expected values of shape [D] or [N, D] matching the fit.")
        if values.device != self.source_mean.device:
            raise ValueError("values and the fitted transform must share a device.")
        centered = values.double() - self.source_mean
        result = (centered @ self.rotation) * self.scale + self.target_mean
        result = result.to(values.dtype)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite transformed embedding.")
        return result


@torch.no_grad()
def fit_procrustes(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    mode: AlignmentMode = "similarity",
) -> ProcrustesTransform:
    """Fit a map from old to new embeddings of the same N anchors in row order.

    All modes match the means. 'scale' adds a positive scalar, 'orthogonal'
    adds an orthogonal matrix (reflections allowed), and 'similarity' fits
    both jointly. Parameters are estimated in float64 on the input device.

    Orthogonal fits require full-rank centered cross-covariance. Otherwise
    the map on unseen directions would depend on an arbitrary SVD basis.
    """
    if mode not in ("translation", "scale", "orthogonal", "similarity"):
        raise ValueError(f"Unknown alignment mode {mode!r}.")
    for anchors in (source, target):
        if not isinstance(anchors, torch.Tensor) or not anchors.is_floating_point():
            raise TypeError("Anchors must be floating-point tensors.")
    if source.ndim != 2 or source.shape != target.shape or not source.numel():
        raise ValueError("Expected matching nonempty [N, D] anchor matrices.")
    if source.device != target.device:
        raise ValueError("Anchor matrices must share a device.")
    if not torch.isfinite(source).all() or not torch.isfinite(target).all():
        raise ValueError("Anchors must be finite.")

    n, dim = source.shape
    x, y = source.double(), target.double()
    old_mean, new_mean = x.mean(0), y.mean(0)
    if not torch.isfinite(old_mean).all() or not torch.isfinite(new_mean).all():
        raise FloatingPointError("Nonfinite anchor mean.")
    rotation = torch.eye(dim, device=x.device, dtype=x.dtype)
    if mode == "translation":
        return ProcrustesTransform(old_mean, new_mean, rotation, 1.0)

    # A repeated non-binary decimal can round away from its mean.
    if (x == x[0]).all() or (y == y[0]).all():
        raise ValueError("Both anchor sets must have nonzero variation.")
    x, y = x - old_mean, y - new_mean
    # Normalize separately to keep the cross-product in range. Restore units
    # when computing the scale factor.
    x_max, y_max = x.abs().amax(), y.abs().amax()
    if not torch.isfinite(x_max) or not torch.isfinite(y_max):
        raise FloatingPointError("Nonfinite centered anchors.")
    x, y = x / x_max, y / y_max

    if mode in ("orthogonal", "similarity"):
        if n <= dim:
            raise ValueError("Orthogonal alignment requires at least D + 1 anchors.")
        u, singular_values, vh = torch.linalg.svd(x.T @ y, full_matrices=False)
        tolerance = dim * torch.finfo(x.dtype).eps * singular_values[0]
        if singular_values[-1] <= tolerance:
            raise ValueError("Rank-deficient anchor cross-covariance.")
        rotation = u @ vh
        correlation = singular_values.sum()
    else:
        correlation = (x * y).sum()

    scale = 1.0
    if mode in ("scale", "similarity"):
        fitted = (correlation / x.square().sum()) * (y_max / x_max)
        if not torch.isfinite(fitted) or fitted <= 0:
            raise ValueError("Alignment requires a finite positive scale.")
        scale = fitted.item()
    return ProcrustesTransform(old_mean, new_mean, rotation, scale)
