"""Read-only diagnostics for paired embeddings of fixed training examples."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def embedding_drift(
    previous: torch.Tensor, current: torch.Tensor
) -> dict[str, float | None]:
    """Compare matching rows [examples, dim] in the encoder's raw coordinates.

    The mean cosine excludes pairs containing a zero vector.
    The undefined_cosines field counts these pairs.
    Relative displacement is the Frobenius error divided by the old feature norm.
    """
    if previous.ndim != 2 or previous.shape != current.shape or not previous.numel():
        raise ValueError("Expected matching nonempty [examples, dim] embeddings.")
    if not previous.is_floating_point() or not current.is_floating_point():
        raise TypeError("Embeddings must be floating point.")
    x, y = previous.double(), current.double()
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Embeddings must be finite.")
    old_norm, new_norm = x.norm(dim=1), y.norm(dim=1)
    valid = (old_norm > 0) & (new_norm > 0)
    delta = y - x
    return {
        "mean_l2": delta.norm(dim=1).mean().item(),
        "rmse": delta.square().mean().sqrt().item(),
        "relative_l2": (delta.norm() / x.norm()).item() if x.norm() else None,
        "mean_cosine": F.cosine_similarity(x[valid], y[valid]).mean().item()
        if valid.any()
        else None,
        "undefined_cosines": int((~valid).sum()),
        "mean_norm_change": (new_norm - old_norm).mean().item(),
        "center_shift": delta.mean(dim=0).norm().item(),
    }
