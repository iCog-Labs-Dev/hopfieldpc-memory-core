"""Epoch-boundary drift compensation for fixed-rate EMA memory."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .alignment import ProcrustesTransform
from .ema import EMAOnlineBank
from .kalman import HybridOnlineBank

EMABank = EMAOnlineBank | HybridOnlineBank


def _check_bank(bank: EMABank) -> None:
    if not isinstance(bank, EMAOnlineBank) and not (
        isinstance(bank, HybridOnlineBank) and bank.update_method == "ema"
    ):
        raise ValueError("Compensation requires fixed-rate EMA writes.")
    if not bank.ready:
        raise ValueError("The EMA bank must have full class coverage.")


def _counts(bank: EMABank) -> torch.Tensor:
    return bank.entry_ids.new_tensor(
        [e["accepted_exposure_count"] for e in bank.metadata]
    )


@dataclass(frozen=True)
class EMAReference:
    """Active values and cumulative exposure counts at the start of an interval."""

    bank: EMABank
    version: int
    values: torch.Tensor
    counts: torch.Tensor
    alpha: float

    @classmethod
    def capture(cls, bank: EMABank) -> EMAReference:
        _check_bank(bank)
        return cls(
            bank, bank.version, bank.snapshot().values, _counts(bank), bank.alpha
        )

    def correction(self, bank: EMABank, transform: ProcrustesTransform) -> torch.Tensor:
        """Move only the surviving share of the previous values, in stable ID order."""
        if bank is not self.bank or bank.alpha != self.alpha:
            raise ValueError("Reference must match the bank and its EMA rate.")
        counts = _counts(bank)
        if len(counts) < len(self.counts) or bank.version - self.version != int(
            counts.sum() - self.counts.sum()
        ):
            raise ValueError("Reference spans another compensation or a state reset.")
        merges = counts[: len(self.counts)] - self.counts
        if (merges < 0).any():
            raise ValueError("Exposure counts cannot decrease.")
        retained = (1.0 - self.alpha) ** merges.to(self.values.dtype)
        return retained[:, None] * (transform.apply(self.values) - self.values)


@torch.no_grad()
def compensate_ema(
    bank: EMABank,
    *,
    center: torch.Tensor | None = None,
    transform: ProcrustesTransform | None = None,
    reference: EMAReference | None = None,
) -> None:
    """Apply a center change, a prototype transformation, or both between batches.

    With a reference, correct only historical EMA contributions. New slots and
    writes within the interval retain their observed coordinates. Without a
    reference the transform acts on every current prototype. The center is
    independent of the value transform. A successful edit invalidates proposals.
    """
    _check_bank(bank)
    if transform is None and (reference is not None or center is None):
        raise ValueError(
            "Supply a transform for alignment or a center for recentering."
        )
    if center is not None and (
        not isinstance(center, torch.Tensor)
        or center.shape != bank.center.shape
        or not center.is_floating_point()
    ):
        raise ValueError("Expected a floating-point center of shape [dim].")
    new_center = bank.center if center is None else center.to(bank.center, copy=True)
    mask = bank.active
    values = bank.values[mask]
    if transform is not None:
        if reference is None:
            values = transform.apply(values)
        else:
            # Slots are allocated consecutively and never reused by the EMA bank.
            values[: len(reference.values)] += reference.correction(bank, transform)

    norms = (values - new_center).norm(dim=1)
    if not torch.isfinite(norms).all() or (norms <= bank.eps).any():
        raise ValueError("Compensation produced an invalid centered key.")
    if transform is not None:
        bank.values[mask] = values
    if center is not None:
        bank.center.copy_(new_center)
    bank.version += 1
