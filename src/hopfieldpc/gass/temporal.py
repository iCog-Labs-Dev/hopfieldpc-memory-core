"""Disjoint-block innovation statistics. Each confident input can vote once per block."""

from dataclasses import dataclass
from hashlib import blake2b
import math

import torch

from .consensus import decide_shared


@dataclass
class WindowEvidence:
    sums: torch.Tensor
    counts: torch.Tensor
    first: torch.Tensor
    travel: torch.Tensor
    seen: torch.Tensor
    elapsed: int
    rows: int

    @classmethod
    def empty(cls, centers, compact):
        k = len(centers)
        counts = torch.zeros(k, device=centers.device, dtype=torch.long)
        return cls(
            torch.zeros_like(
                centers, dtype=torch.float32 if compact else centers.dtype
            ),
            counts,
            counts.clone(),
            centers.new_zeros(k),
            torch.empty(0, 16, dtype=torch.uint8, device="cpu"),
            0,
            0,
        )

    def state_dict(self):
        return {
            k: v.detach().clone() if isinstance(v, torch.Tensor) else v
            for k, v in vars(self).items()
        }

    @classmethod
    def restore(cls, state, p, config):
        e = cls.empty(p, config.compact)
        if set(state) != set(vars(e)):
            raise ValueError("Incomplete temporal window")
        for name in ("sums", "counts", "first", "travel", "seen"):
            v = state[name]
            ref = getattr(e, name)
            shape_ok = (
                (v.ndim == 2 and v.shape[1] == 16)
                if name == "seen"
                else v.shape == ref.shape
            )
            if not shape_ok or v.dtype != ref.dtype or not v.isfinite().all():
                raise ValueError("Invalid temporal tensor")
            setattr(e, name, v.detach().to(ref.device).clone())
        e.elapsed, e.rows = state["elapsed"], state["rows"]
        if (
            type(e.elapsed) is not int
            or not 0 < e.elapsed < config.window
            or type(e.rows) is not int
            or e.rows < max(e.elapsed, len(e.seen))
            or e.counts.min() < 0
            or e.counts.sum() > len(e.seen)
            or (e.first < 0).any()
            or (e.first > e.elapsed).any()
            or ((e.first == 0) != (e.counts == 0)).any()
            or (e.travel < 0).any()
        ):
            raise ValueError("Invalid temporal counters")
        return e


def fresh_winners(rows, responsibility, threshold, seen, remember):
    conf, slot = responsibility.max(1)
    idx = (conf >= threshold).nonzero().flatten()
    unique, inv = torch.unique(rows[idx], dim=0, return_inverse=True)
    first = torch.full((len(unique),), len(rows), device=rows.device, dtype=torch.long)
    first.scatter_reduce_(0, inv, idx, reduce="amin")
    within = len(idx) - len(unique)
    if not remember:
        return unique, slot[first], seen, within, 0
    # Canonicalize signed zero so identical numeric vectors have the same fingerprint.
    raw = (
        unique.masked_fill(unique == 0, 0.0)
        .detach()
        .cpu()
        .contiguous()
        .numpy()
        .astype("<f8", copy=False)
    )
    previous = {bytes(row) for row in seen.numpy()}
    new = []
    keep = []
    for i, v in enumerate(raw):
        key = blake2b(v.tobytes(), digest_size=16).digest()
        if key not in previous:
            previous.add(key)
            new.append(key)
            keep.append(i)
    valid = torch.tensor(keep, device=rows.device, dtype=torch.long)
    if new:
        additions = torch.frombuffer(
            bytearray(b"".join(new)), dtype=torch.uint8
        ).reshape(-1, 16)
        seen = torch.cat((seen, additions))
    return unique[valid], slot[first[valid]], seen, within, len(unique) - len(keep)


def accumulate(old, rows, p, r, s, move, replaced, config, eps):
    # Never mutate the old state. A failed staged write must be retryable.
    e = old if old is not None else WindowEvidence.empty(p, config.compact)
    stale = (e.counts > 0) & (e.travel.square() > s.clamp_min(eps))
    reset = stale.clone()
    if replaced is not None:
        reset[replaced] = True
    sums = e.sums.masked_fill(reset[:, None], 0.0)
    counts = e.counts.masked_fill(reset, 0)
    first = e.first.masked_fill(reset, 0)
    travel = e.travel.masked_fill(reset, 0.0)
    x, slot, seen, within, across = fresh_winners(
        rows, r, config.confidence, e.seen, config.window > 1
    )
    n = torch.bincount(slot, minlength=len(p))
    sums.index_add_(0, slot, (x - p[slot]).to(sums.dtype))
    if not sums.isfinite().all():
        raise FloatingPointError("Temporal innovation sum overflow")
    step = e.elapsed + 1
    first = torch.where((counts == 0) & (n > 0), step, first)
    counts = counts + n
    eligible = counts >= config.min_distinct
    delta = sums[eligible].to(p.dtype) / counts[eligible, None]
    total = e.rows + len(rows)
    attainable = min(len(p), total // (step * config.min_distinct))
    required = max(3, math.ceil(config.min_fraction * attainable))
    ages = step - first[counts > 0]
    if step == config.window:
        forecast, info = decide_shared(
            counts, eligible, delta, s, config, eps, p[0], required
        )
        nxt = None
    else:
        forecast = torch.zeros_like(p[0])
        info = dict(
            counts=counts,
            slots=eligible.nonzero().flatten(),
            innovations=delta,
            fraction=float(eligible.sum()) / len(p),
            candidate=forecast,
            disagreement=None,
            rho=None,
            relative_power=None,
            reason="collecting",
        )
        travel = travel + torch.where(counts > 0, move.square().mean(1).sqrt(), 0.0)
        nxt = WindowEvidence(sums, counts, first, travel, seen, step, total)
    info.update(
        block_step=step,
        window=config.window,
        required=required,
        batch_supported=int((n >= config.min_distinct).sum()),
        batch_winners=int((n > 0).sum()),
        fresh_votes=len(slot),
        duplicates_within=within,
        duplicates_across=across,
        oldest_age=int(ages.max()) if len(ages) else 0,
        stale_slots=int(stale.sum()),
        discarded_votes=int(e.counts[reset].sum()),
        identity_reset=replaced,
        consensus_age_steps=step - 1,
    )
    return forecast, info, nxt
