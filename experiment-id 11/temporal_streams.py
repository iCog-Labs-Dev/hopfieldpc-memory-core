"""Sparse-support challenges and independent training-only consensus calibration."""

from itertools import product
from statistics import mean
import math

import torch

from compatibility_study import image_rows, pixel_data, rng
from consensus_streams import geometry, stream
from hopfield_writes import bank_for, CONSENSUS_SETTINGS
from hopfieldpc.gass.consensus import ConsensusSettings, decide_shared
from hopfieldpc.gass.temporal import fresh_winners


CASES = (
    "sparse",
    "sparse_coordinated",
    "sparse_far",
    "repeat_blocks",
    "independent",
    "translation",
    "abrupt",
    "local",
    "rotation",
    "scaling",
    "opposing",
    "far",
    "coordinated",
    "old_shift",
    "old_unrelated",
)


def temporal_stream(seed, case):
    if case not in CASES[:5]:
        return stream(seed, case)
    p, basis = geometry(seed)
    g = rng(seed + 1600)
    offsets = torch.randn(p.shape, generator=g, dtype=p.dtype)
    offsets = offsets / offsets.norm(dim=1, keepdim=True)
    out = []
    for t in range(80):
        if t % 4 == 0:
            order = torch.randperm(len(p), generator=g)
        ix = order[2 * (t % 4) : 2 * (t % 4) + 2].repeat_interleave(4)
        z = 0.035 * torch.randn(len(ix), 4, generator=g, dtype=p.dtype)
        power = 0.11 * min(max(t - 7, 0), 40)
        sources = p + power * (offsets if case == "independent" else basis[2])
        target = sources if case in ("sparse", "independent") else p
        if case == "sparse_far":
            ix = torch.zeros_like(ix)
            sources = p + (2.5 if t >= 8 else 0) * basis[2]
        if case == "repeat_blocks":
            # Repeated copies across minibatches, with one vector per source. Even
            # after accumulating the population, no slot has two distinct vectors.
            z.zero_()
            sources = p + 0.65 * basis[2]
        out.append((sources[ix] + z, target))
    return p, out


def calibration():
    raw = pixel_data("mnist", True).data
    records = []
    for seed in (301, 302, 303):
        g = rng(seed)
        p = image_rows(raw[torch.randperm(len(raw), generator=g)[:80]]).double()
        bank = bank_for("gated", 80, 32, 0.25)
        bank.write(p)
        direction = torch.randn(784, generator=g, dtype=p.dtype)
        direction /= direction.square().mean().sqrt()
        for case, n, blend, amplitude, label in (
            ("stable", 16, 0.0, 0, False),
            ("stationary_noisy", 16, 0.3, 0, False),
            ("local", 2, 0.05, 0.12, False),
            ("partial_interference", 4, 0.1, 0.13, False),
            ("opposing", 12, 0.2, 0.12, False),
            ("duplicates", 16, 0, 0.12, False),
            ("modest_translation", 10, 0.2, 0.09, True),
            ("broad_translation", 16, 0.30, 0.12, True),
            ("ambiguous_translation", 12, 0.42, 0.15, True),
            ("sparse_translation", 7, 0.25, 0.10, True),
            ("coordinated_unrelated", 16, 0.30, 0.12, False),
        ):
            ix = torch.arange(n).repeat((64 + n - 1) // n)[:64]
            sign = (
                torch.where(ix % 2 == 0, 1.0, -1.0)
                if case == "opposing"
                else torch.ones(len(ix))
            )
            jitter = 0.025 * torch.randn(64, 784, generator=g, dtype=p.dtype)
            x = (
                (1 - blend) * p[ix]
                + blend * p[ix + 24]
                + amplitude * sign[:, None] * direction
                + jitter
            )
            if case == "duplicates":
                x = p[ix] + amplitude * direction
            q, keys, _ = bank._addresses(x)
            r = (32 * (q @ keys.T)).softmax(1)
            for conf in (0.35, 0.55, 0.8, 0.95):
                winners, j, *_ = fresh_winners(
                    x, r, conf, torch.empty(0, 16, dtype=torch.uint8), False
                )
                count = j.bincount(minlength=len(p))
                eligible = count >= 2
                sums = torch.zeros_like(p).index_add_(0, j, winners - p[j])
                delta = sums[eligible] / count[eligible, None]
                for frac in (0.125, 0.25, 0.5, 0.625):
                    cfg = ConsensusSettings("variance", conf, 2, frac, 0.15, 0.65)
                    _, res = decide_shared(
                        count,
                        eligible,
                        delta,
                        bank.dispersion,
                        cfg,
                        1e-12,
                        p[0],
                        max(3, math.ceil(frac * 32)),
                    )
                    records.append(
                        dict(
                            seed=seed,
                            case=case,
                            label=label,
                            confidence=conf,
                            fraction=frac,
                            accepted=res["reason"] == "accepted",
                            supported=len(delta),
                            reason=res["reason"],
                        )
                    )
            r0 = bank_for("consensus_q", 80, 32, 0.25)
            r0.write(p)
            d = r0.write(x, freeze_layout=True, diagnostics=True)["consensus"]
            records.append(
                dict(
                    seed=seed,
                    case=case,
                    label=label,
                    confidence=0.95,
                    fraction="original",
                    accepted=d["reason"] == "accepted",
                    supported=len(d["slots"]),
                    reason=d["reason"],
                )
            )
    trials = []
    for c, f in product((0.35, 0.55, 0.8, 0.95), (0.125, 0.25, 0.5, 0.625)):
        data = [r for r in records if (r["confidence"], r["fraction"]) == (c, f)]
        fp = mean(r["accepted"] for r in data if not r["label"])
        fn = mean(not r["accepted"] for r in data if r["label"])
        trials.append(dict(confidence=c, fraction=f, fp=fp, fn=fn, score=(fp + fn) / 2))
    best = min(
        trials, key=lambda t: (t["score"], t["fp"], -t["confidence"], -t["fraction"])
    )
    return dict(
        selected=dict(
            CONSENSUS_SETTINGS,
            confidence=best["confidence"],
            min_fraction=best["fraction"],
        ),
        trials=trials,
        observations=records,
    )
