"""Matched synthetic streams and training-only calibration for cross-slot votes."""

from itertools import product
from statistics import mean
import math

import torch

from compatibility_study import rng
from drift_challenges import synthetic_stream
from hopfield_writes import bank_for
from hopfieldpc.gass.consensus import ConsensusSettings, estimate_shared


CASES = (
    "translation",
    "local",
    "near",
    "far",
    "duplicates",
    "coordinated",
    "stationary",
    "rotation",
    "scaling",
    "opposing",
    "nonlinear",
    "abrupt",
    "reversal",
    "old_shift",
    "old_unrelated",
)


def geometry(seed):
    g = rng(seed)
    t = torch.arange(8, dtype=torch.float64) * math.pi / 4
    plane = torch.stack((3 * torch.cos(t), 3 * torch.sin(t), 0 * t, 0 * t), 1)
    basis = torch.linalg.qr(torch.randn(4, 4, generator=g, dtype=torch.float64))[0]
    return plane @ basis, basis


def stream(seed, case):
    if case.startswith("old_"):
        p, batches = synthetic_stream(
            seed, "abrupt" if case == "old_shift" else "persistent"
        )
        out = []
        for x, t in batches:
            target = p.clone()
            target[0] = t
            out.append((x, target))
        return p, out
    p, basis = geometry(seed)
    g = rng(seed + 700)
    ids = torch.arange(8).repeat_interleave(6)
    direction = basis[2]
    out = []
    for step in range(30):
        t = max(0, step - 4)
        shift = 0.26 * min(t, 16) * direction
        target = p.clone()
        sources = p.clone()
        ix = ids
        noise = 0.045 * torch.randn(48, 4, dtype=p.dtype, generator=g)
        if t:
            if case in ("translation", "coordinated"):
                sources = p + shift
                if case == "translation":
                    target = sources
            elif case == "local":
                target[0] += shift
                sources = target
            elif case in ("near", "far", "duplicates"):
                ix = torch.zeros_like(ids)
                sources[0] += (0.65 if case == "near" else 2.6) * direction
                if case == "duplicates":
                    noise.zero_()
            elif case == "rotation":
                angle = 0.048 * min(t, 16)
                c, s = math.cos(angle), math.sin(angle)
                rot = torch.eye(4, dtype=p.dtype)
                rot[:2, :2] = p.new_tensor([[c, -s], [s, c]])
                sources = target = p @ basis.T @ rot @ basis
            elif case == "scaling":
                sources = target = p * (1 + 0.035 * min(t, 16))
            elif case == "opposing":
                sources = target = p + torch.where(
                    torch.arange(8)[:, None] < 4, shift, -shift
                )
            elif case == "nonlinear":
                coords = p @ basis.T
                sources = target = (
                    p
                    + min(t, 16)
                    * 0.032
                    * (coords[:, 0] * coords[:, 1])[:, None]
                    * direction
                )
            elif case == "abrupt":
                sources = target = p + 1.8 * direction
            elif case == "reversal":
                sources = target = (
                    p + (0.26 * (min(t, 9) - max(0, min(t - 9, 9)))) * direction
                )
        out.append((sources[ix] + noise, target))
    return p, out


def calibration():
    # The calibration examples never see evaluation seeds, image data or encoder data.
    records = []
    for seed in (201, 202, 203):
        p, basis = geometry(seed)
        g = rng(seed + 901)
        bank = bank_for("gated", 8, 32.0, 0.25)
        bank.write(p)
        for label, n, magnitude, nrows, jitter in (
            ("still", 8, 0, 6, 0.12),
            ("weak", 8, 0.08, 6, 0.16),
            ("low", 8, 0.35, 6, 0.14),
            ("shift", 8, 1.1, 6, 0.12),
            ("partial", 5, 0.55, 4, 0.13),
            ("sparse", 2, 1.0, 6, 0.12),
            ("few", 8, 0.8, 1, 0.1),
            ("mixed", 8, 0.7, 4, 0.1),
            ("boundary", 8, 1.0, 3, 0.22),
            ("noisy", 8, 0.4, 2, 0.35),
            ("minority", 3, 0.7, 6, 0.1),
        ):
            ix = torch.arange(n).repeat_interleave(nrows)
            d = magnitude * basis[2]
            x = p[ix] + d + jitter * torch.randn(len(ix), 4, dtype=p.dtype, generator=g)
            if label == "mixed":
                x[ix % 2 == 0] -= 2 * d
            if label == "boundary":
                x += 0.49 * (p[(ix + 1) % 8] - p[ix])
            q, keys, _ = bank._addresses(x)
            r = (32 * (q @ keys.T)).softmax(1)
            truth = label in ("low", "shift", "partial", "noisy")
            for c, m in product((0.55, 0.8, 0.95), (2, 4)):
                relaxed = ConsensusSettings("variance", c, m, 0.01, 1e-12, 1e12)
                _, e = estimate_shared(x, p, r, bank.dispersion, relaxed, 1e-12)
                records.append(
                    (
                        seed,
                        c,
                        m,
                        truth,
                        e["fraction"],
                        float(e["relative_power"] or 0),
                        float(e["rho"]) if e["rho"] is not None else math.inf,
                    )
                )
    trials = []
    for c, m, f, power, rho in product(
        (0.55, 0.8, 0.95), (2, 4), (0.375, 0.625), (0.02, 0.15), (0.15, 0.65)
    ):
        per = []
        for seed in (201, 202, 203):
            pos = []
            neg = []
            for sd, conf, n, truth, v, w, h in records:
                if (sd, conf, n) != (seed, c, m):
                    continue
                predicted = v >= f and w >= power and h <= rho
                (pos if truth else neg).append(int(predicted != truth))
            per.append((mean(pos) + mean(neg)) / 2)
        trials.append(
            dict(
                settings=dict(
                    confidence=c,
                    min_distinct=m,
                    min_fraction=f,
                    min_power=power,
                    max_rho=rho,
                ),
                seed_errors=per,
                error=mean(per),
            )
        )
    best = min(
        trials,
        key=lambda t: (
            t["error"],
            -t["settings"]["min_fraction"],
            -t["settings"]["confidence"],
            -t["settings"]["min_distinct"],
            t["settings"]["max_rho"],
            -t["settings"]["min_power"],
        ),
    )
    return dict(selected=best["settings"], seeds=[201, 202, 203], trials=trials)
