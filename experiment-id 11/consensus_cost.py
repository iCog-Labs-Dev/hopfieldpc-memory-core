"""Measure CPU tensor allocator live-byte peaks and unprofiled write time."""

import json
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

import torch
from torch.profiler import ProfilerActivity, profile

from compatibility_study import rng, save, pixel_data, image_rows
from consensus_study import BASE, persistent
from hopfield_writes import CONSENSUS_ARMS, bank_for
from hopfieldpc.gass.consensus import ConsensusSettings, estimate_shared


def image_support(selected):
    # Post-selection support sensitivity on the official training split only.
    # All configurations see the exact same fixed bank and minibatches.
    rows = []
    raw = pixel_data("mnist", True).data
    for seed in (201, 202, 203):
        ids = torch.randperm(len(raw), generator=rng(seed))[: 80 + 2048]
        p = image_rows(raw[ids[:80]]).double()
        bank = bank_for("gated", 80, 32.0, 0.25)
        bank.write(p)
        for size in (64, 256):
            for x in image_rows(raw[ids[80:]]).double().split(size):
                q, keys, _ = bank._addresses(x)
                r = (32 * (q @ keys.T)).softmax(1)
                for confidence in (0.55, 0.8, 0.95):
                    for fraction in (0.375, 0.625):
                        cfg = ConsensusSettings(
                            "variance",
                            **dict(
                                selected, confidence=confidence, min_fraction=fraction
                            ),
                        )
                        _, v = estimate_shared(x, p, r, bank.dispersion, cfg, 1e-12)
                        rows.append(
                            dict(
                                seed=seed,
                                batch=size,
                                confidence=confidence,
                                fraction=fraction,
                                supported=v["fraction"],
                                reason=v["reason"],
                            )
                        )
    return rows


def measure(settings):
    torch.set_num_threads(2)
    g = rng(301)
    p = torch.randn(80, 784, generator=g, dtype=torch.float64)
    ix = torch.arange(256) % 80
    direction = torch.randn(784, generator=g, dtype=p.dtype) * 0.23
    noise = torch.randn(256, 784, generator=g, dtype=p.dtype) * 0.025
    result = {}
    for arm in CONSENSUS_ARMS:
        bank = bank_for(arm, 80, 32.0, 0.25, consensus=settings)
        bank.write(p)
        for t in range(1, 4):
            bank.write(p[ix] + t * direction + noise, freeze_layout=True)
        x = p[ix] + 4 * direction + noise
        state = bank.state_dict()
        durations = []
        for _ in range(7):
            b = type(bank).from_state_dict(state)
            start = perf_counter()
            b.write(x, freeze_layout=True)
            durations.append(perf_counter() - start)
        b = type(bank).from_state_dict(state)
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            b.write(x, freeze_layout=True)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "timeline.json"
            prof.export_memory_timeline(str(f), device="cpu")
            _, categories = json.loads(f.read_text())
        live = [sum(row) for row in categories]
        result[arm] = dict(
            persistent_bytes=persistent(b),
            elapsed_seconds=durations,
            median_seconds=median(durations),
            allocator_initial=live[0],
            allocator_final=live[-1],
            allocator_peak=max(live),
            temporary_above_endpoints=max(live) - max(live[0], live[-1]),
        )
    return result


if __name__ == "__main__":
    selected = json.loads((BASE / "validation.json").read_text())["selected"]
    save(BASE / "cost.json", measure(selected))
    save(BASE / "image_support_validation.json", image_support(selected))
