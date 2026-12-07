"""Measure phase-dependent persistent and transient CPU storage of windowed writes."""

import json
from pathlib import Path
from statistics import median
import tempfile
import tracemalloc
from time import perf_counter

import torch
from torch.profiler import profile, ProfilerActivity

from compatibility_study import rng, save
from drift_audit import persistent
from hopfield_writes import TEMPORAL_ARMS, TEMPORAL_WINDOWS, TEMPORAL_SETTINGS, bank_for
from temporal_encoder_drift import BASE
from temporal_study import sparse_decision


def allocation(bank, x):
    b = type(bank).from_state_dict(bank.state_dict())
    with profile(
        activities=[ProfilerActivity.CPU],
        profile_memory=True,
        record_shapes=True,
        with_stack=True,
    ) as prof:
        b.write(x, freeze_layout=True)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "timeline.json"
        prof.export_memory_timeline(str(f), device="cpu")
        _, categories = json.loads(f.read_text())
    live = [sum(r) for r in categories]
    b = type(bank).from_state_dict(bank.state_dict())
    tracemalloc.start()
    try:
        b.write(x, freeze_layout=True)
        end, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return max(live) - max(live[0], live[-1]), peak - end


def run():
    g = rng(601)
    torch.set_num_threads(2)
    p = torch.randn(80, 784, generator=g, dtype=torch.float64)
    axis = torch.randn(784, generator=g, dtype=p.dtype)
    batches = [
        p[(t * 16 + torch.arange(64) // 4) % 80]
        + (0.2 + 0.025 * t) * axis
        + 0.02 * torch.randn(64, 784, generator=g, dtype=p.dtype)
        for t in range(17)
    ]
    qualified = [a for a, v in sparse_decision().items() if v["passed"]]
    results = {}
    for name in (*TEMPORAL_ARMS, *[a + "_fp32" for a in qualified]):
        a = name.removesuffix("_fp32")
        w = TEMPORAL_WINDOWS.get(a, 1)
        settings = (
            dict(TEMPORAL_SETTINGS, compact=name.endswith("_fp32"))
            if a in TEMPORAL_WINDOWS
            else None
        )
        bank = bank_for(a, 80, 32.0, 0.25, consensus=settings)
        bank.write(p)
        records = []
        timings = []
        for i in range(w + 1):
            x = batches[i]
            dur = []
            for _ in range(5):
                b = type(bank).from_state_dict(bank.state_dict())
                start = perf_counter()
                b.write(x, freeze_layout=True)
                dur.append(perf_counter() - start)
            timings.append(median(dur))
            temp, python_temp = (
                allocation(bank, x) if i in {0, w - 1, w} else (None, None)
            )
            before = persistent(bank)
            bank.write(x, freeze_layout=True)
            win = bank.window_evidence if hasattr(bank, "window_evidence") else None
            records.append(
                dict(
                    step=i + 1,
                    persistent_before=before,
                    persistent_after=persistent(bank),
                    accumulator_bytes=win.sums.numel() * win.sums.element_size()
                    if win
                    else 0,
                    hash_bytes=win.seen.numel() if win else 0,
                    transient_bytes=temp,
                    python_transient_bytes=python_temp,
                    seconds=dur,
                )
            )
        results[name] = dict(
            steps=records,
            peak_persistent=max(r["persistent_after"] for r in records),
            peak_sampled_transient=max(r["transient_bytes"] or 0 for r in records),
            peak_python_traced=max(r["python_transient_bytes"] or 0 for r in records),
            mean_median_ms=1000 * sum(timings[:w]) / w,
        )
    save(BASE / "cost.json", results)


if __name__ == "__main__":
    run()
