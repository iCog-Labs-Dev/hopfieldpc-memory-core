"""Paired adaptive-compatibility experiments. Run drift_validation.py first."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import torch

from compatibility_study import (
    HERE,
    SEEDS,
    corrupt,
    image_rows,
    image_scores,
    pixel_data,
    rng,
)
from drift_audit import observers


BASE = HERE / "results" / "adaptive_drift"


def archive(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as out:
            out.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode())
    temp.replace(path)


def images(protocol, name, k, seed, settings, **observer_settings):
    raw = pixel_data(name, True).data
    order = torch.randperm(len(raw), generator=rng(seed))
    anchors = image_rows(raw[order[:k]])
    occluded = corrupt(anchors, "occlusion", 0.4, rng(seed + 101))[0]
    banks = observers(anchors, settings, occluded, **observer_settings)
    initial = image_scores(
        next(iter(banks.values())).bank, anchors, seed + 100, enrolled=True
    )
    before = {}
    if protocol == "enrolled":
        batches = [
            ("rehearsal", anchors[torch.randperm(k, generator=rng(seed + i + 1))])
            for i in range(5)
        ]
        batches += [
            ("distractors", image_rows(raw[b])) for b in order[k : k + 4096].split(64)
        ]
        n = len(batches)
        stream = iter(batches)
        held = None
        points = {1, 5, 6, 13, 21, 37, n}
    else:
        ids = order[k:].split(256)
        n = len(ids)
        stream = (("compression", image_rows(raw[b])) for b in ids)
        held = image_rows(pixel_data(name, False).data)
        points = {1, n // 4, n // 2, 3 * n // 4, n}
    for obs in banks.values():
        obs.snapshot("enrollment")
    for step, (phase, x) in enumerate(stream, 1):
        for key, obs in banks.items():
            obs.write(x, phase, sample=step in points)
            if protocol == "enrolled" and step == 5:
                before[key] = image_scores(obs.bank, anchors, seed + 100, enrolled=True)
    arms = {}
    for key, obs in banks.items():
        start = perf_counter()
        seen = image_scores(obs.bank, anchors, seed + 100, enrolled=True)
        unseen = (
            None
            if held is None
            else image_scores(
                obs.bank, held, seed + 200, conditions=("clean", "occlusion")
            )
        )
        obs.scoring += perf_counter() - start
        arms[key] = dict(
            **obs.result({"clean": anchors, "occlusion": occluded}),
            enrolled=seen,
            pre_distractors=before.get(key),
            unseen=unseen,
        )
    return dict(
        protocol=protocol,
        dataset=name,
        capacity=k,
        seed=seed,
        train_patterns=len(raw) if held is not None else k + 4096,
        test_patterns=0 if held is None else len(held),
        initial=initial,
        arms=arms,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        nargs="+",
        choices=["synthetic", "batch", "enrolled", "compressed", "neural"],
        default=["synthetic", "batch", "enrolled", "neural", "compressed"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["mnist", "fashion"],
        default=["mnist", "fashion"],
    )
    parser.add_argument("--capacities", nargs="+", type=int, default=[80, 32])
    parser.add_argument(
        "--threads", type=int, help="Override the per-protocol CPU thread count."
    )
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    settings = json.loads((args.out / "validation.json").read_text())["selected"]
    for protocol in args.run:
        torch.set_num_threads(
            args.threads or (1 if protocol in ("synthetic", "batch") else 2)
        )
        for seed in args.seeds:
            for name in args.datasets if protocol == "compressed" else ["mnist"]:
                for k in args.capacities if protocol == "compressed" else [80]:
                    tag = (
                        f"{protocol}_{name}_k{k}"
                        if protocol in ("compressed", "enrolled")
                        else protocol
                    )
                    start = perf_counter()
                    if protocol in ("compressed", "enrolled"):
                        report = images(protocol, name, k, seed, settings)
                    else:
                        from drift_challenges import synthetic, batch_probe, neural

                        report = {
                            "synthetic": synthetic,
                            "batch": batch_probe,
                            "neural": neural,
                        }[protocol](seed, settings)
                    report.update(
                        settings=settings,
                        elapsed_seconds=perf_counter() - start,
                        torch_version=str(torch.__version__),
                    )
                    path = args.out / f"{tag}_seed{seed}.json.gz"
                    archive(path, report)
                    print(f"{path.name} {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
