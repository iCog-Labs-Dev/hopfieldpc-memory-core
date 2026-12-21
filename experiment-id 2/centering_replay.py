"""Compare cosine retrieval centers on identical recorded live EMA banks."""

import argparse
import csv
from pathlib import Path

import torch
from drift_replay import load_epoch, read_bank
from drift_report import load_runs

from hopfieldpc import validate_beta


@torch.no_grad()
def compare(warmup: dict, current: dict, cfg: dict, betas=()) -> list[dict]:
    """Vary only the read center and optional retrieval sharpness."""
    labels = current["validation_labels"]
    if not torch.equal(labels, warmup["validation_labels"]):
        raise ValueError("Validation labels changed between epochs.")
    if not torch.equal(current["center"], warmup["center"]):
        raise ValueError("Expected a fixed training center.")

    fixed = current["center"]
    centers = {
        "fixed": fixed,
        # Subtracting zero retains cosine normalization and the raw value readout.
        "uncentered": torch.zeros_like(fixed),
        "fixed_anchors": warmup["anchors"].mean(0),
        "current_anchors": current["anchors"].mean(0),
    }
    original = cfg["hopfield_beta"]
    rows = []
    for beta in sorted({original, *(validate_beta(b) for b in betas)}):
        settings = {**cfg, "hopfield_beta": beta}
        reads = {
            name: read_bank(current["values"], center, current, settings)
            for name, center in centers.items()
        }
        baseline = reads["fixed"][0]
        if beta == original and not torch.equal(
            baseline, current["predictions"]["live"]
        ):
            raise ValueError("Could not reproduce the recorded live EMA predictions.")
        fixed_ok = baseline == labels
        for name, (pred, weights) in reads.items():
            correct = pred == labels
            rows.append(
                {
                    "beta": beta,
                    "center": name,
                    "queries": len(labels),
                    "accuracy": int(correct.sum()) / len(labels),
                    "helped_vs_fixed": int((correct & ~fixed_ok).sum()),
                    "harmed_vs_fixed": int((~correct & fixed_ok).sum()),
                    "mean_top_weight": weights.amax(1).mean().item(),
                }
            )
    return rows


def replay(folder: Path, betas=()) -> list[dict]:
    """Read each live bank from its first epoch with full class coverage."""
    rows = []
    for path, run in load_runs(folder).items():
        cfg = run["config"]
        start = run.get("frozen_epoch")
        if not start or start > cfg["epochs"]:
            raise ValueError(f"No ready EMA bank in {path}.")
        warmup = load_epoch(path, run, cfg["warmup_epochs"])
        for epoch in range(start, cfg["epochs"] + 1):
            current = load_epoch(path, run, epoch)
            for row in compare(warmup, current, cfg, betas):
                rows.append({"seed": run["seed"], "epoch": epoch, **row})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--betas",
        nargs="+",
        type=float,
        default=(),
        help="Additional retrieval sharpness values. Always includes the recorded beta.",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = replay(args.folder, args.betas)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
