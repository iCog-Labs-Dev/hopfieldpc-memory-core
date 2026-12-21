"""Evaluate embedding alignment on saved Fashion-MNIST drift measurements."""

import argparse
import csv
import json
from pathlib import Path

import torch
from drift_replay import load_epoch, read_bank

from hopfieldpc import fit_procrustes
from hopfieldpc.drift import embedding_drift


@torch.no_grad()
def compare(source: dict, current: dict, cfg: dict) -> list[dict]:
    """Fit only on paired anchors. Score disjoint exemplars and frozen EMA slots."""
    labels = current["validation_labels"]
    if not torch.equal(source["validation_labels"], labels):
        raise ValueError("Validation labels changed between epochs.")
    if not torch.equal(source["center"], current["center"]):
        raise ValueError("Expected a fixed retrieval center.")

    warmup = current["center"]
    anchor_mean = current["anchors"].mean(0)
    for values, key in (
        (source["exemplars"], "stale_examples"),
        (source["values"], "frozen"),
    ):
        predictions, _ = read_bank(values, warmup, current, cfg)
        if not torch.equal(predictions, current["predictions"][key]):
            raise ValueError(f"Could not reproduce the recorded {key} predictions.")

    def accuracy(values, center):
        pred, _ = read_bank(values, center, current, cfg)
        return int((pred == labels).sum()) / len(labels)

    rows = []
    for mode in ("unchanged", "translation", "scale", "orthogonal", "similarity"):
        examples, bank = source["exemplars"], source["values"]
        scale = 1.0
        if mode != "unchanged":
            fit = fit_procrustes(source["anchors"], current["anchors"], mode=mode)
            examples = fit.apply(examples)
            bank = fit.apply(bank)
            scale = fit.scale
        error = embedding_drift(current["exemplars"], examples)
        rows.append(
            {
                "method": mode,
                "scale": scale,
                "exemplar_rmse": error["rmse"],
                "exemplar_cosine": error["mean_cosine"],
                "exemplar_accuracy": accuracy(examples, warmup),
                "frozen_ema_accuracy": accuracy(bank, warmup),
                "recentered_exemplar_accuracy": accuracy(examples, anchor_mean),
                "recentered_frozen_ema_accuracy": accuracy(bank, anchor_mean),
            }
        )
    return rows


def replay_seed(folder: Path) -> list[dict]:
    run = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if set(run["anchor_ids"]).intersection(run["exemplar_ids"]):
        raise ValueError("Anchor and exemplar IDs must be disjoint.")
    start = run.get("frozen_epoch")
    end = run["config"]["epochs"]
    if not start or start >= end or len(run["epochs"]) != end:
        raise ValueError(
            f"Expected a complete run with epochs after bank initialization in {folder}."
        )

    source = load_epoch(folder, run, start)
    rows = []
    for epoch in range(start + 1, end + 1):
        for result in compare(source, load_epoch(folder, run, epoch), run["config"]):
            rows.append(
                {"seed": run["seed"], "source_epoch": start, "epoch": epoch, **result}
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [r for p in sorted(args.folder.glob("seed_*")) for r in replay_seed(p)]
    if not rows:
        parser.error("No seed directories found.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
