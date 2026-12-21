"""Verify saved online reads and compare final predictions within each seed."""

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from compensation_report import epoch_rows
from drift_replay import read_bank
from engine import paired_comparison


@torch.no_grad()
def verify_seed(folder: Path, run: dict) -> list[dict]:
    """Replay clean validation from saved embeddings without rerunning the CNN."""
    cfg = run["config"]
    writes = dict.fromkeys(run["variants"], 0)
    labels = None
    for row in run["epochs"]:
        path = folder / f"epoch_{row['epoch']:02d}.pt"
        data = torch.load(path, weights_only=True, map_location="cpu")
        if labels is None:
            labels = data["validation_labels"]
        if not torch.equal(labels, data["validation_labels"]):
            raise ValueError(f"Validation labels changed in {path}.")
        head = data["head"]
        logits = F.linear(
            data["validation_embeddings"], head["fc.weight"], head["fc.bias"]
        )
        predictions = {"direct": logits.argmax(1)}
        for name, bank in data["banks"].items():
            writes[name] += row["writes"][name]
            slots = bank["_extra_state"]["metadata"]
            if sum(m["accepted_exposure_count"] for m in slots) != writes[name]:
                raise ValueError(f"Write count mismatch for {name} in {path}.")
        for name in row["accuracy"]:
            if name == "direct":
                continue
            source = run["read_only"].get(name, name)
            bank = data["banks"][source]
            values = bank["values"][bank["entry_ids"] >= 0]
            center = bank["center"] if name == source else data["anchors"].mean(0)
            beta = run["bank_settings"][source]["beta"]
            predictions[name], _ = read_bank(
                values, center, data, {**cfg, "hopfield_beta": beta}
            )
        if predictions.keys() != data["predictions"].keys():
            raise ValueError(f"Prediction methods differ in {path}.")
        for name, pred in predictions.items():
            accuracy = int((pred == labels).sum()) / len(labels)
            if (
                not torch.equal(pred, data["predictions"][name])
                or accuracy != row["accuracy"][name]
            ):
                raise ValueError(f"Could not reproduce {name} in {path}.")

    pairs = []
    for name, setting in run["bank_settings"].items():
        if setting["center"] != "adaptive":
            continue
        beta = setting["beta"]
        for control in ("fixed", "uncentered", "read_only"):
            baseline = f"{control}_b{beta}"
            counts = paired_comparison(predictions[baseline], predictions[name], labels)
            pairs.append(
                {
                    "seed": run["seed"],
                    "epoch": row["epoch"],
                    "beta": beta,
                    "method": name,
                    "baseline": baseline,
                    "queries": len(labels),
                    **counts,
                    "accuracy_delta": counts["net_gain"] / len(labels),
                }
            )
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    epoch_rows(args.folder)  # Require complete runs with matching settings.
    pairs = []
    for path in sorted(args.folder.glob("seed_*/metrics.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        torch.set_num_threads(run["environment"]["num_threads"])
        pairs.extend(verify_seed(path.parent, run))
    if not pairs:
        parser.error("No matched centering comparisons found.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pairs[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)


if __name__ == "__main__":
    main()
