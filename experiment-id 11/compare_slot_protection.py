"""Paired 20-epoch MNIST comparison of Hopfield scoring and slot protection."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from run_mnist import (
    HERE,
    RECALL_METRICS,
    DigitModel,
    OnlineGASS,
    evaluate_banks,
    load_mnist,
    parse_args,
    train_banks,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capacity", type=int, default=16, help="Maximum prototypes per memory bank"
    )
    capacity = parser.parse_args().capacity
    if capacity < 2:
        parser.error(
            "this comparison requires at least two slots for the protected variants"
        )
    suffix = "" if capacity == 16 else f"_capacity{capacity}"
    output = HERE / "results" / f"mnist_20epochs_slot_protection{suffix}.json"
    args = parse_args(
        ["--profile", "legacy", "--epochs", "20", "--capacity", str(capacity), "--output", str(output)]
    )
    torch.set_num_threads(args.threads)
    x, y, tx, ty = load_mnist(args.data_dir)
    variants = {
        "plain": ("hopfield", 1),
        "plain_retain2": ("hopfield", 2),
        "corrected": ("hopfield-corrected", 1),
        "corrected_retain2": ("hopfield-corrected", 2),
    }
    config = {
        k: v
        for k, v in vars(args).items()
        if k not in {"data_dir", "output", "retrieval", "retain_slots"}
    }
    report = {
        "dataset": "MNIST",
        "torch": str(torch.__version__),
        "train_examples": len(x),
        "test_examples": len(tx),
        "config": config,
        "variants": {
            k: {"retrieval": rule, "retain_slots": floor}
            for k, (rule, floor) in variants.items()
        },
        "tasks": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    for task in ("autoencoder", "classification"):
        torch.manual_seed(args.seed)
        model = DigitModel(task, args.dim).to(args.device)
        banks = {
            k: OnlineGASS(
                args.capacity,
                args.initial_variance,
                args.variance_floor,
                args.process_variance,
                retrieval=rule,
                profile="legacy",
                retain_slots=floor,
            )
            for k, (rule, floor) in variants.items()
        }
        histories = train_banks(model, banks, (x, y), args)
        held_out, versus_plain = evaluate_banks(
            model, banks, (tx, ty), args, reference="plain"
        )
        # Each evaluation resets the test-corruption generator, preserving image-level pairing.
        contrasts = {f"{k}_minus_plain": value for k, value in versus_plain.items()}
        for reference in ("corrected", "plain_retain2"):
            pair = {k: banks[k] for k in (reference, "corrected_retain2")}
            _, diff = evaluate_banks(model, pair, (tx, ty), args, reference=reference)
            contrasts[f"corrected_retain2_minus_{reference}"] = diff[
                "corrected_retain2"
            ]
        arms = {}
        for k, rows in histories.items():
            n = sum(row["scored_examples"] for row in rows)
            stream = {
                metric: sum(row[metric] * row["scored_examples"] for row in rows) / n
                for metric in RECALL_METRICS
            }
            stream["prewrite_mse"] = (
                stream["prewrite_clean_mse"] + stream["prewrite_corrupted_mse"]
            ) / 2
            arms[k] = {
                "stream_examples": n,
                "stream": stream,
                "history": rows,
                "held_out": held_out[k],
            }
        report["tasks"][task] = {"arms": arms, "paired_differences": contrasts}
        with NamedTemporaryFile(
            "w", dir=output.parent, delete=False, encoding="utf8"
        ) as tmp:
            json.dump(report, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
        Path(tmp.name).replace(output)
        print(f"Saved {task} results to {output}", flush=True)


if __name__ == "__main__":
    main()
