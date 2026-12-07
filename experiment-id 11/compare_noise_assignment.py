"""Test whether assigning encoder-drift estimates to their own prototypes helps MNIST recall."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from run_mnist import (
    HERE,
    DigitModel,
    OnlineGASS,
    evaluate_banks,
    load_mnist,
    parse_args,
    summarize_arm,
    train_banks,
)

ARMS = {
    "fixed": (80, "fixed"),
    "global": (80, "global"),
    "local": (80, "local"),
    "matched": (80, "fixed"),
    "shuffled": (80, "local"),
    "fixed16": (16, "fixed"),
    "local16": (16, "local"),
}
CONTRASTS = {
    f"local_minus_{control}": (("local",), (control,))
    for control in ("fixed", "global", "matched", "shuffled")
}
CONTRASTS["local16_minus_fixed16"] = (("local16",), ("fixed16",))
CONTRASTS["capacity_interaction"] = (("local", "fixed16"), ("fixed", "local16"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--freeze-reads",
        action="store_true",
        help="Reproduce the five capacity-80 banks and save frozen inference checkpoints",
    )
    options = parser.parse_args()
    seed = options.seed
    args = parse_args(
        [
            "--profile",
            "legacy",
            "--epochs",
            "20",
            "--capacity",
            "80",
            "--retrieval",
            "hopfield-corrected",
            "--seed",
            str(seed),
        ]
    )
    output = HERE / "results" / f"mnist_20epochs_noise_assignment_seed{seed}.json"
    torch.set_num_threads(args.threads)
    x, y, tx, ty = load_mnist(args.data_dir)
    config = {
        k: v
        for k, v in vars(args).items()
        if k not in {"data_dir", "output", "capacity", "process_noise"}
    }
    report = {
        "dataset": "MNIST",
        "train_examples": len(x),
        "test_examples": len(tx),
        "torch": str(torch.__version__),
        "config": config,
        "shuffle_seed": seed + 5,
        "mean_q_sources": {"matched": "local"},
        "arms": {
            k: {"capacity": size, "estimator": mode} for k, (size, mode) in ARMS.items()
        },
        "contrasts": CONTRASTS,
        "tasks": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = (
        json.loads(output.read_text(encoding="utf8")) if options.freeze_reads else None
    )
    for task in ("classification", "autoencoder"):
        checkpoint = HERE / "results" / "frozen_reads" / f"{task}_seed{seed}.pt"
        if options.freeze_reads and checkpoint.is_file():
            print(f"Reusing {checkpoint}", flush=True)
            continue
        torch.manual_seed(seed)
        model = DigitModel(task, args.dim).to(args.device)
        banks = {
            name: OnlineGASS(
                size,
                args.initial_variance,
                args.variance_floor,
                args.process_variance,
                process_noise=mode,
                profile="legacy",
                drift_beta=args.drift_beta,
                retrieval=args.retrieval,
                shuffle_seed=seed + 5 if name == "shuffled" else None,
            )
            for name, (size, mode) in ARMS.items()
            if not options.freeze_reads or size == 80
        }
        histories = train_banks(
            model, banks, (x, y), args, mean_q_sources=report["mean_q_sources"]
        )
        if options.freeze_reads:
            for name, history in histories.items():
                if history != previous["tasks"][task]["arms"][name]["history"]:
                    raise RuntimeError(
                        f"Replay differs from the saved history for {task}/{seed}/{name}"
                    )
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("wb", dir=checkpoint.parent, delete=False) as tmp:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "task": task,
                        "seed": seed,
                        "dim": args.dim,
                        "banks": {
                            k: {"centers": b.centers, "R": b.R}
                            for k, b in banks.items()
                        },
                    },
                    tmp,
                )
            Path(tmp.name).replace(checkpoint)
            print(f"Verified all write histories and saved {checkpoint}", flush=True)
            continue
        held_out, contrasts = evaluate_banks(
            model, banks, (tx, ty), args, contrasts=CONTRASTS
        )
        report["tasks"][task] = {
            "arms": {
                name: summarize_arm(history, held_out[name])
                for name, history in histories.items()
            },
            "paired": contrasts,
        }
        with NamedTemporaryFile(
            "w", dir=output.parent, delete=False, encoding="utf8"
        ) as tmp:
            json.dump(report, tmp, allow_nan=False, separators=(",", ":"))
            tmp.write("\n")
        Path(tmp.name).replace(output)
        print(f"Saved seed {seed} {task} to {output}", flush=True)


if __name__ == "__main__":
    main()
