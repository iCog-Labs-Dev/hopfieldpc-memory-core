"""Reproduce the ordinary paired Experiment 6 training run and freeze each finished bank."""
import argparse
from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiment-id 6"))
baseline = import_module("experiment-id 6.experiment")
from benchmarks.mnist_baseline import configure_threads, load_mnist_tensors


def split_indices():
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(917))
    return order[768:4864], order[:768]


def configuration():
    args = baseline.parse_args(["--bank-init", "random"])
    args.profiles = {"current_paired": baseline.Profile(True, None)}
    cfg = replace(baseline.comparison_config(args, False, {}), epochs=12, batch_size=128,
                  learning_rate=.001)
    return args, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "experiment7_frozen_banks")
    options = parser.parse_args()
    args, cfg = configuration()
    configure_threads(4)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train, _ = load_mnist_tensors(args.data_dir, train=True)
    train_ids, _ = split_indices()
    options.cache.mkdir(parents=True, exist_ok=True)
    for seed in options.seeds:
        direct, arms, _ = baseline.fit_banks(args, cfg, device, train[train_ids], seed)
        bank = arms["current_paired"].bank
        checkpoint = {"model": direct.net.state_dict(), "seed": seed,
                      "keys": bank.keys[bank.mask], "values": bank.values[bank.mask],
                      "priors": bank.weights[bank.mask]}
        path = options.cache / f"paired_seed_{seed}.pt"
        torch.save(checkpoint, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(f"Saved frozen seed {seed} with {len(checkpoint['keys'])} slots", flush=True)


if __name__ == "__main__":
    main()
