"""Full MNIST warm-up run with the Experiment 6 UI training and bank updates."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import time

import torch

from prepare_mnist import ROOT, baseline
from benchmarks.mnist_baseline import configure_threads, load_mnist_tensors


CACHE = ROOT / "data" / "experiment7_warmup20"
FLAGS = ("--epochs 20 --window-size 256 --initial-memories 20 --min-active-memories 2 "
         "--max-memories 80 --patience 2 --merge-threshold 0.90 --support-fraction 0.10 "
         "--min-child-mass 1 --edit-budget 5 --gass-read-beta 80 --bank-init warm-up "
         "--warmup-epochs 1").split()


def configuration():
    args = baseline.parse_args(FLAGS)
    cfg = replace(baseline.comparison_config(args, False, {}), epochs=args.epochs,
                  batch_size=args.batch_size, learning_rate=args.learning_rate)
    return args, cfg


def split_indices():
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(917))
    return order[5000:], order[:5000]


def save_checkpoint(snapshot, path):
    tmp = path.with_suffix(".tmp")
    torch.save(snapshot, tmp)
    tmp.replace(path)


def train_seed(train, args, cfg, seed, cache):
    device = torch.device("cuda")
    arm = baseline.GASSVariant(cfg, seed, device, args.gass)
    shuffle = torch.Generator().manual_seed(seed)
    ref_ids = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:args.gass.window_size]
    reference = train[ref_ids]
    path = cache / f"seed_{seed}.pt"
    history = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["flags"] != FLAGS or state["seed"] != seed or state["train_count"] != len(train):
            raise ValueError(f"Incompatible checkpoint at {path}")
        arm.net.load_state_dict(state["model"])
        arm.bank.load_state_dict(state["bank"])
        arm.optimizer.load_state_dict(state["optimizer"])
        shuffle.set_state(state["shuffle"])
        history = state["history"]
        print(f"Resuming seed {seed} after epoch {len(history)}", flush=True)
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        start = time.perf_counter()
        mse_sum = score_sum = 0.
        writes = 0
        bank_ready = arm.bank.ready
        for ids in torch.randperm(len(train), generator=shuffle).split(cfg.batch_size):
            mse, score = arm.train_batch_metrics(train[ids], device)
            mse_sum += len(ids) * mse
            score_sum += len(ids) * score
            writes += int(bank_ready)
        report = arm.finish_bank_epoch(reference, cfg, device, epoch, score_sum / len(train))
        if not arm.bank.ready:
            raise RuntimeError("The warm-up reference did not initialize the bank.")
        active = arm.bank.mask
        history.append({"epoch": epoch, "slots": int(active.sum()), "writes": writes,
                        "edits": sum(t["accepted"] for t in report.get("trials", [])),
                        "training_pixel_mse": mse_sum / len(train), "seconds": time.perf_counter() - start})
        snapshot = {"model": arm.net.state_dict(), "bank": arm.bank.state_dict(),
                    "optimizer": arm.optimizer.state_dict(), "shuffle": shuffle.get_state(),
                    "history": history, "seed": seed, "flags": FLAGS, "settings": asdict(args.gass),
                    "train_count": len(train), "keys": arm.bank.keys[active], "values": arm.bank.values[active],
                    "priors": arm.bank.weights[active]}
        save_checkpoint(snapshot, path)
        print(f"Seed {seed} epoch {epoch}/{cfg.epochs}, {int(active.sum())} slots, "
              f"{writes} writes, {history[-1]['seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--cache", type=Path, default=CACHE)
    options = parser.parse_args()
    args, cfg = configuration()
    configure_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train, _ = load_mnist_tensors(args.data_dir, train=True)
    train_ids, _ = split_indices()
    train = train[train_ids]
    options.cache.mkdir(exist_ok=True, parents=True)
    for seed in options.seeds:
        train_seed(train, args, cfg, seed, options.cache)


if __name__ == "__main__":
    main()
