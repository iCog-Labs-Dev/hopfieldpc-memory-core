"""Measure encoder drift and memory retrieval on Fashion-MNIST validation data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from backbones import BackboneNet
from datasets import DatasetSpec, DatasetSplits, get_dataset_spec, make_dataset_splits
from engine import paired_comparison, train_seed
from multi_dataset_experiment import build_dataset_config

from benchmarks.mnist_baseline import encode, environment_info
from hopfieldpc import HybridOnlineBank, centered_retrieve
from hopfieldpc.drift import embedding_drift


def select_references(
    labels: torch.Tensor, num_classes: int, n_anchors: int, per_class: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample disjoint anchor and exemplar IDs without advancing the training RNG."""
    if n_anchors < num_classes:
        raise ValueError("Use at least one anchor per class.")
    gen = torch.Generator().manual_seed(seed + 20_000)
    anchors, exemplars = [], []
    for c in range(num_classes):
        ids = torch.where(labels == c)[0]
        count = n_anchors // num_classes + int(c < n_anchors % num_classes)
        if len(ids) < count + per_class:
            raise ValueError(f"Insufficient training examples in class {c}.")
        ids = ids[torch.randperm(len(ids), generator=gen)]
        anchors.append(ids[:count])
        exemplars.append(ids[count : count + per_class])
    return torch.cat(anchors), torch.cat(exemplars)


def write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class DriftRecorder:
    """Compare live and frozen EMA banks plus a matched pair of exemplar banks."""

    def __init__(
        self,
        spec: DatasetSpec,
        split: DatasetSplits,
        cfg: dict[str, Any],
        seed: int,
        n_anchors: int,
        folder: Path,
        device: torch.device,
    ) -> None:
        self.spec, self.seed = spec, seed
        self.split, self.cfg, self.device = split, cfg, device
        self.folder = folder
        self.anchors, self.exemplars = select_references(
            split.train_labels,
            spec.num_classes,
            n_anchors,
            cfg["prototypes_per_class"],
            seed,
        )
        self.previous = self.reference = self.frozen = self.old_examples = None
        self.counts = {}
        self.run = {
            "dataset": spec.name,
            "seed": seed,
            "environment": environment_info(device),
            "config": cfg,
            "train_size": len(split.train_labels),
            "validation_size": len(split.val_labels),
            "anchor_ids": self.anchors.tolist(),
            "exemplar_ids": self.exemplars.tolist(),
            "epochs": [],
        }
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "metrics.json", self.run)
        self.start = perf_counter()

    def train(self) -> None:
        train_seed(
            self.spec, self.cfg, self.seed, self.split, self.device, on_epoch_end=self
        )

    @torch.no_grad()
    def __call__(
        self,
        net: BackboneNet,
        banks: dict[str, HybridOnlineBank],
        record: dict[str, Any],
    ) -> None:
        modes = [(module, module.training) for module in net.modules()]
        net.eval()
        try:
            self._observe(net, banks["ema"], record)
        finally:
            for module, training in modes:
                module.training = training

    def _observe(
        self, net: BackboneNet, bank: HybridOnlineBank, record: dict[str, Any]
    ) -> None:
        epoch = record["epoch"]

        def embed(images):
            return encode(
                net.encoder,
                images,
                batch_size=self.cfg["eval_batch_size"],
                device=self.device,
            )

        anchors = embed(self.split.train_images[self.anchors])
        examples = embed(self.split.train_images[self.exemplars])
        val = embed(self.split.val_images).to(self.device)
        labels = self.split.val_labels
        direct = net.head(val).argmax(1).cpu()
        snap = bank.snapshot()
        if self.reference is None:
            self.reference = anchors
        if snap.ready and self.frozen is None:
            self.frozen, self.old_examples = snap, examples
            self.run["frozen_epoch"] = epoch

        def predict(values, center):
            h, _ = centered_retrieve(
                val,
                values.to(self.device),
                center,
                beta=bank.beta,
                num_updates=bank.num_updates,
                normalization_epsilon=bank.eps,
            )
            return net.head(h).argmax(1).cpu()

        preds = {"direct": direct}
        if snap.ready:
            preds["live"] = predict(snap.values, snap.center)
            preds["frozen"] = predict(self.frozen.values, self.frozen.center)
            # Hold the center fixed to isolate the effect of re-encoding the exemplars.
            preds["stale_examples"] = predict(self.old_examples, self.frozen.center)
            preds["fresh_examples"] = predict(examples, self.frozen.center)
        acc = {
            method: int((p == labels).sum()) / len(labels)
            for method, p in preds.items()
        }
        slots = []
        for entry in bank.metadata:
            i = entry["entry_id"]
            count = entry["accepted_exposure_count"]
            slots.append(
                {
                    "id": i,
                    "class": entry["label"],
                    "age": epoch - entry["created_epoch"],
                    "idle_epochs": epoch - entry["updated_epoch"],
                    "writes": count - self.counts.get(i, 0),
                    "total_writes": count,
                }
            )
            self.counts[i] = count

        row = {
            **record,
            "accuracy": acc,
            "since_first": embedding_drift(self.reference, anchors),
            "since_previous": embedding_drift(self.previous, anchors)
            if self.previous is not None
            else None,
            "active": len(slots),
            "untouched": sum(s["writes"] == 0 for s in slots),
            "slots": slots,
        }
        if snap.ready:
            row["live_vs_direct"] = paired_comparison(direct, preds["live"], labels)
            row["refresh_vs_stale"] = paired_comparison(
                preds["stale_examples"], preds["fresh_examples"], labels
            )
        self.previous = anchors
        path = self.folder / f"epoch_{epoch:02d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "anchors": anchors,
                "exemplars": examples,
                "values": snap.values.cpu(),
                "center": snap.center.cpu(),
                "entry_ids": snap.entry_ids.cpu(),
                "labels": snap.labels.cpu(),
                "predictions": preds,
                "validation_labels": labels,
                "validation_embeddings": val.cpu(),
                "head": {k: v.cpu() for k, v in net.head.state_dict().items()},
            },
            tmp,
        )
        tmp.replace(path)
        row["elapsed_sec"] = round(perf_counter() - self.start, 2)
        self.run["epochs"].append(row)
        write_json(self.folder / "metrics.json", self.run)
        relative = row["since_first"]["relative_l2"]
        drift = f"{relative:.3f}" if relative is not None else "undefined"
        print(f"  validation={acc}  drift={drift}", flush=True)


def run_fashion_experiment(
    recorder_type,
    description: str,
    output: Path,
    *,
    evaluate_corruptions: bool = False,
    checkpoints: bool = False,
) -> None:
    """Run a recorder on deterministic Fashion-MNIST training and validation splits."""
    from torchvision.datasets import FashionMNIST

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--anchors", type=int, default=256)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=output)
    if checkpoints:
        parser.add_argument(
            "--resume",
            action="store_true",
            help="Continue matching runs from the last completed epoch.",
        )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    spec = get_dataset_spec("fashion_mnist")
    cfg = build_dataset_config(spec, methods=["ema"], epochs_override=args.epochs)
    cfg.update(train_subset=args.train_size, val_size=args.val_size)
    if not evaluate_corruptions:
        cfg["corruptions"] = {}
    # Split before converting to float32 to avoid copying the full dataset.
    data = FashionMNIST(args.data_dir, train=True, download=False)
    x, y = data.data.unsqueeze(1), data.targets
    if args.train_size + args.val_size > len(y):
        parser.error("Training and validation exceed the available data.")
    for seed in args.seeds:
        split = make_dataset_splits(
            (x, y, x[:0], y[:0]),
            seed=seed,
            train_subset=args.train_size,
            val_size=args.val_size,
        )
        split.train_images = split.train_images.float().div_(255)
        split.val_images = split.val_images.float().div_(255)
        recorder = recorder_type(
            spec,
            split,
            cfg,
            seed,
            args.anchors,
            args.output / f"seed_{seed}",
            device,
            **({"resume": args.resume} if checkpoints else {}),
        )
        recorder.train()


def main() -> None:
    run_fashion_experiment(DriftRecorder, __doc__, Path("runs/encoder_drift"))


if __name__ == "__main__":
    main()
