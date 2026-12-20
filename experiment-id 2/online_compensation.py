"""Compare epoch-wise compensation strategies on a shared Fashion-MNIST encoder."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from backbones import BackboneNet
from datasets import DatasetSpec, DatasetSplits
from drift_experiment import run_fashion_experiment, select_references, write_json
from engine import build_banks, paired_comparison, train_seed

from benchmarks.mnist_baseline import (
    encode,
    environment_info,
    make_corrupted_test_set,
    robust_auc,
)
from hopfieldpc import HybridOnlineBank, centered_retrieve, fit_procrustes
from hopfieldpc.compensation import EMAReference, compensate_ema
from hopfieldpc.drift import embedding_drift

VARIANTS = ("ema", "adaptive_center", "global", "update_aware", "combined")


class OnlineComparison:
    """Apply corrections after training each epoch and before validation."""

    def __init__(
        self,
        spec: DatasetSpec,
        split: DatasetSplits,
        cfg: dict,
        seed: int,
        n_anchors: int,
        folder: Path,
        device: torch.device,
    ):
        if n_anchors <= cfg["embed_dim"]:
            raise ValueError("Use more anchors than embedding dimensions.")
        if cfg["epochs"] < 3:
            raise ValueError(
                "Use at least three epochs for warm-up, enrollment and correction."
            )
        self.spec, self.seed = spec, seed
        self.cfg, self.split, self.device = cfg, split, device
        self.anchors, _ = select_references(
            split.train_labels, spec.num_classes, n_anchors, 0, seed
        )
        self.previous = None
        self.references = {}
        self.folder = folder
        self.run = {
            "dataset": spec.name,
            "seed": seed,
            "config": cfg,
            "variants": VARIANTS,
            "anchor_ids": self.anchors.tolist(),
            "environment": environment_info(device),
            "epochs": [],
        }
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "metrics.json", self.run)

    def train(self) -> None:
        template = build_banks(self.spec, self.cfg, self.device)["ema"]
        banks = {name: deepcopy(template) for name in VARIANTS}
        start = perf_counter()
        net, _, _ = train_seed(
            self.spec,
            self.cfg,
            self.seed,
            self.split,
            self.device,
            banks=banks,
            on_epoch_end=self,
        )
        self.run["training_and_validation_sec"] = perf_counter() - start
        if not self.references or self.run["reference_epoch"] == self.cfg["epochs"]:
            raise RuntimeError("No complete interval with a ready memory bank.")
        self.run["robustness"] = self._robustness(net, banks)
        write_json(self.folder / "metrics.json", self.run)

    def _encode(self, net, images):
        return encode(
            net.encoder,
            images,
            batch_size=self.cfg["eval_batch_size"],
            device=self.device,
        ).to(self.device)

    @torch.no_grad()
    def _predict(self, net, banks, z):
        preds = {"direct": net.head(z).argmax(1).cpu()}
        for name, bank in banks.items():
            if bank.ready:
                h, _ = bank.retrieve(z)
                preds[name] = net.head(h).argmax(1).cpu()
        return preds

    def _accuracy(self, preds):
        y = self.split.val_labels
        return {name: int((p == y).sum()) / len(y) for name, p in preds.items()}

    @torch.no_grad()
    def __call__(
        self, net: BackboneNet, banks: dict[str, HybridOnlineBank], record: dict
    ):
        net.eval()
        start = perf_counter()
        anchors = self._encode(net, self.split.train_images[self.anchors])
        center = anchors.mean(0)
        row = {**record, "anchor_sec": perf_counter() - start}
        z = self._encode(net, self.split.val_images)
        before = self._predict(net, banks, z)
        row["before"] = self._accuracy(before)
        if self.previous is not None:
            row["drift"] = embedding_drift(self.previous, anchors)
        if self.references:
            start = perf_counter()
            transform = fit_procrustes(self.previous, anchors)
            row["fit_sec"] = perf_counter() - start
            row["scale"] = transform.scale
            row["corrections"] = {}
            for name in VARIANTS[1:]:
                bank = banks[name]
                old = bank.snapshot()
                start = perf_counter()
                compensate_ema(
                    bank,
                    center=center if name in ("adaptive_center", "combined") else None,
                    transform=None if name == "adaptive_center" else transform,
                    reference=self.references.get(name),
                )
                elapsed = perf_counter() - start
                delta = (bank.values[bank.active] - old.values).norm(dim=1)
                row["corrections"][name] = {
                    "sec": elapsed,
                    "mean_displacement": delta.mean().item(),
                    "center_shift": (bank.center - old.center).norm().item(),
                }
        if all(bank.ready for bank in banks.values()):
            self.run.setdefault("reference_epoch", record["epoch"])
            self.references = {
                k: EMAReference.capture(banks[k]) for k in ("update_aware", "combined")
            }
        self.previous = anchors
        preds = self._predict(net, banks, z)
        baseline = banks["ema"]
        if baseline.ready:
            # Recenter the baseline read without changing its admission history.
            h, _ = centered_retrieve(
                z,
                baseline.snapshot().values,
                center,
                beta=baseline.beta,
                num_updates=baseline.num_updates,
                normalization_epsilon=baseline.eps,
            )
            preds["read_only_center"] = net.head(h).argmax(1).cpu()
        row["accuracy"] = self._accuracy(preds)
        row["paired"] = {
            k: paired_comparison(preds["direct"], p, self.split.val_labels)
            for k, p in preds.items()
            if k != "direct"
        }
        row["slots"] = {
            name: [
                (
                    record["epoch"] - m["created_epoch"],
                    record["epoch"] - m["updated_epoch"],
                    m["accepted_exposure_count"],
                )
                for m in bank.metadata
            ]
            for name, bank in banks.items()
        }
        epoch = record["epoch"]
        path = self.folder / f"epoch_{epoch:02d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "anchors": anchors.cpu(),
                "predictions": preds,
                "before": before,
                "validation_labels": self.split.val_labels,
                "banks": {name: bank.state_dict() for name, bank in banks.items()},
            },
            tmp,
        )
        tmp.replace(path)
        self.run["epochs"].append(row)
        write_json(self.folder / "metrics.json", self.run)
        print(f"  validation={row['accuracy']}", flush=True)

    @torch.no_grad()
    def _robustness(self, net, banks):
        results = {}
        for kind, levels in self.cfg["corruptions"].items():
            scores = [self.run["epochs"][-1]["accuracy"]]
            for level in levels[1:]:
                images = make_corrupted_test_set(
                    self.split.val_images,
                    seed=self.seed,
                    kind=kind,
                    level=level,
                    stream=1,
                )
                scores.append(
                    self._accuracy(self._predict(net, banks, self._encode(net, images)))
                )
            results[kind] = {}
            for name in ("direct", *VARIANTS):
                curve = [score[name] for score in scores]
                results[kind][name] = {
                    "accuracies": curve,
                    "auc": robust_auc(levels, curve),
                }
        return results


if __name__ == "__main__":
    run_fashion_experiment(
        OnlineComparison,
        __doc__,
        Path("runs/online_compensation"),
        evaluate_corruptions=True,
    )
