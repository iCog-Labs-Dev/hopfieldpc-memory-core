"""Compare epoch-wise compensation strategies on a shared Fashion-MNIST encoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import ClassVar, Literal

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


@dataclass(frozen=True)
class BankSettings:
    center: Literal["fixed", "adaptive", "uncentered"] = "fixed"
    alignment: Literal["none", "global", "update_aware"] = "none"
    beta: float | None = None


VARIANTS = {
    "ema": BankSettings(),
    "adaptive_center": BankSettings(center="adaptive"),
    "global": BankSettings(alignment="global"),
    "update_aware": BankSettings(alignment="update_aware"),
    "combined": BankSettings(center="adaptive", alignment="update_aware"),
}


class OnlineComparison:
    """Apply corrections after training each epoch and before validation."""

    variants: ClassVar[dict[str, BankSettings]] = VARIANTS
    read_only: ClassVar[dict[str, str]] = {"read_only_center": "ema"}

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
        self.align = any(v.alignment != "none" for v in self.variants.values())
        if self.align and n_anchors <= cfg["embed_dim"]:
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
            "variants": tuple(self.variants),
            "bank_settings": {k: asdict(v) for k, v in self.variants.items()},
            "read_only": self.read_only,
            "anchor_ids": self.anchors.tolist(),
            "environment": environment_info(device),
            "epochs": [],
        }
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "metrics.json", self.run)

    def train(self) -> None:
        banks = {}
        for name, variant in self.variants.items():
            cfg = dict(self.cfg)
            if variant.beta is not None:
                cfg["hopfield_beta"] = variant.beta
            banks[name] = build_banks(self.spec, cfg, self.device)["ema"]
        start = perf_counter()
        net, _, _ = train_seed(
            self.spec,
            self.cfg,
            self.seed,
            self.split,
            self.device,
            banks=banks,
            uncentered_banks=frozenset(
                name for name, v in self.variants.items() if v.center == "uncentered"
            ),
            on_epoch_end=self,
        )
        self.run["training_and_validation_sec"] = perf_counter() - start
        if self.run.get("reference_epoch", self.cfg["epochs"]) >= self.cfg["epochs"]:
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
    def _predict(self, net, banks, z, top_weights=None):
        preds = {"direct": net.head(z).argmax(1).cpu()}
        for name, bank in banks.items():
            if bank.ready:
                h, weights = bank.retrieve(z)
                if top_weights is not None:
                    top_weights[name] = weights.amax(1).mean().item()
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
        if "reference_epoch" in self.run:
            transform = None
            if self.align:
                start = perf_counter()
                transform = fit_procrustes(self.previous, anchors)
                row["fit_sec"] = perf_counter() - start
                row["scale"] = transform.scale
            row["corrections"] = {}
            for name, variant in self.variants.items():
                if variant.center != "adaptive" and variant.alignment == "none":
                    continue
                bank = banks[name]
                old = bank.snapshot()
                start = perf_counter()
                compensate_ema(
                    bank,
                    center=center if variant.center == "adaptive" else None,
                    transform=None if variant.alignment == "none" else transform,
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
                k: EMAReference.capture(banks[k])
                for k, v in self.variants.items()
                if v.alignment == "update_aware"
            }
        self.previous = anchors
        row["mean_top_weight"] = {}
        preds = self._predict(net, banks, z, row["mean_top_weight"])
        for name, source in self.read_only.items():
            baseline = banks[source]
            if not baseline.ready:
                continue
            # Recenter the baseline read without changing its admission history.
            h, _ = centered_retrieve(
                z,
                baseline.snapshot().values,
                center,
                beta=baseline.beta,
                num_updates=baseline.num_updates,
                normalization_epsilon=baseline.eps,
            )
            preds[name] = net.head(h).argmax(1).cpu()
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
            for name in ("direct", *banks):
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
