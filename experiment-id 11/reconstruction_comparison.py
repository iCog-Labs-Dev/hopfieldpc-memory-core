"""Paired autoencoder comparison used by the MNIST and Fashion-MNIST launchers."""

import argparse
import json
import math
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from run_mnist import (
    HERE,
    ROOT,
    DigitModel,
    FrozenGASS,
    OnlineGASS,
    calibration_data,
    corrupt,
    encode,
    paired,
)
from online_gass import add_write_option, write_suffix
from hopfield_writes import add_hopfield_write, arm_suffix, selected_bank

sys.path.append(str(ROOT / "experiment-id 5"))
sys.path.append(str(ROOT / "experiment-id 6"))
from gass import GASSBank
from marc_mnist.model import ReconstructionConfig
from mnist_reconstruction.data import MNIST
from mnist_reconstruction.model import (
    RevisedHopfieldBank,
    digit_overlap,
    update_ema_prototypes,
)

from benchmarks.mnist_baseline import corrupt_images, resolve_device
from hopfieldpc.functional import hopfield_retrieve

ADAPTIVE = "Adaptive Recall GASS"
HOPFIELD_GASS = "Hopfield GASS"
HISTORICAL = ("EMA", "Fixed", "Dynamic", "GASS")
NAMES = ("Direct", *HISTORICAL, ADAPTIVE, HOPFIELD_GASS)
VIEWS = ("clean", "noisy_image", "damaged_hidden")
DATASETS = ("MNIST", "Fashion-MNIST")


def dataset_spec(name):
    if name == "MNIST":
        return MNIST
    if name != "Fashion-MNIST":
        raise ValueError(f"Unknown dataset {name}")
    from marc_mnist.fashion import FASHION_MNIST

    return FASHION_MNIST


def load_dataset(name, directory):
    return dataset_spec(name).load(directory)


def settings(dataset, argv=None):
    parser = argparse.ArgumentParser(
        description=f"Experiment 11 {dataset} reconstruction comparison"
    )
    add_write_option(parser)
    add_hopfield_write(parser)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the same comparison without the window",
    )
    parser.add_argument(
        "--quick", action="store_true", help="Use 2,000 train and 1,000 test images"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--capacity", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--noise", choices=("gaussian", "salt_pepper", "occlusion"), default="gaussian"
    )
    parser.add_argument(
        "--noise-level",
        type=float,
        default=0.30,
        help="Pixel corruption strength in [0, 1]",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output", type=Path, help="JSON file for the final paired comparison"
    )
    args = parser.parse_args(argv)
    args.dataset = dataset
    if min(args.epochs, args.threads, args.batch_size) < 1 or args.capacity < 2:
        parser.error(
            "Use positive epochs, threads and batch size, and a capacity of at least two."
        )
    if not 0 < args.learning_rate < math.inf or not 0 <= args.noise_level <= 1:
        parser.error(
            "Use a finite positive learning rate and a noise level between zero and one."
        )
    return args


class Comparison:
    """The comparison banks observe one directly trained encoder."""

    def __init__(self, args):
        self.args = args
        self.device = resolve_device(args.device)
        torch.manual_seed(args.seed)
        self.model = DigitModel("autoencoder", 32).to(self.device)
        dataset = dataset_spec(args.dataset)
        self.model.encoder.input_mean = dataset.mean
        self.model.encoder.input_std = dataset.std
        memory = import_module("experiment-id 4.config").get_config().memory
        self.banks = {}
        initial = min(20, args.capacity)
        for name in HISTORICAL:
            if name == "GASS":
                cfg = ReconstructionConfig(
                    read_score="cosine", write_score="cosine", retrieval_loss="squared"
                )
                bank = GASSBank(32, initial, 2, args.capacity, cfg)
            else:
                fixed = name in ("EMA", "Fixed")
                cfg = replace(
                    memory,
                    dim=32,
                    max_memories=args.capacity,
                    initial_memories=args.capacity if fixed else initial,
                    min_active_memories=2,
                )
                mode = "fixed_capacity" if fixed else "dynamic_adaptive"
                bank = RevisedHopfieldBank(
                    cfg.to_global_dynamic_config(mode), online_update_mode="batch"
                )
            self.banks[name] = bank.to(self.device)
        self.adaptive = OnlineGASS(capacity=args.capacity, global_soft_write=args.global_soft_write is not False)
        self.hopfield_gass = selected_bank(args)
        self.reader = None

    def train_batch(self, x, optimizer, generator):
        x = x.to(self.device)
        optimizer.zero_grad(set_to_none=True)
        h = self.model.encoder(x)
        direct = self.model.head(h)
        loss = (direct - x).square().mean()
        clean = h.detach()
        self.hopfield_gass.write(clean)
        cue = corrupt(clean, generator, 0.35, 0.35)
        write = self.adaptive.observe(clean, cue)
        score = digit_overlap(direct.detach(), x).item()
        for name, bank in self.banks.items():
            if bank.ready:
                if name == "EMA":
                    update_ema_prototypes(bank, clean)
                else:
                    bank.online_update(clean, task_score=score)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            drift = (self.model.encoder(x).double() - clean.double()).square().mean(1)
            self.adaptive.update_process_noise(drift, write)
        return score

    def finish_epoch(self, reference, epoch, score):
        args = self.args
        h = encode(self.model, reference, args.batch_size)
        for name, bank in self.banks.items():
            if not bank.ready:
                bank.initialize_from_embeddings(h, seed=args.seed)
                if not bank.ready:
                    raise ValueError(
                        f"{name} could not initialize from its training reference"
                    )
            elif name == "GASS":
                bank.adapt_structure(h, epoch=epoch)
            elif name != "EMA":
                bank.adapt_structure(
                    h,
                    epoch=epoch,
                    task_score=score,
                    allow_spawn=name == "Dynamic" and epoch < args.epochs,
                )

    def calibrate(self, training):
        args = self.args
        calibration = calibration_data(
            self.model, training, args.seed, args.batch_size, include_masks=True
        )
        self.reader = FrozenGASS.calibrate(
            self.adaptive, *calibration, batch_size=args.batch_size, zero_fill=True
        )

    def slots(self):
        return {
            **{k: int(b.active_count) for k, b in self.banks.items()},
            ADAPTIVE: len(self.adaptive.centers),
            HOPFIELD_GASS: len(self.hopfield_gass.centers),
        }

    @torch.no_grad()
    def reconstruct(self, h):
        values = {"Direct": h}
        for name, bank in self.banks.items():
            if name == "GASS":
                values[name] = bank.read(h)
            else:
                beta, _ = bank.resolve_betas()
                values[name], _ = hopfield_retrieve(
                    h, bank.values[bank.mask], beta=beta
                )
        values[ADAPTIVE] = self.reader.read(h)
        values[HOPFIELD_GASS] = self.hopfield_gass.read(h)
        return {name: self.model.head(v) for name, v in values.items()}

    @torch.no_grad()
    def outputs(self, images, noise, level, pixel_rng, hidden_rng):
        strength = round(level * images.shape[-1]) if noise == "occlusion" else level
        noisy = corrupt_images(images, noise, strength, pixel_rng)
        clean = self.model.encoder(images.to(self.device))
        damaged = corrupt(clean, hidden_rng, 0.35, 0.35)
        cues = torch.cat((clean, self.model.encoder(noisy.to(self.device)), damaged))
        outputs = {
            name: values.chunk(3) for name, values in self.reconstruct(cues).items()
        }
        return noisy, outputs

    def evaluation_generators(self):
        return (
            torch.Generator().manual_seed(self.args.seed + 31),
            torch.Generator(device=self.device).manual_seed(self.args.seed + 3),
        )


def evaluate(comparison, images, stopped):
    args = comparison.args
    errors = {name: {view: [] for view in VIEWS} for name in NAMES}
    rngs = comparison.evaluation_generators()
    for x in images.split(args.batch_size):
        if stopped():
            return None
        _, outputs = comparison.outputs(x, args.noise, args.noise_level, *rngs)
        target = x.to(comparison.device)
        for name, panels in outputs.items():
            for view, image in zip(VIEWS, panels, strict=True):
                errors[name][view].append(
                    (image - target).square().flatten(1).mean(1).cpu()
                )
    return {
        "pixel_mse": {
            name: {v: torch.cat(errors[name][v]).double().mean().item() for v in VIEWS}
            for name in NAMES
        },
        "adaptive_minus_comparator": {
            name: {v: paired(errors[name][v], errors[ADAPTIVE][v]) for v in VIEWS}
            for name in NAMES
            if name != ADAPTIVE
        },
    }


def run(args, *, stopped=lambda: False, progress=lambda message: None, preview=None):
    torch.set_num_threads(args.threads)
    train, _, test, labels = load_dataset(args.dataset, args.data_dir)
    if args.quick:
        take = torch.randperm(
            len(train), generator=torch.Generator().manual_seed(args.seed + 4)
        )[:2000]
        train, test, labels = train[take], test[:1000], labels[:1000]
    if args.capacity >= len(train):
        raise ValueError(
            "The fixed bank needs more training images than its capacity for initialization."
        )
    ids = torch.randperm(
        len(train), generator=torch.Generator().manual_seed(args.seed + 5)
    )
    reference = train[ids[: max(256, args.capacity + 1)]]
    comparison = Comparison(args)
    order_rng = torch.Generator().manual_seed(args.seed + 1)
    noise_rng = torch.Generator(device=comparison.device).manual_seed(args.seed + 2)
    optimizer = torch.optim.Adam(comparison.model.parameters(), lr=args.learning_rate)
    history = []
    for epoch in range(1, args.epochs + 1):
        comparison.model.train()
        total_score = 0.0
        for batch, indices in enumerate(
            torch.randperm(len(train), generator=order_rng).split(args.batch_size)
        ):
            if stopped():
                return None
            if batch % 32 == 0:
                progress(
                    f"Epoch {epoch}/{args.epochs} · {batch * args.batch_size:,}/{len(train):,} training images"
                )
            total_score += len(indices) * comparison.train_batch(
                train[indices], optimizer, noise_rng
            )
        comparison.model.eval()
        comparison.finish_epoch(reference, epoch, total_score / len(train))
        history.append(comparison.slots())
        if epoch == args.epochs or preview:
            # Small training-only snapshots support live previews. Final metrics use the full calibration.
            comparison.calibrate(train if epoch == args.epochs else train[ids[:1024]])
        if preview:
            preview(comparison, test[:8], labels[:8], epoch)
        progress(f"Epoch {epoch}/{args.epochs} complete")
    progress(f"Scoring {len(test):,} held-out images")
    scores = evaluate(comparison, test, stopped)
    if scores is None:
        return None
    report = {
        "dataset": args.dataset,
        "global_soft_write": args.global_soft_write,
        "hopfield_write": args.hopfield_write,
        "seed": args.seed,
        "epochs": args.epochs,
        "capacity": args.capacity,
        "train_images": len(train),
        "test_images": len(test),
        "dim": 32,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "device": str(comparison.device),
        "image_corruption": {"kind": args.noise, "level": args.noise_level},
        "hidden_corruption": {"erase_probability": 0.35, "relative_noise_std": 0.35},
        "slots_by_epoch": history,
        **scores,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            "w", dir=args.output.parent, delete=False, encoding="utf8"
        ) as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        Path(f.name).replace(args.output)
    return comparison, test[:8], labels[:8], report


def report_path(args):
    size = "_quick" if args.quick else ""
    return (
        args.output
        or HERE
        / "results"
        / f"{args.dataset.lower()}_six_memories{size}_seed{args.seed}{write_suffix(args.global_soft_write)}{arm_suffix(args)}.json"
    )


def main(dataset, argv=None):
    args = settings(dataset, argv)
    if args.benchmark:
        args.output = report_path(args)
        _, _, _, report = run(args, progress=lambda m: print(m, flush=True))
        print(
            f"{dataset} held-out pixel MSE (clean / noisy image / damaged hidden state)"
        )
        for name, views in report["pixel_mse"].items():
            print(f"{name:22s} " + "  ".join(f"{views[v]:.5f}" for v in VIEWS))
        print(f"Saved {args.output}", flush=True)
    else:
        import tkinter as tk

        from reconstruction_ui import ComparisonUI

        root = tk.Tk()
        ComparisonUI(root, args)
        root.mainloop()
