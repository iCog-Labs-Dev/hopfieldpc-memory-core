"""Train and test Experiment 11 GASS directly on MNIST pixel vectors.

Example: python "experiment-id 11/standalone_pixel_recall.py" --epochs 20
For a small enrolled library use --train-limit 80 --batch-size 8 --epochs 20.
Compare --warmup none, delay, and cluster with the same seed and total epochs.
"""

import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from gass_reader import FrozenGASS
from hopfield_writes import add_hopfield_write, arm_suffix, selected_bank
from online_gass import WARMUP_MODES, OnlineGASS, add_write_option, warmup_indices, write_suffix

from benchmarks.mnist_baseline import load_mnist

# Severity is side / image width, Bernoulli probability, or pixel standard deviation.
# The training sampler varies severity. The test protocol fixes it for reproducibility.
CONDITIONS = {
    "clean": (0.0, 0.0, 0.0),
    "occlusion": (0.15, 0.60, 0.40),
    "erasure": (0.10, 0.60, 0.35),
    "gaussian": (0.05, 0.50, 0.30),
    "salt_pepper": (0.05, 0.50, 0.30),
}
METHODS = ("input", "prototype_read", "adaptive_recall")
REGIONS = ("whole", "damaged", "intact", "changed")


def rng(seed):
    return torch.Generator().manual_seed(seed)


def corrupt(x, kind, level, generator):
    """Return cue and intervention mask. Levels may also be one value per row."""
    if kind == "clean":
        return x.clone(), torch.zeros_like(x, dtype=torch.bool)
    if kind == "occlusion":
        side = (torch.as_tensor(level) * 28).round().long().reshape(-1, 1)
        if side.numel() == 1:
            top, left = (
                torch.randint(29 - side.item(), (len(x), 1), generator=generator)
                for _ in range(2)
            )
        else:
            top, left = (
                v.long()
                for v in torch.rand((2, len(x), 1), generator=generator) * (29 - side)
            )
        rows = torch.arange(28) - top
        cols = torch.arange(28) - left
        mask = (
            ((rows >= 0) & (rows < side))[:, :, None]
            & ((cols >= 0) & (cols < side))[:, None, :]
        ).flatten(1)
        return x.masked_fill(mask, 0), mask
    if kind == "gaussian":
        cue = x + level * torch.randn(x.shape, generator=generator, dtype=x.dtype)
        return cue.clamp(0, 1), torch.ones_like(x, dtype=torch.bool)
    mask = torch.rand(x.shape, generator=generator) < level
    if kind == "erasure":
        return x.masked_fill(mask, 0), mask
    if kind == "salt_pepper":
        salt = torch.rand(x.shape, generator=generator) < 0.5
        return torch.where(mask, salt.to(x.dtype), x), mask
    raise ValueError(f"Unknown corruption {kind}")


def mixed_training_cues(x, generator):
    cue = torch.empty_like(x)
    observed = torch.ones_like(x, dtype=torch.bool)
    kinds = torch.randint(len(CONDITIONS), (len(x),), generator=generator)
    for index, (kind, (low, high, _)) in enumerate(CONDITIONS.items()):
        rows = (kinds == index).nonzero().flatten()
        if not len(rows):
            continue
        levels = low + (high - low) * torch.rand((len(rows), 1), generator=generator)
        values, damage = corrupt(x[rows], kind, levels, generator)
        cue[rows] = values
        if kind in ("occlusion", "erasure", "salt_pepper"):
            observed[rows] = ~damage
    return cue, observed


@torch.no_grad()
def train_bank(train, args):
    bank = OnlineGASS(capacity=args.capacity, profile="proposal", process_noise="local",
                      global_soft_write=args.global_soft_write is not False)
    shuffle, noise = rng(args.seed + 1), rng(args.seed + 2)
    history = []
    for epoch in range(1, args.epochs + 1):
        warming = epoch == 1 and args.warmup != "none"
        total_error = scored = 0
        for ids in torch.randperm(len(train), generator=shuffle).split(args.batch_size):
            target = train[ids]
            cues, _ = mixed_training_cues(target, noise)
            if warming:
                # Consume the same draws so all subsequent minibatches and cues match.
                continue
            write = bank.observe(target, cues)
            # For the same input x, the representation before and after a write is x itself.
            bank.update_process_noise(target.new_zeros(len(target)), write)
            if write is not None:
                scored += write["examples"]
                total_error += write["examples"] * write["prewrite_corrupted_mse"]
        if warming and args.warmup == "cluster":
            ids = warmup_indices(len(train), args.capacity, args.seed)
            bank.warm_start(train[ids], args.seed)
        q = bank.slot_process_noise
        slots = 0 if q is None else len(q)
        mse = total_error / scored if scored else None
        history.append(
            {
                "epoch": epoch,
                "slots": slots,
                "scored": scored,
                "prewrite_mse": mse,
                "R": bank.R,
                "min_Q": q.min().item() if slots else None,
                "max_Q": q.max().item() if slots else None,
            }
        )
        status = "warm-up" if warming else f"pre-write MSE {mse:.5f}"
        print(f"Epoch {epoch}/{args.epochs} · {slots} slots · {status}", flush=True)
    return bank, history


def train_associative_bank(train, args):
    bank = selected_bank(args)
    shuffle = rng(args.seed + 1)
    history = []
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(train), generator=shuffle)
        if epoch == 1 and args.warmup == "cluster":
            initial = OnlineGASS(capacity=args.capacity)
            initial.warm_start(
                train[warmup_indices(len(train), args.capacity, args.seed)], args.seed
            )
            bank.write(initial.centers)
        elif epoch > 1 or args.warmup == "none":
            for ids in order.split(args.batch_size):
                bank.write(train[ids])
        slots = 0 if bank.centers is None else len(bank.centers)
        history.append({"epoch": epoch, "slots": slots})
        print(f"Epoch {epoch}/{args.epochs} · {slots} slots", flush=True)
    return bank, history


def calibrate(bank, train, args):
    ids = torch.randperm(len(train), generator=rng(args.seed + 11))[:24000]
    ref_ids, fit_ids = ids.tensor_split(2)
    targets = train[fit_ids]
    # Multiple fresh corruption draws make the regression estimable for small enrolled sets.
    repeats = max(1, (512 + len(targets) - 1) // len(targets))
    targets = targets.repeat((repeats, 1))
    cues, observed = mixed_training_cues(targets, rng(args.seed + 12))
    reader = FrozenGASS.calibrate(
        bank,
        train[ref_ids],
        targets,
        cues,
        observed,
        batch_size=min(128, args.batch_size),
        zero_fill=False,
    )
    return reader, {
        "reference_patterns": len(ref_ids),
        "noise_fit_patterns": len(fit_ids),
        "noise_fit_pairs": len(targets),
        "zero_fill": False,
    }


@torch.no_grad()
def score(bank, reader, targets, seed, *, preview_index=None):
    """Both frozen reads take only cues. The simulator supplies masks to the scorer."""
    results, examples = {}, {}
    methods = METHODS if reader is not None else ("input", "hopfield_gass")
    for index, (kind, (_, _, level)) in enumerate(CONDITIONS.items()):
        generator = rng(seed + index)
        totals = torch.zeros((len(methods), len(REGIONS)), dtype=torch.float64)
        counts = torch.zeros(len(REGIONS), dtype=torch.int64)
        correct_ink = torch.zeros(len(methods), dtype=torch.int64)
        ink_count = 0
        start = 0
        for x in targets.split(256):
            cue, damage = corrupt(x, kind, level, generator)
            reads = (cue, bank.read(cue))
            if reader is not None:
                reads += (reader.read(cue),)
            regions = (torch.ones_like(damage), damage, ~damage, x != cue)
            counts += torch.stack([m.sum() for m in regions])
            ink = damage & (x >= 0.5)
            ink_count += int(ink.sum())
            for j, prediction in enumerate(reads):
                error = (prediction - x).double().square()
                totals[j] += torch.stack([(error * m).sum() for m in regions])
                correct_ink[j] += ((prediction >= 0.5) & ink).sum()
            if preview_index is not None and start <= preview_index < start + len(x):
                row = preview_index - start
                examples[kind] = [v[row].reshape(28, 28).clone() for v in (x, *reads)]
            start += len(x)
        metrics = {}
        for j, name in enumerate(methods):
            metrics[name] = {
                f"{region}_mse": float(totals[j, k] / counts[k]) if counts[k] else None
                for k, region in enumerate(REGIONS)
            }
            metrics[name]["damaged_stroke_recall"] = (
                float(correct_ink[j]) / ink_count if ink_count else None
            )
        results[kind] = {
            "test_level": level,
            "pixels": dict(zip(REGIONS, counts.tolist(), strict=True)),
            "damaged_ink_pixels": ink_count,
            "methods": metrics,
        }
    return results, examples


def render(examples, index, digit, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    columns = len(next(iter(examples.values())))
    titles = (
        ("Clean target", "Input cue", "Hopfield GASS")
        if columns == 3
        else ("Clean target", "Input cue", "Prototype read", "Adaptive recall")
    )
    fig, axes = plt.subplots(len(CONDITIONS), columns, figsize=(2 * columns, 8.7))
    for row, (kind, panels) in enumerate(examples.items()):
        for col, image in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(titles[col])
            if col == 0:
                ax.set_ylabel(kind.replace("_", " "))
    fig.suptitle(f"Standalone GASS · MNIST test #{index} · digit {digit}")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_write_option(parser)
    add_hopfield_write(parser)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--capacity", type=int, default=80)
    parser.add_argument(
        "--memory",
        choices=("hopfield", "proposal"),
        default="hopfield",
        help="Direct associative recall or the historical calibrated reader",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--warmup",
        choices=WARMUP_MODES,
        default="none",
        help="Delay online writes until epoch 2, optionally seeding training centroids after epoch 1",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--train-limit",
        type=int,
        default=60000,
        help="Number of distinct training images presented to the memory",
    )
    parser.add_argument("--test-limit", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--output", type=Path, help="JSON report; the example PNG uses the same stem"
    )
    args = parser.parse_args(argv)
    if args.memory == "proposal" and args.hopfield_write != "baseline":
        parser.error("--hopfield-write selects an arm of --memory hopfield")
    if min(
        args.capacity, args.epochs, args.batch_size, args.test_limit, args.threads
    ) < 1 or args.train_limit < (2 if args.memory == "proposal" else 1):
        parser.error(
            "Use positive sizes. The historical proposal needs at least two training images."
        )
    if args.output is not None and args.output.suffix.lower() != ".json":
        parser.error("--output must end in .json")
    if args.warmup != "none" and args.epochs < 2:
        parser.error("Use at least two epochs for a warm-up and an online write epoch.")
    torch.set_num_threads(args.threads)
    train_images, _, test_images, test_labels = load_mnist(args.data_dir)
    enrollment = torch.randperm(len(train_images), generator=rng(args.seed))[
        : args.train_limit
    ]
    train = train_images.flatten(1)[enrollment]
    test = test_images[: args.test_limit].flatten(1)
    if (
        len(train) < (2 if args.memory == "proposal" else 1)
        or len(test) == 0
        or train.size(1) != 784
        or test.size(1) != 784
    ):
        raise ValueError("Expected 28 × 28 MNIST images and nonempty splits")
    del train_images, test_images
    if args.memory == "hopfield":
        bank, history = train_associative_bank(train, args)
        reader = None
        bank_info = {
            "addressing": "HopfieldGASS",
            "process_noise": "local squared center motion",
        }
    else:
        bank, history = train_bank(train, args)
        reader, calibration = calibrate(bank, train, args)
        bank_info = {
            "addressing": bank.retrieval,
            "process_noise": bank.process_noise,
            "representation_drift": 0.0,
            "calibration": calibration,
        }
    seen = torch.randperm(len(train), generator=rng(args.seed + 21))[
        : min(len(test), len(train))
    ]
    seen_scores, _ = score(bank, reader, train[seen], args.seed + 201)
    fours = (test_labels[: len(test)] == 4).nonzero().flatten()
    preview_index = int(fours[0]) if len(fours) else 0
    test_scores, examples = score(
        bank, reader, test, args.seed + 301, preview_index=preview_index
    )
    suffix = "" if args.warmup == "none" else f"_warmup_{args.warmup}"
    if args.memory == "hopfield":
        suffix += "_hopfield"
    suffix += write_suffix(args.global_soft_write) + arm_suffix(args)
    bank_info["global_soft_write"] = bank.global_soft_write
    path = args.output or HERE / "results" / (
        f"standalone_pixels_n{len(train)}_e{args.epochs}_k{args.capacity}_b{args.batch_size}_seed{args.seed}{suffix}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    plot = path.with_suffix(".png")
    render(examples, preview_index, int(test_labels[preview_index]), plot)
    report = {
        "dataset": "MNIST",
        "representation": "784 raw grayscale pixels in [0,1]",
        "config": {
            k: v for k, v in vars(args).items() if k not in ("output", "data_dir")
        },
        "bank": bank_info,
        "counts": {
            "enrolled": len(train),
            "seen_scored": len(seen),
            "unseen_scored": len(test),
        },
        "training_severity_ranges": {}
        if reader is None
        else {k: [lo, hi] for k, (lo, hi, _) in CONDITIONS.items()},
        "mse_definition": "Squared errors summed over the indicated coordinates divided by their count; null for an empty region. Damaged is the intervention mask; changed means cue != target.",
        "history": history,
        "seen": seen_scores,
        "unseen": test_scores,
        "figure": {"file": plot.name, "official_test_index": preview_index},
    }
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)
    print(f"Saved {path} and {plot}", flush=True)


if __name__ == "__main__":
    main()
