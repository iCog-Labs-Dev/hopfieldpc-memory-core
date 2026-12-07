"""Compare six inference-only read rules on frozen Experiment 11 MNIST checkpoints."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import torch
from gass_reader import noise_features, variance_gain
from run_mnist import (
    CALIBRATION_LEVELS,
    HERE,
    DigitModel,
    OnlineGASS,
    calibration_data,
    corrupt,
    encode,
    load_mnist,
    paired,
    parse_args,
)

LEVELS = {
    "clean": (0.0, 0.0),
    "mild": (0.15, 0.15),
    "standard": (0.35, 0.35),
    "severe": (0.55, 0.55),
    "noise_only": (0.0, 0.35),
    "erasure_only": (0.35, 0.0),
}
READS = ("bypass", "full", "fixed_gain", "known_global", "known_local", "unknown")


def calibrate(bank, clean_reference, calibration_targets, calibration_cues, batch_size):
    centers = bank.centers
    mass = centers.new_zeros(len(centers))
    sse = torch.zeros_like(mass)
    for h in clean_reference.double().split(batch_size):
        _, weights = bank._retrieve(h, centers)
        mse = (h[:, None] - centers).square().mean(2)
        mass += weights.sum(0)
        sse += (weights * mse).sum(0)
    signal = sse.sum() / mass.sum()
    slot_signal = torch.where(
        mass > 0, sse / mass.clamp_min(torch.finfo(mass.dtype).tiny), signal
    )
    power = (
        clean_reference.double()
        .square()
        .mean()
        .clamp_min(torch.finfo(torch.float64).eps)
    )
    q = calibration_cues
    r = torch.cat([bank.read(b) for b in q.split(batch_size)])
    correction = r.double() - q.double()
    damage = calibration_targets.double() - q.double()
    energy = correction.square().sum()
    fixed_gain = (
        ((damage * correction).sum() / energy).clamp(0, 1) if energy > 0 else energy
    )
    design = noise_features(q, r, power)
    coef = torch.linalg.lstsq(
        design, damage.square().mean(1) / power, driver="gelsd"
    ).solution
    return {
        "signal": signal,
        "slot_signal": slot_signal,
        "power": power,
        "fixed_gain": fixed_gain,
        "coef": coef,
    }


def residual_reads(bank, cue, fit, level):
    full, weights = bank._retrieve(cue.double(), bank.centers)
    full = full.to(cue.dtype)
    p, s = level
    # Expected squared corruption per coordinate includes signal lost to erasure.
    known = (p + (1 - p) * s**2) * fit["power"]
    inferred = (noise_features(cue, full, fit["power"]) @ fit["coef"]).clamp_min(
        0.0
    ) * fit["power"]
    local_signal = weights @ fit["slot_signal"]
    gains = {
        "bypass": 0.0,
        "full": 1.0,
        "fixed_gain": fit["fixed_gain"],
        "known_global": variance_gain(known, fit["signal"]),
        "known_local": variance_gain(known, local_signal),
        "unknown": variance_gain(inferred, local_signal),
    }
    reads = {"bypass": cue, "full": full}
    for name in READS[2:]:
        gain = gains[name].reshape(-1, 1)
        reads[name] = (cue.double() + gain * (full.double() - cue.double())).to(
            cue.dtype
        )
    return reads, gains, inferred


def score_level(
    model, bank, fit, targets, images, labels, level_name, seed, batch_size
):
    level = LEVELS[level_name]
    rng = torch.Generator().manual_seed(seed + 3)
    metrics = (
        ["hidden_mse", "pixel_mse"]
        if model.task == "autoencoder"
        else ["hidden_mse", "cross_entropy", "accuracy"]
    )
    samples = {name: {k: [] for k in metrics} for name in READS}
    gains = {name: 0.0 for name in READS}
    max_changes = {name: 0.0 for name in READS}
    estimated = realized = noise_sse = 0.0
    geometry = []
    for h, x, y in zip(
        targets.split(batch_size),
        images.split(batch_size),
        labels.split(batch_size),
        strict=True,
    ):
        cue = corrupt(h, rng, *level)
        reads, batch_gains, sigma = residual_reads(bank, cue, fit, level)
        truth = (cue.double() - h.double()).square().mean(1)
        estimated += sigma.sum().item()
        realized += truth.sum().item()
        noise_sse += (sigma - truth).square().sum().item()
        for name, f in reads.items():
            pred = model.head(f)
            row = samples[name]
            row["hidden_mse"].append((f - h).square().mean(1))
            row[metrics[1]].append(model.per_image_loss(pred, x, y))
            if model.task == "classification":
                row["accuracy"].append(pred.argmax(1) == y)
            gains[name] += (
                torch.as_tensor(batch_gains[name], dtype=torch.float64)
                .expand(len(x))
                .sum()
                .item()
            )
            max_changes[name] = max(max_changes[name], (f - cue).abs().max().item())
            if level_name == "standard" and name == "full":
                base, jvp = torch.func.jvp(model.head, (h,), (f - h,))
                actual = (pred - base).flatten(1)
                approx = jvp.flatten(1)
                geometry.append(
                    torch.stack(
                        (
                            row["hidden_mse"][-1],
                            actual.square().mean(1),
                            approx.square().mean(1),
                            (actual - approx).square().mean(1),
                        )
                    )
                )
    count = len(targets)
    result = {
        "reads": {
            n: {
                **{
                    k: torch.cat(v).double().mean().item()
                    for k, v in samples[n].items()
                },
                "mean_gain": gains[n] / count,
                "max_change_from_cue": max_changes[n],
            }
            for n in READS
        },
        "paired": {},
        "realized_noise_mse": realized / count,
        "estimated_noise_mse": estimated / count,
        "noise_estimation_rmse": (noise_sse / count) ** 0.5,
    }
    for name in READS[1:]:
        for ref in ("bypass", "full", "fixed_gain", "known_local"):
            if READS.index(ref) >= READS.index(name):
                continue
            diffs = {}
            for k in metrics:
                diff = paired(samples[ref][k], samples[name][k])
                diffs[k] = {"delta": diff["delta"], "ci95": diff["ci95"]}
            result["paired"][f"{name}_minus_{ref}"] = diffs
    if geometry:
        g = torch.cat(geometry, 1).double()
        correlation = torch.corrcoef(g[:3])
        result["full_read_geometry"] = {
            "hidden_vs_output_correlation": correlation[0, 1].item(),
            "linearized_vs_output_correlation": correlation[2, 1].item(),
            "linearization_relative_rms_error": (g[3].sum() / g[1].sum()).sqrt().item(),
        }
    return result


@torch.no_grad()
def evaluate_task(task, seed, train_images, test_images, test_labels, args):
    directory = HERE / "results"
    prior = json.loads(
        (directory / f"mnist_20epochs_noise_assignment_seed{seed}.json").read_text(
            encoding="utf8"
        )
    )
    ckpt = torch.load(
        directory / "frozen_reads" / f"{task}_seed{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )
    if (ckpt["task"], ckpt["seed"], ckpt["dim"]) != (task, seed, args.dim):
        raise ValueError("Frozen checkpoint does not match the requested model")
    model = DigitModel(task, args.dim).eval()
    model.load_state_dict(ckpt["model"])
    h_test = encode(model, test_images, args.batch_size)
    calibration = calibration_data(model, train_images, seed, args.batch_size)
    report = {
        "seed": seed,
        "task": task,
        "test_examples": len(h_test),
        "signal_examples": len(calibration[0]),
        "gain_calibration_examples": len(calibration[1]),
        "levels": LEVELS,
        "calibration_levels": CALIBRATION_LEVELS,
        "banks": {},
    }
    for name, state in ckpt["banks"].items():
        bank = OnlineGASS(80, profile="legacy", retrieval="hopfield-corrected")
        bank.centers, bank.R = state["centers"], state["R"]
        fit = calibrate(bank, *calibration, args.batch_size)
        levels = {
            key: score_level(
                model,
                bank,
                fit,
                h_test,
                test_images,
                test_labels,
                key,
                seed,
                args.batch_size,
            )
            for key in LEVELS
        }
        for key, view in (("clean", "clean"), ("standard", "corrupted")):
            old = prior["tasks"][task]["arms"][name]["held_out"][view]
            for metric in old:
                for reader, column in (("bypass", "bypass"), ("full", "memory")):
                    if levels[key]["reads"][reader][metric] != old[metric][column]:
                        raise RuntimeError(
                            f"Baseline mismatch for {seed}/{task}/{name}/{key}/{reader}/{metric}"
                        )
        for reader in ("known_global", "known_local"):
            if levels["clean"]["reads"][reader]["max_change_from_cue"] != 0:
                raise RuntimeError("Known-zero corruption changed the cue")
        report["banks"][name] = {
            "slots": len(bank.centers),
            "calibration": {k: v.tolist() for k, v in fit.items()},
            "levels": levels,
        }
    dest = directory / f"mnist_residual_reads_{task}_seed{seed}.json"
    with NamedTemporaryFile("w", dir=directory, delete=False, encoding="utf8") as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(dest)
    print(f"Verified clean and standard baselines and saved {dest}", flush=True)


def write_summary():
    directory = HERE / "results"
    rows = []
    for task in ("classification", "autoencoder"):
        reports = [
            json.loads((directory / f"mnist_residual_reads_{task}_seed{seed}.json").read_text(encoding="utf8"))
            for seed in (42, 43, 44)
        ]
        for bank in reports[0]["banks"]:
            for level in LEVELS:
                for name in READS:
                    scores = [r["banks"][bank]["levels"][level]["reads"][name] for r in reports]
                    row = {"task": task, "write_rule": bank, "corruption": level, "read_rule": name}
                    for metric in ("hidden_mse", "accuracy", "cross_entropy", "pixel_mse", "mean_gain"):
                        row[metric] = fmean(s[metric] for s in scores) if metric in scores[0] else ""
                    row["max_change_from_cue"] = max(s["max_change_from_cue"] for s in scores)
                    rows.append(row)
    dest = directory / "mnist_residual_reads_three_seeds.csv"
    with NamedTemporaryFile("w", dir=directory, delete=False, encoding="utf8", newline="") as tmp:
        writer = csv.DictWriter(tmp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(tmp.name).replace(dest)
    print(f"Saved {len(rows)} three-seed comparisons to {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--summarize", action="store_true", help="Combine all six completed task/seed reports")
    parser.add_argument(
        "--task", choices=("both", "classification", "autoencoder"), default="both"
    )
    options = parser.parse_args()
    if options.summarize:
        write_summary()
        return
    args = parse_args(["--profile", "legacy", "--seed", str(options.seed)])
    torch.set_num_threads(args.threads)
    train_images, _, test_images, test_labels = load_mnist(args.data_dir)
    tasks = (
        ("classification", "autoencoder") if options.task == "both" else (options.task,)
    )
    for task in tasks:
        evaluate_task(task, options.seed, train_images, test_images, test_labels, args)


if __name__ == "__main__":
    main()
