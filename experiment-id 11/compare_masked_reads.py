"""Frozen MNIST comparison of coordinate-wise correction and mask-aware Gaussian addressing."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import torch
from compare_residual_reads import (
    LEVELS,
    calibration_data,
    encode,
    noise_features,
    variance_gain,
)
from gass_reader import (
    fit_calibration,
    likelihood_weights,
    masked_posterior,
    reconstruction_read,  # noqa: F401 - public entry point from the frozen-read experiment
    selective_read,
)
from run_mnist import (
    HERE,
    DigitModel,
    OnlineGASS,
    corrupt_with_mask,
    load_mnist,
    paired,
    parse_args,
)

CASES = (*LEVELS, "mean_filled", "common_noise", "quantized")
READERS = (
    "bypass",
    "full",
    "scalar_known",
    "scalar_blind",
    "component_scalar",
    "coordinate_signal",
    "coordinate",
    "mask_output",
    "all_address",
    "mask_known",
    "detected_known",
    "mask_blind",
)
PAIRS = (
    ("scalar_blind", "bypass"),
    ("coordinate_signal", "component_scalar"),
    ("coordinate", "coordinate_signal"),
    ("coordinate", "scalar_known"),
    ("mask_output", "coordinate"),
    ("mask_known", "mask_output"),
    ("mask_known", "all_address"),
    ("mask_known", "scalar_known"),
    ("detected_known", "mask_known"),
    ("mask_blind", "detected_known"),
    ("mask_blind", "scalar_blind"),
    ("mask_known", "bypass"),
    ("mask_blind", "bypass"),
)


def diagonal_fit(bank, calibration, previous, batch_size):
    reference = calibration[0].double()
    fit = fit_calibration(bank, *calibration, batch_size)
    scalar = {k: torch.as_tensor(v, dtype=torch.float64, device=reference.device) for k, v in previous.items()}
    torch.testing.assert_close(fit["power"], scalar["power"])
    torch.testing.assert_close(fit["slot_signal"], scalar["slot_signal"])
    step = fit["power"].sqrt()
    quant_error = (torch.round(reference / step) * step - reference).square().mean(0)
    return {**fit, **scalar, "mean": reference.mean(0), "power_k": reference.square().mean(0),
            "quant_variance": quant_error}


def damage(h, rng, case, fit):
    """Return the cue, true observation mask, and condition-level noise powers from training statistics."""
    power, power_k = fit["power"], fit["power_k"]
    if case in LEVELS or case == "mean_filled":
        p, s = LEVELS.get(case, LEVELS["standard"])
        q, observed = corrupt_with_mask(h, rng, p, s)
        observed_var = s**2 * power
        if case == "mean_filled":
            q = torch.where(observed, q, fit["mean"].to(h.dtype))
            lost_power = (power_k - fit["mean"].square()).clamp_min(0)
            total_scalar = (1 - p) * observed_var + p * lost_power.mean()
        else:
            lost_power = power_k
            total_scalar = (p + (1 - p) * s**2) * power
        return (
            q,
            observed,
            observed_var,
            total_scalar,
            (1 - p) * observed_var + p * lost_power,
        )
    observed = torch.ones_like(h, dtype=torch.bool)
    if case == "common_noise":
        offset = torch.randn((len(h), 1), generator=rng, dtype=h.dtype)
        q = h + 0.35 * h.square().mean(1, keepdim=True).sqrt() * offset
        var = 0.35**2 * power
        return q, observed, var, var, var
    if case == "quantized":
        step = power.sqrt()
        q = (torch.round(h.double() / step) * step).to(h.dtype)
        var = fit["quant_variance"]
        return q, observed, var, var.mean(), var
    raise ValueError(f"Unknown corruption {case}")


def read_all(bank, cue, observed, observed_var, total_scalar, total_var, fit):
    q, centers = cue.double(), bank.centers
    full, hop = bank._retrieve(q, centers)
    full = full.to(cue.dtype)
    features = noise_features(cue, full, fit["power"])
    total_est = (features @ fit["coef"]).clamp_min(0) * fit["power"]
    obs_est = (features @ fit["observed_coef"]).clamp_min(0) * fit["power"]
    local = hop @ fit["slot_signal"]
    delta = full.double() - q
    reads = {"bypass": cue, "full": full}
    for name, var in (("scalar_known", total_scalar), ("scalar_blind", total_est)):
        reads[name] = q + variance_gain(var, local)[:, None] * delta
    diag = fit["diagonal"]
    res = centers - q[:, None]
    for name, sig, var in (
        ("component_scalar", fit["slot_signal"][:, None], total_scalar),
        ("coordinate_signal", diag, total_scalar),
        ("coordinate", diag, total_var),
    ):
        reads[name] = q + (hop[:, :, None] * variance_gain(var, sig) * res).sum(1)
    known_gain = variance_gain(observed_var, diag)
    reads["mask_output"] = selective_read(q, centers, hop, known_gain, observed)
    detected = cue != 0
    weights = likelihood_weights(res, diag, observed_var, torch.ones_like(observed))
    reads["all_address"] = selective_read(q, centers, weights, known_gain, observed)
    reads["mask_known"] = masked_posterior(q, centers, diag, observed_var, observed)
    if torch.equal(observed, detected):
        reads["detected_known"] = reads["mask_known"]
    else:
        reads["detected_known"] = masked_posterior(
            q, centers, diag, observed_var, detected
        )
    blind_var = obs_est[:, None, None]
    reads["mask_blind"] = masked_posterior(q, centers, diag, blind_var, detected)
    return {k: v.to(cue.dtype) for k, v in reads.items()}, total_est, obs_est


def class_diagnostics(model, z, clean_logits, bypass_logits, errors, y):
    row = torch.arange(len(y))
    rival = z.scatter(1, y[:, None], -torch.inf).argmax(1)
    gap = z[row, y] - z[row, rival]
    old_gap = bypass_logits[row, y] - bypass_logits[row, rival]
    correct = z.argmax(1) == y
    direct = bypass_logits.argmax(1) == y
    lost = direct & ~correct
    dz = z.double() - clean_logits.double()
    projected = errors @ model.head.fc.weight.double().T
    if not torch.allclose(dz, projected, atol=8e-5, rtol=1e-5):
        raise RuntimeError(
            "Classifier logit perturbation differs from W times hidden error"
        )
    return {
        "accuracy": correct,
        "logit_mse": dz.square().mean(1),
        "true_margin": gap,
        "lost": lost,
        "recovered": ~direct & correct,
        "lost_gap_sum": old_gap * lost,
        "lost_shift_sum": (gap - old_gap) * lost,
    }


def evaluate_case(model, bank, fit, hidden, images, labels, case, seed, batch_size):
    rng = torch.Generator().manual_seed(seed + 3)
    samples = {name: {} for name in READERS}
    observed_count = missed = false_erased = 0
    total_sse = observed_sse = true_total = est_total = true_obs = est_obs = 0.0
    for h, x, y in zip(
        hidden.split(batch_size),
        images.split(batch_size),
        labels.split(batch_size),
        strict=True,
    ):
        q, mask, obs_var, total_scalar, total_var = damage(h, rng, case, fit)
        outputs, total_pred, obs_pred = read_all(
            bank, q, mask, obs_var, total_scalar, total_var, fit
        )
        h64 = h.double()
        error = (q.double() - h64).square()
        realized = error.mean(1)
        nobs = mask.sum(1)
        eligible = nobs > 0
        realized_obs = (error * mask).sum(1)[eligible] / nobs[eligible]
        total_sse += (total_pred - realized).square().sum().item()
        true_total += realized.sum().item()
        est_total += total_pred.sum().item()
        observed_sse += (obs_pred[eligible] - realized_obs).square().sum().item()
        true_obs += realized_obs.sum().item()
        est_obs += obs_pred[eligible].sum().item()
        observed_count += eligible.sum().item()
        missed += ((~mask) & (q != 0)).sum().item()
        false_erased += (mask & (q == 0)).sum().item()
        if model.task == "classification":
            clean_logits, bypass_logits = model.head(h), model.head(q)
        for name, v in outputs.items():
            pred = model.head(v)
            e = v.double() - h64
            loss = model.per_image_loss(pred, x, y)
            row = {
                "hidden_mse": (v - h).square().mean(1),
                "observed_sse": (e.square() * mask).sum(1),
                "erased_sse": (e.square() * ~mask).sum(1),
                "observed_count": nobs,
                "cue_change": (v - q).abs().amax(1),
            }
            if model.task == "autoencoder":
                row["pixel_mse"] = loss
            else:
                row["cross_entropy"] = loss
                row.update(
                    class_diagnostics(model, pred, clean_logits, bypass_logits, e, y)
                )
            for k, val in row.items():
                samples[name].setdefault(k, []).append(val)
    data = {
        n: {k: torch.cat(seq).double() for k, seq in row.items()}
        for n, row in samples.items()
    }
    obs = int(data["bypass"]["observed_count"].sum())
    erased = hidden.numel() - obs
    reads = {}
    keys = (
        ("hidden_mse", "pixel_mse")
        if model.task == "autoencoder"
        else (
            "hidden_mse",
            "accuracy",
            "cross_entropy",
            "logit_mse",
            "true_margin",
            "lost",
            "recovered",
        )
    )
    for name, d in data.items():
        row = {k: d[k].mean().item() for k in keys}
        row.update(
            observed_mse=d["observed_sse"].sum().item() / obs if obs else None,
            erased_mse=d["erased_sse"].sum().item() / erased if erased else None,
            max_change=d["cue_change"].max().item(),
        )
        if model.task == "classification":
            lost = d["lost"].sum().item()
            row.update(
                lost_gap=d["lost_gap_sum"].sum().item() / lost if lost else None,
                lost_shift=d["lost_shift_sum"].sum().item() / lost if lost else None,
            )
        reads[name] = row
    contrasts = {}
    for name, ref in PAIRS:
        metrics = {}
        for k in keys:
            result = paired([data[ref][k]], [data[name][k]])
            metrics[k] = {key: result[key] for key in ("delta", "ci95")}
        contrasts[f"{name}_minus_{ref}"] = metrics
    return {
        "reads": reads,
        "paired": contrasts,
        "mask": {
            "observed": obs,
            "erased": erased,
            "missed_erased": missed,
            "false_erased": false_erased,
        },
        "noise": {
            "true_total": true_total / len(hidden),
            "estimated_total": est_total / len(hidden),
            "total_rmse": (total_sse / len(hidden)) ** 0.5,
            "true_observed": true_obs / observed_count if observed_count else None,
            "estimated_observed": est_obs / observed_count if observed_count else None,
            "observed_rmse": (observed_sse / observed_count) ** 0.5
            if observed_count
            else None,
        },
    }


@torch.inference_mode()
def run_task(task, seed, images, tx, ty, args):
    directory = HERE / "results"
    previous = json.loads(
        (directory / f"mnist_residual_reads_{task}_seed{seed}.json").read_text(
            encoding="utf8"
        )
    )
    ckpt = torch.load(
        directory / "frozen_reads" / f"{task}_seed{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )
    if (ckpt["task"], ckpt["seed"], ckpt["dim"]) != (task, seed, args.dim):
        raise ValueError("Checkpoint metadata mismatch")
    model = DigitModel(task, args.dim).eval()
    model.load_state_dict(ckpt["model"])
    hidden = encode(model, tx, args.batch_size)
    calibration = calibration_data(
        model, images, seed, args.batch_size, include_masks=True
    )
    report = {"task": task, "seed": seed, "test_examples": len(tx), "banks": {}}
    for name, state in ckpt["banks"].items():
        bank = OnlineGASS(80, profile="legacy", retrieval="hopfield-corrected")
        bank.centers, bank.R = state["centers"], state["R"]
        old = previous["banks"][name]
        fit = diagonal_fit(bank, calibration, old["calibration"], args.batch_size)
        cases = {
            c: evaluate_case(model, bank, fit, hidden, tx, ty, c, seed, args.batch_size)
            for c in CASES
        }
        for c in LEVELS:
            for new, original in (
                ("bypass", "bypass"),
                ("full", "full"),
                ("scalar_known", "known_local"),
                ("scalar_blind", "unknown"),
            ):
                for k in (
                    ("hidden_mse", "pixel_mse")
                    if task == "autoencoder"
                    else ("hidden_mse", "accuracy", "cross_entropy")
                ):
                    if (
                        cases[c]["reads"][new][k]
                        != old["levels"][c]["reads"][original][k]
                    ):
                        raise RuntimeError(
                            f"Previous baseline mismatch: {task}/{seed}/{name}/{c}/{new}/{k}"
                        )
        report["banks"][name] = {
            "slots": len(bank.centers),
            "cases": cases,
            "calibration": {
                k: fit[k].tolist()
                for k in ("diagonal", "slot_signal", "power", "coef", "observed_coef")
            },
        }
        print(f"{task} seed {seed} verified {name}", flush=True)
    path = directory / f"mnist_mask_reads_{task}_seed{seed}.json"
    with NamedTemporaryFile("w", dir=directory, delete=False, encoding="utf8") as tmp:
        json.dump(report, tmp, allow_nan=False, separators=(",", ":"))
        tmp.write("\n")
    Path(tmp.name).replace(path)


def summarize():
    directory = HERE / "results"
    rows = []
    for task in ("classification", "autoencoder"):
        reports = [
            json.loads(
                (directory / f"mnist_mask_reads_{task}_seed{s}.json").read_text(
                    encoding="utf8"
                )
            )
            for s in (42, 43, 44)
        ]
        for bank in reports[0]["banks"]:
            for case in CASES:
                for reader in READERS:
                    scores = [
                        r["banks"][bank]["cases"][case]["reads"][reader]
                        for r in reports
                    ]
                    row = {"task": task, "bank": bank, "case": case, "reader": reader}
                    for metric in (
                        "hidden_mse",
                        "accuracy",
                        "pixel_mse",
                        "cross_entropy",
                        "logit_mse",
                        "true_margin",
                        "observed_mse",
                        "erased_mse",
                        "lost",
                        "recovered",
                    ):
                        vals = [s[metric] for s in scores if s.get(metric) is not None]
                        row[metric] = fmean(vals) if vals else ""
                    rows.append(row)
    path = directory / "mnist_mask_reads_three_seeds.csv"
    with NamedTemporaryFile(
        "w", dir=directory, delete=False, newline="", encoding="utf8"
    ) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(tmp.name).replace(path)
    print(f"Saved {len(rows)} rows to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--summarize", action="store_true")
    options = parser.parse_args()
    if options.summarize:
        summarize()
        return
    args = parse_args(["--profile", "legacy", "--seed", str(options.seed)])
    torch.set_num_threads(args.threads)
    x, _, tx, ty = load_mnist(args.data_dir)
    for task in ("classification", "autoencoder"):
        run_task(task, options.seed, x, tx, ty, args)


if __name__ == "__main__":
    main()
