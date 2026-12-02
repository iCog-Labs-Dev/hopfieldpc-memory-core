"""Compare frozen GASS-Matrix and Dice readers on paired noisy MNIST queries."""
import argparse
import json
from pathlib import Path
import time

import torch

from prepare_mnist import ROOT, baseline, configuration, split_indices
from benchmarks.mnist_baseline import configure_threads, load_mnist
from gass.geometry import association_loss
from hopfieldpc.gass.matrix import FrozenMatrixReader, simplex_projection
from warmup_readers import DiceReader


BETAS = (10., 20., 40., 80., 160., 320.)
TAUS = (.0001, .001, .01, .1, 1., 10.)
SIGMOID_TAUS = (1e-6, 1e-5, .0001, .001, .01, .1)
BUDGETS = (8, 256)
ORACLE_STEPS = 256


def retrieval_kl(clean, outputs):
    return association_loss("bernoulli_kl", clean, outputs, None)


def oracle_blend(clean, values, priors):
    """Minimize target Bernoulli KL on the value hull; bound remaining error by the simplex gap."""
    center = values.mean(0)
    basis = values - center
    dim = values.shape[1]
    curvature = torch.linalg.eigvalsh((basis @ basis.T).double())[-1].to(values) / (4 * dim)
    if curvature <= 0:
        return center.expand_as(clean), clean.new_zeros(len(clean))
    ranks = torch.arange(1, len(values) + 1, device=values.device, dtype=values.dtype)
    outputs, gaps = [], []
    for targets in clean.split(512):
        target_term = targets.sigmoid() @ basis.T
        code = priors.expand(len(targets), -1)
        extrapolated = code
        for iteration in range(ORACLE_STEPS):
            logits = extrapolated @ basis + center
            gradient = (logits.sigmoid() @ basis.T - target_term) / dim
            trial = extrapolated - gradient / curvature
            next_code = simplex_projection(trial, ranks)
            extrapolated = next_code + (iteration / (iteration + 3)) * (next_code - code)
            code = next_code
        # Evaluate the bound on a feasible blend in double precision.
        code = code.double()
        code = code / code.sum(1, keepdim=True)
        logits = code @ values.double()
        gradient = (logits.sigmoid() - targets.double().sigmoid()) @ values.double().T / dim
        gaps.append(((gradient * code).sum(-1) - gradient.amin(-1)).clamp_min(0))
        outputs.append(logits.to(values))
    return torch.cat(outputs), torch.cat(gaps)


def per_image_losses(output, targets, pixels):
    return {"kl": retrieval_kl(targets, output),
            "pixel_mse": (output.sigmoid() - pixels).square().mean(1)}


def summarize_losses(losses, labels):
    summary = {name: float(values.mean()) for name, values in losses.items()}
    summary["by_digit"] = {}
    for digit in range(10):
        mask = labels == digit
        summary["by_digit"][str(digit)] = {name: float(values[mask].mean()) for name, values in losses.items()}
    return summary


def latency(reader, queries):
    result = {}
    for size in (1, 128):
        batch = queries[:size]
        for _ in range(5):
            reader(batch)
        torch.cuda.synchronize()
        times = []
        for _ in range(30):
            start = time.perf_counter()
            reader(batch)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        times = torch.tensor(times)
        result[str(size)] = {"p50_ms": float(times.quantile(.5)), "p95_ms": float(times.quantile(.95))}
    return result


def summary_gap(gaps):
    return {"mean": float(gaps.mean()), "p95": float(gaps.quantile(.95)), "max": float(gaps.max())}


@torch.inference_mode()
def evaluate(seed, checkpoint, cfg, args, validation, test, labels, device, key_space, taus):
    if checkpoint["seed"] != seed:
        raise ValueError("Seed and frozen checkpoint disagree.")
    direct = baseline.AutoencoderVariant("Direct", cfg, seed, device)
    direct.net.load_state_dict(checkpoint["model"])
    keys, values, priors = (checkpoint[field] for field in ("keys", "values", "priors"))
    bound = args.gass.logit_bound
    dice = DiceReader(keys, priors, values)
    def cues(images, noise_seed):
        noisy = baseline.build_sample_corruption(images, "gaussian", .3, noise_seed)
        return baseline._encode(direct, noisy, 256, device), baseline._encode(direct, images, 256, device)

    val_noisy, val_target = cues(validation, 17000 + seed)
    val_query = val_noisy.clamp(-bound, bound)
    val_dice = {b: float(retrieval_kl(val_target, dice.read(val_query, b)).mean()) for b in BETAS}
    beta = min(val_dice, key=val_dice.get)
    def coordinates(logits):
        return logits.sigmoid() if key_space == "sigmoid" else logits

    matrix_keys = coordinates(keys)
    matrix_val = coordinates(val_query)
    matrix = {tau: FrozenMatrixReader(matrix_keys, priors, tau) for tau in taus}
    val_matrix, selected = {}, {}
    for steps in BUDGETS:
        losses = {tau: float(retrieval_kl(val_target, reader.coefficients(matrix_val, steps) @ values).mean())
                  for tau, reader in matrix.items()}
        val_matrix[steps] = losses
        selected[steps] = min(losses, key=losses.get)
    # All choices are now fixed. Each arm sees the same official examples and corruption.
    raw, target = cues(test, 22000 + seed)
    query = raw.clamp(-bound, bound)
    clean_query = target.clamp(-bound, bound)
    labels = labels.to(device)
    pixels = test.flatten(1).to(target)

    def scores(output):
        return summarize_losses(per_image_losses(output, target, pixels), labels)

    result = {"seed": seed, "slots": len(keys), "beta": beta, "tau": selected,
              "validation_kl": {"dice": val_dice, "matrix": val_matrix},
              "noisy": {"direct": scores(raw)}, "clean": {}, "latency": {}, "matrix_gap": {}}
    # Preserve the original unclipped beta-80 read as a check against the published banks.
    result["experiment6_pixel_mse"] = float((dice.read(raw, 80.).sigmoid() - pixels).square().mean(1).mean())
    readers = {"dice": lambda q: dice.read(q, beta)}
    for steps in BUDGETS:
        def read_matrix(q, steps=steps):
            return matrix[selected[steps]].coefficients(coordinates(q), steps) @ values
        readers[f"matrix_{steps}"] = read_matrix
    noisy_losses = {}
    for name, read in readers.items():
        output = torch.cat([read(batch) for batch in query.split(512)])
        losses = per_image_losses(output, target, pixels)
        result["noisy"][name] = summarize_losses(losses, labels)
        noisy_losses[name] = losses["kl"]
        clean_output = torch.cat([read(batch) for batch in clean_query.split(512)])
        result["clean"][name] = scores(clean_output)
        result["latency"][name] = latency(read, query)
    for name, kl in noisy_losses.items():
        if name != "dice":
            result["noisy"][name]["fraction_lower_kl_than_dice"] = float((kl < noisy_losses["dice"]).float().mean())
    for steps in BUDGETS:
        tau = selected[steps]
        audit = FrozenMatrixReader(matrix_keys.double(), priors.double(), tau)
        matrix_queries = coordinates(query)
        code = torch.cat([matrix[tau].coefficients(batch, steps) for batch in matrix_queries.split(512)]).double()
        if not (code >= 0).all() or (code.sum(1) - 1).abs().max() > 1e-5:
            raise ArithmeticError("Deployed solver produced an infeasible blend.")
        result["matrix_gap"][steps] = summary_gap(audit.gap(matrix_queries.double(), code / code.sum(1, keepdim=True)))
    oracle, gaps = oracle_blend(target, values, priors)
    result["oracle"] = scores(oracle)
    result["oracle_gap"] = summary_gap(gaps)
    result["clean"]["direct"] = scores(target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "experiment7_frozen_banks")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--key-space", choices=("logits", "sigmoid"), default="logits")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.output is None:
        filename = "frozen_mnist.json" if options.key_space == "logits" else "sigmoid_keys_mnist.json"
        options.output = Path(__file__).with_name("results") / filename
    taus = TAUS if options.key_space == "logits" else SIGMOID_TAUS
    configure_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    args, cfg = configuration()
    train, _, test, labels = load_mnist(args.data_dir)
    train_ids, val_ids = split_indices()
    report = {"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "train_count": len(train_ids), "validation_count": len(val_ids), "test_count": len(test),
              "epochs": cfg.epochs, "sigma": .3, "matrix_key_space": options.key_space,
              "tau_grid": taus, "beta_grid": BETAS,
              "iteration_budgets": BUDGETS, "oracle_steps": ORACLE_STEPS, "s_q": 784, "runs": []}
    options.output.parent.mkdir(exist_ok=True, parents=True)
    for seed in options.seeds:
        checkpoint = torch.load(options.cache / f"paired_seed_{seed}.pt", map_location=device, weights_only=True)
        result = evaluate(seed, checkpoint, cfg, args, train[val_ids], test, labels, device, options.key_space, taus)
        print(f"Seed {seed}, {result['slots']} slots. Test KL: " +
              ", ".join(f"{name}={row['kl']:.6f}" for name, row in result["noisy"].items()), flush=True)
        report["runs"].append(result)
        temporary = options.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(options.output)


if __name__ == "__main__":
    main()
