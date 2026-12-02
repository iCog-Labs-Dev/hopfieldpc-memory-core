"""Evaluate matched matrix readers on full, frozen 20-epoch warm-up banks."""
import argparse
from functools import partial
from importlib import import_module
import json
import math
from pathlib import Path
import time

import torch

from train_warmup import CACHE, FLAGS, baseline, configuration, split_indices
from benchmarks.mnist_baseline import configure_threads, load_mnist_tensors
from warmup_readers import (DiceAnchoredReadout, DiceKernelFeatures, DiceReader, LearnedRoutingMatrix,
                            LocalAffineReadout, ResidualRidgeFit, SimplexReadout, fit_matrix_keys)

frozen = import_module("experiment-id 7.experiment")
RESULTS = Path(__file__).with_name("results") / "full_warmup20"
CONDITIONS = (("clean", "gaussian", 0.), ("gaussian15", "gaussian", .15),
              ("gaussian30", "gaussian", .30), ("gaussian50", "gaussian", .50),
              ("salt_pepper15", "salt_pepper", .15), ("occlusion9", "occlusion", 9))
RESIDUAL_PENALTIES = (.0001, .001, .01, .1, 1., 10.)


def read_batches(reader, queries):
    with torch.no_grad():
        return torch.cat([reader(batch) for batch in queries.split(512)])


def build_families(checkpoint, clean_train, noisy_train, seed, bound):
    keys, values, priors = (checkpoint[k] for k in ("keys", "values", "priors"))
    dice = DiceReader(keys, priors, values)
    families = {
        "direct": [({}, lambda q: q)],
        "dice80": [({"beta": 80}, partial(dice.read, beta=80))],
        "dice_tuned": [({"beta": b}, partial(dice.read, beta=b)) for b in frozen.BETAS],
        "nearest": [({}, lambda q: values[dice.similarity(q).argmax(1)])],
    }
    kernel = DiceKernelFeatures(dice, keys)
    for name, features, transform, grid in (
        ("simplex_logits", keys, lambda q: q.clamp(-bound, bound), (.001, .05, .5)),
        ("simplex_sigmoid", keys.sigmoid(), torch.sigmoid, (1e-6, 1e-4, .01)),
        ("simplex_dice_kernel", kernel.keys, kernel, (1e-5, .001, .05)),
    ):
        families[name] = [({"steps": steps, "tau": tau}, SimplexReadout(features, values, priors, transform, tau, steps))
                          for steps in (8, 64) for tau in grid]
    families["local_affine"] = [({"neighbors": count, "ridge": ridge}, LocalAffineReadout(dice, keys, count, ridge, bound))
                                for count in (2, 4, 8) for ridge in (.001, .05)]
    families["dice_anchored"] = [({"steps": steps, "strength": strength}, DiceAnchoredReadout(dice, keys, strength, steps))
                                 for steps in (8, 64) for strength in (.01, 1., 100.)]
    print(f"Seed {seed}: fitting matrix keys on {len(clean_train)} noisy/clean training pairs for 20 epochs", flush=True)
    learned_keys = fit_matrix_keys(keys, priors, values, noisy_train, clean_train, seed, bound)
    key_rms = float((learned_keys - keys).square().mean().sqrt())
    initial = DiceAnchoredReadout.for_key_learning(keys, priors, values)
    learned = DiceAnchoredReadout.for_key_learning(learned_keys, priors, values)
    fitting = {"steps": 8, "strength": 1., "trace_bound": True}
    families["matrix_keys_initial"] = [(fitting, initial)]
    families["matrix_keys_learned"] = [(dict(fitting, epochs=20, batch=512, lr=.01, key_rms=key_rms), learned)]
    features = read_batches(dice.similarity, noisy_train)
    print(f"Seed {seed}: matrix keys fitted (RMS change {key_rms:.4f}); fitting the routing matrix", flush=True)
    router = LearnedRoutingMatrix(dice, features, clean_train, seed)
    families["learned_simplex"] = [({"epochs": 20, "lr": .003, "batch": 512}, router)]
    residuals = clean_train.sigmoid() - noisy_train.sigmoid()
    landmark_ids = torch.randperm(len(clean_train), generator=torch.Generator().manual_seed(72000 + seed))[:len(keys)]
    controls = DiceReader(clean_train[landmark_ids].clamp(-bound, bound), priors, values)
    for name, geometry in (("residual_gass", dice), ("residual_random", controls)):
        inputs = features if geometry is dice else read_batches(geometry.similarity, noisy_train)
        fitted = ResidualRidgeFit(inputs, residuals)
        families[name] = [({"penalty": p, "landmarks": len(keys)}, fitted.reader(geometry, p)) for p in RESIDUAL_PENALTIES]
    return families


@torch.no_grad()
def select_readers(families, validation, target):
    selected, validation_scores = {}, {}
    for name, entries in families.items():
        candidates = []
        for settings, read in entries:
            mean = float(frozen.retrieval_kl(target, read_batches(read, validation)).mean())
            if not math.isfinite(mean):
                raise ArithmeticError(f"Nonfinite validation KL for {name} at {settings}")
            candidates.append({"settings": settings, "kl": mean})
        best = min(range(len(entries)), key=lambda i: candidates[i]["kl"])
        selected[name] = entries[best][1]
        validation_scores[name] = {"selected": candidates[best], "candidates": candidates}
    return selected, validation_scores


def paired_summary(difference):
    return {"mean": float(difference.mean()), "paired_image_se": float(difference.std() / len(difference) ** .5),
            "fraction_improved": float((difference < 0).float().mean())}


@torch.no_grad()
def audit_matrix(read, queries, target):
    """Audit the chosen τ/strength and budget against a longer solve on the same cues."""
    if isinstance(read, SimplexReadout):
        deployed = read.solver
        solver = type(deployed)((deployed.keys + deployed.center).double(), deployed.priors.double(), deployed.tau)
        features = read.transform(queries)
        code = deployed.coefficients(features, read.steps).double()
        reference = solver.coefficients(features.double(), 512)
        gap = partial(solver.gap, features.double())
        values = read.values
    else:
        cross = read.dice.similarity(queries)
        code = read.coefficients(cross, read.steps).double()
        reference = read.coefficients(cross, 512).double()
        anchor = (read.dice.log_priors.double() + 80 * cross.double()).softmax(-1)
        def gap(w):
            grad = w @ read.gram.double() - cross.double() + read.strength * (w - anchor)
            return ((w * grad).sum(1) - grad.amin(1)).clamp_min(0)
        values = read.dice.values
    feasibility = float((code.sum(1) - 1).abs().max())
    if feasibility > 1e-5 or code.min() < -1e-7:
        raise ArithmeticError("Invalid deployed simplex code on numerically audited queries.")
    code = code / code.sum(1, keepdim=True)
    reference = reference / reference.sum(1, keepdim=True)
    return {"n": len(queries), "steps": read.steps, "reference_steps": 512, "max_sum_error": feasibility,
            "gap": frozen.summary_gap(gap(code)), "reference_gap": frozen.summary_gap(gap(reference)),
            "deployed_kl": float(frozen.retrieval_kl(target.double(), code @ values.double()).mean()),
            "reference_kl": float(frozen.retrieval_kl(target.double(), reference @ values.double()).mean())}


@torch.no_grad()
def test_readers(readers, cue, clean, images, labels):
    pixels = images.flatten(1).to(clean)
    losses = {name: frozen.per_image_losses(read_batches(read, cue), clean, pixels)
              for name, read in readers.items()}
    result = {}
    for name, measured in losses.items():
        row = frozen.summarize_losses(measured, labels)
        row["paired"] = {}
        for ref in ("dice80", "direct"):
            row["paired"][ref] = {metric: paired_summary(values - losses[ref][metric])
                                  for metric, values in measured.items()}
        result[name] = row
    return result


def run(seed, cache, result_dir):
    args, cfg = configuration()
    state = torch.load(cache / f"seed_{seed}.pt", map_location="cuda", weights_only=True)
    train_ids, val_ids = split_indices()
    if (state["seed"] != seed or state["flags"] != FLAGS or state["train_count"] != len(train_ids)
            or len(state["history"]) != cfg.epochs or state["history"][-1]["epoch"] != cfg.epochs):
        raise ValueError("Evaluation requires a completed full warm-up checkpoint for this seed.")
    device = torch.device("cuda")
    direct = baseline.AutoencoderVariant("Direct", cfg, seed, device)
    direct.net.load_state_dict(state["model"])
    def encode(images):
        return baseline._encode(direct, images, 256, device)
    train_all, _ = load_mnist_tensors(args.data_dir, train=True)
    training, validation = train_all[train_ids], train_all[val_ids]
    del train_all
    targets = encode(training)
    noisy = encode(baseline.build_sample_corruption(training, "gaussian", .3, 61000 + seed))
    started = time.perf_counter()
    families = build_families(state, targets, noisy, seed, args.gass.logit_bound)
    del training, targets, noisy
    val_target = encode(validation)
    val_query = encode(baseline.build_sample_corruption(validation, "gaussian", .3, 17000 + seed))
    selected, val_scores = select_readers(families, val_query, val_target)
    memory_families = [n for n in selected if n != "direct" and not n.startswith("residual")]
    memory_choice = min(memory_families, key=lambda n: val_scores[n]["selected"]["kl"])
    print(f"Seed {seed}: validation selected {memory_choice}; settings locked", flush=True)
    del families, val_target, val_query
    images, labels = load_mnist_tensors(args.data_dir, train=False)
    labels = labels.to(device)
    clean = encode(images)
    report = {"seed": seed, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "flags": FLAGS, "settings": state["settings"], "batch_size": cfg.batch_size,
              "learning_rate": cfg.learning_rate, "train_count": len(train_ids), "validation_count": len(val_ids),
              "test_count": len(images), "history": state["history"], "slots": len(state["keys"]),
              "split_seed": 917, "reference_seed": seed, "supervised_pair_noise_seed": 61000 + seed,
              "validation_noise_seed": 17000 + seed, "validation_sigma": .3, "test_corruptions": {},
              "validation": val_scores, "selected_memory": memory_choice, "conditions": {}, "latency": {}}
    for index, (name, kind, level) in enumerate(CONDITIONS):
        noise_seed = 22000 + seed + 1000 * index
        report["test_corruptions"][name] = {"kind": kind, "level": level, "seed": noise_seed if level else None}
        cue = clean if level == 0 else encode(baseline.build_sample_corruption(images, kind, level, noise_seed))
        report["conditions"][name] = test_readers(selected, cue, clean, images, labels)
        if name == "gaussian30":
            with torch.no_grad():
                report["latency"] = {n: frozen.latency(read, cue) for n, read in selected.items() if n != "direct"}
                report["matrix_audit"] = {n: audit_matrix(read, cue[:1024], clean[:1024]) for n, read in selected.items()
                                          if isinstance(read, (SimplexReadout, DiceAnchoredReadout))}
    with torch.no_grad():
        oracle, gaps = frozen.oracle_blend(clean, state["values"], state["priors"])
        report["oracle"] = frozen.summarize_losses(
            frozen.per_image_losses(oracle, clean, images.flatten(1).to(clean)), labels)
        report["oracle_gap"] = frozen.summary_gap(gaps)
    report["evaluation_seconds"] = time.perf_counter() - started
    result_dir.mkdir(exist_ok=True, parents=True)
    path = result_dir / f"seed_{seed}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"Seed {seed}: saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--results", type=Path, default=RESULTS)
    options = parser.parse_args()
    configure_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for seed in options.seeds:
        run(seed, options.cache, options.results)


if __name__ == "__main__":
    main()
