"""Experiment 12 training and paired evaluation. Notebooks supply data and networks."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch.nn import functional as F

from memory_rules import INITIALIZATION, METHODS, Memory, PrototypeUsage
from jku_lookup import JKULookup, RANDOM_INITIALIZATION, official_layer
from benchmarks.mnist_baseline import corrupt_images, resolve_device
from run_mnist import encode

BASELINE = "No memory"
JKU = "JKU lookup"  # Historical name for the warm-up variant.
JKU_RANDOM = "JKU (random)"
JKU_WARMUP = "JKU (warm-up)"
JKU_METHODS = (JKU_RANDOM, JKU_WARMUP)
ALL_METHODS = (BASELINE, *METHODS, *JKU_METHODS)
CORRUPTIONS = {"gaussian": (.1, .2, .3, .5, .7, 1.0), "salt_pepper": (.05, .1, .2, .3, .4),
               "occlusion": (7, 10, 14)}
TEST_VIEWS = {"clean": None, **{f"{kind}_{level}": (kind, level)
                               for kind, levels in CORRUPTIONS.items() for level in levels}}
PIXEL_TOLERANCE = 0.10


@dataclass(frozen=True)
class Settings:
    seeds: tuple = (0, 1, 2, 3, 4)
    epochs: int = 5  # Includes one direct warm-up epoch.
    batch_size: int = 128
    learning_rate: float = 0.001
    capacity: int = 80
    beta: float = 12.0
    mse_tie: float = 1e-6
    reference_size: int = 4096
    device: str = "cpu"
    threads: int = 4


def measure(task, prediction, images, labels):
    """Return one loss and one reporting metric per example."""
    if task == "classification":
        return F.cross_entropy(prediction, labels, reduction="none"), prediction.argmax(1).eq(labels)
    error = (prediction - images).square().flatten(1).mean(1)
    return error, error


def routing(task, direct, memory, tolerance):
    if task == "classification":
        return memory & ~direct, direct & ~memory
    difference = direct - memory
    return difference > tolerance, difference < -tolerance


def conditional_step(model, optimizer, bank, images, labels, ids, *, task, cfg, epoch, step, score, rng):
    optimizer.zero_grad(set_to_none=True)
    hidden = model.encoder(images)
    direct_loss, direct_metric = measure(task, model.head(hidden), images, labels)
    snapshot = bank.snapshot()
    retrieved, _ = bank.read(hidden, snapshot, cfg.beta)
    memory_loss, memory_metric = measure(task, model.head(retrieved), images, labels)
    with torch.no_grad():
        wins, direct_wins = routing(task, direct_metric, memory_metric, cfg.mse_tie)
        eligible = ~wins
    loss = torch.where(wins, memory_loss, direct_loss).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite conditional training loss.")
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        indices = eligible.nonzero().flatten()
        eligible_ids = ids.index_select(0, indices.to(ids.device)).cpu()
        if len(indices):
            rows = hidden.detach().index_select(0, indices)
            groups = labels.index_select(0, indices) if task == "classification" else torch.zeros_like(indices)
            drift = None
            if bank.method == "Recall Adaptive GASS":
                updated = model.encoder(images.index_select(0, indices))
                drift = (updated.double() - rows.double()).square().mean(1)
            bank.write(rows, groups, eligible_ids, epoch=epoch, step=step, score=score, rng=rng, drift=drift)
        # Materialize the batch statistics together, with a single CUDA sync.
        stats = [direct_metric.double().sum(), direct_wins.sum()]
        if task == "classification":
            stats.append((eligible & ~direct_wins & direct_metric).sum())
        totals = torch.stack(stats).tolist()
        n_write, n_direct = len(indices), int(totals[1])
        counts = {"memory_wins": len(ids) - n_write, "direct_wins": n_direct,
                  "ties": n_write - n_direct, "write_candidates": n_write}
        if task == "classification":
            both_correct = int(totals[2])
            counts.update(both_correct=both_correct, both_wrong=counts["ties"] - both_correct)
        return totals[0], counts, eligible_ids


def task_score(task, metric):
    return metric if task == "classification" else max(0., min(1., 1. - metric))


def epoch_order(split, seed, epoch):
    return torch.randperm(len(split.train_images), generator=torch.Generator().manual_seed(seed + epoch))


def warmup_reference_ids(order, groups, partitions, capacity, limit):
    """Keep the shuffled reference order while reserving enough examples per class."""
    first = order[:limit]
    if partitions == 1 or (torch.bincount(groups[first], minlength=partitions) >= capacity // partitions).all():
        return first
    required = torch.zeros(len(order), dtype=torch.bool)
    ordered_groups = groups[order]
    per_class = capacity // partitions
    for group in range(partitions):
        positions = (ordered_groups == group).nonzero().flatten()[:per_class]
        if len(positions) < per_class:
            raise ValueError(f"Class {group} needs at least {per_class} training examples.")
        required[positions] = True
    required[(~required).nonzero().flatten()[:limit - capacity]] = True
    return order[required]


def gradient_epoch(model, optimizer, split, order, task, cfg, lookup=None):
    """Optimize the task loss on the direct path or through the official JKU lookup."""
    model.train()
    if lookup is not None:
        lookup.train()
    total = 0.
    for ids in order.split(cfg.batch_size):
        x, y = split.train_images[ids].to(cfg.device), split.train_labels[ids].to(cfg.device)
        optimizer.zero_grad(set_to_none=True)
        hidden = model.encoder(x)
        features = hidden if lookup is None else lookup(hidden)
        losses, metric = measure(task, model.head(features), x, y)
        losses.mean().backward()
        optimizer.step()
        total += metric.detach().double().sum()
    return total.item() / len(order)


def writer_epoch(model, optimizer, bank, split, task, cfg, epoch, order, score, rng):
    device = cfg.device
    model.train()
    counts, total = Counter(), 0.
    structure_ids = []
    for step, ids in enumerate(order.split(cfg.batch_size)):
        value, batch_counts, eligible = conditional_step(
            model, optimizer, bank, split.train_images[ids].to(device), split.train_labels[ids].to(device),
            ids, task=task, cfg=cfg, epoch=epoch, step=step, score=score, rng=rng)
        total += value
        counts.update(batch_counts)
        if bank.method in ("Dynamic", "GASS"):
            structure_ids.append(eligible)
    metric = total / len(order)
    model.eval()
    if structure_ids:
        ids = torch.cat(structure_ids)[:cfg.reference_size]
        if len(ids):
            groups = split.train_labels[ids] if task == "classification" else torch.zeros_like(ids)
            bank.restructure(encode(model, split.train_images[ids], cfg.batch_size), groups.to(device), epoch,
                             task_score(task, metric))
    return metric, counts


@torch.no_grad()
def evaluate_metrics(model, bank, images, labels, task, cfg, seed, corruption=None):
    model.eval()
    lookup = isinstance(bank, JKULookup)
    if lookup:
        bank.eval()
    snapshot = bank.snapshot() if bank is not None and not lookup else None
    rng = torch.Generator().manual_seed(seed + 10007)
    losses, accuracies = Counter(), Counter()
    for x, y in zip(images.split(cfg.batch_size), labels.split(cfg.batch_size)):
        cue = corrupt_images(x, *corruption, rng).to(cfg.device) if corruption else None
        x, y = x.to(cfg.device), y.to(cfg.device)
        hidden = model.encoder(x if cue is None else cue)
        paths = {"direct": hidden}
        if lookup:
            paths["memory"] = bank(hidden)
        elif bank is not None:
            paths["memory"], weights = bank.read(hidden, snapshot, cfg.beta)
            if bank.calibrated:
                paths["calibrated_recall"] = bank.calibrated_read(hidden, weights, snapshot[2])
        for name, features in paths.items():
            output = model.head(features)
            loss, accuracy = measure(task, output, x, y)
            if task == "autoencoder":
                accuracy = (output - x).abs().le(PIXEL_TOLERANCE).flatten(1).double().mean(1)
            losses[name] += loss.double().sum()
            accuracies[name] += accuracy.double().sum()
    return {name: {"loss": losses[name].item() / len(images), "accuracy": accuracies[name].item() / len(images)}
            for name in losses}


def primary_scores(metrics, task):
    metric = "accuracy" if task == "classification" else "loss"
    return {path: values[metric] for path, values in metrics.items()}


def training_clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def result_directory(parent, cfg, model, train_subset, test_subset):
    """Keep the same experiment discoverable after restarting the notebook."""
    spec = dict(memory_initialization=INITIALIZATION, settings=asdict(cfg), model=str(model),
                train_subset=train_subset, test_subset=test_subset,
                input_mean=model.encoder.input_mean, input_std=model.encoder.input_std)
    key = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    return Path(parent) / key


def result_file(directory, seed, method):
    slug = {JKU_RANDOM: "jku_random", JKU_WARMUP: "jku_warmup"}.get(method, method.lower().replace(' ', '_'))
    return Path(directory) / f"seed{seed}_{slug}.json"


def run_method(method, *, dataset, task, make_model, make_split, cfg, output_dir):
    """Retrain a fresh network for each seed and save this method's results."""
    return run_comparison(dataset, task, make_model, make_split, cfg, output_dir, methods=(method,))


def run_comparison(dataset, task, make_model, make_split, cfg, output_dir=None, methods=ALL_METHODS):
    """Give each method and seed a newly initialized model and optimizer."""
    partitions = {"classification": 10, "autoencoder": 1}[task]
    methods = tuple(JKU_WARMUP if method == JKU else method for method in methods)
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(ALL_METHODS):
        raise ValueError("Choose distinct methods from ALL_METHODS.")
    if not cfg.seeds or len(set(cfg.seeds)) != len(cfg.seeds) or min(cfg.epochs, cfg.batch_size, cfg.threads) < 1 or cfg.learning_rate <= 0:
        raise ValueError("Choose distinct seeds and positive training settings.")
    if set(methods) - {BASELINE} and (cfg.epochs < 2 or cfg.capacity < 1):
        raise ValueError("Memory training needs a positive capacity and a post-warm-up epoch.")
    if set(methods) - {BASELINE, JKU_RANDOM} and (
        cfg.capacity % partitions or cfg.capacity // partitions < 2
        or cfg.reference_size < cfg.capacity or not 0 <= cfg.mse_tie < 1 or cfg.beta <= 0
    ):
        raise ValueError("Memory training needs a post-warm-up epoch and valid capacity, reference size and routing settings.")
    requested = asdict(cfg)
    layer_type = official_layer() if any(method in JKU_METHODS for method in methods) else None
    cfg = replace(cfg, device=str(resolve_device(cfg.device)))
    torch.set_num_threads(cfg.threads)
    records = []
    for seed in cfg.seeds:
        split = make_split(seed)
        for method in methods:
            print(f"{dataset} {task} | seed {seed} | training {method} on {cfg.device}", flush=True)
            torch.manual_seed(seed)
            model = make_model().to(cfg.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
            bank = None
            history = []
            rng = torch.Generator(device=cfg.device).manual_seed(seed + 117)
            for epoch in range(1, cfg.epochs + 1):
                start = training_clock(cfg.device)
                order = epoch_order(split, seed, epoch)
                counts = {}
                metric_name = "direct_train_metric"
                if bank is None or method in JKU_METHODS:
                    metric = gradient_epoch(model, optimizer, split, order, task, cfg, lookup=bank)
                    if bank is not None:
                        metric_name = "lookup_train_metric"
                else:
                    previous_score = task_score(task, history[-1]["direct_train_metric"])
                    metric, counts = writer_epoch(model, optimizer, bank, split, task, cfg, epoch, order,
                                                  previous_score, rng)
                if epoch == 1 and method != BASELINE:
                    model.eval()
                    groups = split.train_labels if task == "classification" else torch.zeros_like(split.train_labels)
                    # A random lookup only needs the encoder output width, independent of class coverage.
                    reference_ids = (order[:1] if method == JKU_RANDOM else
                                     warmup_reference_ids(order, groups, partitions, cfg.capacity, cfg.reference_size))
                    hidden = encode(model, split.train_images[reference_ids], cfg.batch_size)
                    reference_groups = groups[reference_ids].to(cfg.device)
                    if method in JKU_METHODS:
                        bank = JKULookup(layer_type, hidden, reference_groups, partitions, cfg.capacity, seed,
                                         random_slots=method == JKU_RANDOM)
                        optimizer.add_param_group({"params": bank.parameters()})
                    else:
                        bank = Memory(method, hidden, reference_groups, partitions, cfg.capacity, seed,
                                      reference_ids=reference_ids)
                if epoch == cfg.epochs and method == "Recall Adaptive GASS":
                    bank.calibrate(model, split.train_images, groups, seed, cfg.batch_size)
                seconds = training_clock(cfg.device) - start
                train = evaluate_metrics(model, bank, split.train_images, split.train_labels, task, cfg, seed)
                val = evaluate_metrics(model, bank, split.val_images, split.val_labels, task, cfg, seed)
                history.append(dict(epoch=epoch, train=train, validation=val, training_seconds=seconds,
                                    **{metric_name: metric}, **counts))
                path = "direct" if bank is None else "memory"
                slot_summary = ""
                if bank is not None:
                    history[-1]["slots"] = bank.usage.stats["count"]["final"]
                    slot_summary = f" | active slots {history[-1]['slots']}"
                print(f"  Epoch {epoch}/{cfg.epochs} ({path}) | train acc {train[path]['accuracy']:.2%}, "
                      f"loss {train[path]['loss']:.4f} | val acc {val[path]['accuracy']:.2%}, "
                      f"loss {val[path]['loss']:.4f} | training {seconds:.1f} s{slot_summary}", flush=True)
            test_metrics = {view: evaluate_metrics(model, bank, split.test_images, split.test_labels, task, cfg, seed, corruption)
                            for view, corruption in TEST_VIEWS.items()}
            test = {view: primary_scores(values, task) for view, values in test_metrics.items()}
            total_seconds = sum(item["training_seconds"] for item in history)
            row = dict(dataset=dataset, task=task, seed=seed, method=method, settings=requested, device=cfg.device,
                       prototype_usage=bank.usage.stats if bank is not None else PrototypeUsage().stats,
                       memory_initialization=INITIALIZATION if bank is not None else None,
                       memory_write_device=str(bank.write_device) if bank is not None else None,
                       train_images=len(split.train_images), val_images=len(split.val_images), test_images=len(split.test_images),
                       warmup_score=task_score(task, history[0]["direct_train_metric"]), history=history,
                       validation=primary_scores(val, task), test=test, test_metrics=test_metrics,
                       training_seconds=total_seconds)
            if method in JKU_METHODS:
                row["memory_initialization"] = bank.initialization
                row["jku_lookup"] = bank.description()
            if output_dir is not None:
                directory = Path(output_dir)
                directory.mkdir(parents=True, exist_ok=True)
                destination = result_file(directory, seed, method)
                with NamedTemporaryFile("w", dir=directory, delete=False, encoding="utf-8") as handle:
                    json.dump(row, handle, indent=2, allow_nan=False)
                Path(handle.name).replace(destination)
            records.append(row)
            print(f"{dataset} {task} | seed {seed} | {method} | clean test acc {test_metrics['clean'][path]['accuracy']:.2%}, "
                  f"loss {test_metrics['clean'][path]['loss']:.4f} | total training {total_seconds:.1f} s", flush=True)
    return records


def comparison_table(records, view="clean"):
    """Compare complete per-seed records, pairing baseline differences by seed."""
    task = records[0]["task"]
    scale, metric = (100., "accuracy (%)") if task == "classification" else (1., "pixel MSE")
    precision = 2 if task == "classification" else 5
    lines = [f"| Training method | Seeds | Direct {metric} | With memory {metric} | Direct − baseline | Memory − baseline | Memory − direct | Calibrated recall |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    baseline = {r["seed"]: r["test"][view]["direct"] for r in records if r["method"] == BASELINE}

    def fmt(values):
        numbers = [v * scale for v in values]
        value = f"{mean(numbers):.{precision}f}"
        return value if len(numbers) == 1 else f"{value} ± {stdev(numbers):.{precision}f}"
    for method in ALL_METHODS:
        scores = {r["seed"]: r["test"][view] for r in records if r["method"] == method}
        if not scores:
            continue
        cells = [method, str(len(scores)), fmt(s["direct"] for s in scores.values())]
        if method == BASELINE:
            cells += ["—"] * 5
        else:
            cells.append(fmt(s["memory"] for s in scores.values()))
            for path in ("direct", "memory"):
                delta = fmt(s[path] - baseline[i] for i, s in scores.items()) if scores.keys() <= baseline.keys() else "—"
                cells.append(delta)
            cells.append(fmt(s["memory"] - s["direct"] for s in scores.values()))
            cells.append(fmt(s["calibrated_recall"] for s in scores.values()) if method == "Recall Adaptive GASS" else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_saved_results(directory, dataset, task, cfg):
    """Read the selected study from disk, including completed seeds of partial runs."""
    records, missing = [], []
    expected = json.loads(json.dumps(asdict(cfg)))
    for method in ALL_METHODS:
        missing_seeds = []
        for seed in cfg.seeds:
            path = result_file(directory, seed, method)
            stored_method = method
            if method == JKU_WARMUP and not path.is_file():
                stored_method = JKU
                path = result_file(directory, seed, stored_method)
            if not path.is_file():
                missing_seeds.append(str(seed))
                continue
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row["dataset"], row["task"], row["method"], row["seed"], row["settings"]) != (dataset, task, stored_method, seed, expected):
                raise ValueError(f"Result does not match the selected experiment: {path}")
            if method in JKU_METHODS:
                protocol = RANDOM_INITIALIZATION if method == JKU_RANDOM else INITIALIZATION
                if row.get("memory_initialization") != protocol:
                    raise ValueError(f"Result has the wrong JKU slot initialization: {path}")
                row["method"] = method
            records.append(row)
        if missing_seeds:
            missing.append(f"{method} ({', '.join(missing_seeds)})")
    protocols = {row.get("memory_initialization") for row in records if row["method"] not in (BASELINE, JKU_RANDOM)}
    if len(protocols) > 1:
        raise ValueError("The results directory mixes different memory initialization protocols.")
    return records, missing
