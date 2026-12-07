"""Train direct MNIST models with an online Experiment 11 memory observer."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from gass_reader import FrozenGASS
from hopfield_writes import add_hopfield_write, arm_suffix, selected_bank
from online_gass import (
    PROFILES,
    RETRIEVAL_COMPARISON,
    RETRIEVAL_RULES,
    WARMUP_MODES,
    OnlineGASS,
    add_write_option,
    warmup_indices,
    write_suffix,
)

from benchmarks.mnist_baseline import ClassifierHead, MnistEncoder, load_mnist
from hopfieldpc.gass import HopfieldGASS as HopfieldGASS


class DigitModel(nn.Module):
    def __init__(self, task, dim):
        super().__init__()
        self.task = task
        self.encoder = MnistEncoder(c1=8, c2=16, hidden=128, embed_dim=dim)
        if task == "classification":
            self.head = ClassifierHead(embed_dim=dim)
        elif task == "autoencoder":
            self.head = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 784),
                                      nn.Sigmoid(), nn.Unflatten(1, (1, 28, 28)))
        else:
            raise ValueError(f"Unknown task {task}")

    def per_image_loss(self, output, images, labels):
        if self.task == "classification":
            return F.cross_entropy(output, labels, reduction="none")
        return (output - images).square().flatten(1).mean(1)


def corrupt(hidden, generator, erase_prob, noise_std):
    """Zero erased coordinates. Add Gaussian noise scaled by each clean vector's RMS."""
    return corrupt_with_mask(hidden, generator, erase_prob, noise_std)[0]


def corrupt_with_mask(hidden, generator, erase_prob, noise_std):
    """Use the original draws and retain the simulator's observed-coordinate mask for evaluation."""
    scale = hidden.square().mean(1, keepdim=True).sqrt()
    noise = torch.randn(hidden.shape, generator=generator, device=hidden.device, dtype=hidden.dtype)
    erased = torch.rand(hidden.shape, generator=generator, device=hidden.device) < erase_prob
    return (hidden + noise_std * scale * noise).masked_fill(erased, 0), ~erased


CALIBRATION_LEVELS = (
    [(0.0, 0.0)] * 4
    + [(a, a) for a in (0.10, 0.25, 0.45, 0.65)]
    + [(0.0, a) for a in (0.10, 0.25, 0.45, 0.65)]
    + [(a, 0.0) for a in (0.10, 0.25, 0.45, 0.65)]
)


@torch.no_grad()
def encode(model, images, batch_size):
    device = next(model.parameters()).device
    return torch.cat([model.encoder(x.to(device)) for x in images.split(batch_size)])


@torch.no_grad()
def calibration_data(model, images, seed, batch_size, *, include_masks=False):
    """Select training-only clean references and independent pairs for noise calibration."""
    ids = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed + 11))[:24000]
    hidden = encode(model, images[ids], batch_size)
    split = (len(hidden) + 1) // 2
    reference = hidden[:split]
    targets = hidden[split:] if len(hidden) > 1 else hidden
    # Even a tiny smoke-test split should exercise every calibration condition.
    if len(targets) < len(CALIBRATION_LEVELS):
        targets = targets.repeat(((len(CALIBRATION_LEVELS) + len(targets) - 1) // len(targets), 1))
    rng = torch.Generator(device=hidden.device).manual_seed(seed + 12)
    batches = [corrupt_with_mask(h, rng, p, s) for h, (p, s) in
               zip(targets.tensor_split(len(CALIBRATION_LEVELS)), CALIBRATION_LEVELS, strict=True)]
    cues, masks = zip(*batches, strict=True)
    result = reference, targets, torch.cat(cues)
    return (*result, torch.cat(masks)) if include_masks else result


RECALL_METRICS = ("prewrite_clean_mse", "prewrite_corrupted_mse", "corrupted_bypass_mse")


def train(model, bank, data, args):
    """Single-bank entry point, also used by the direct-training isolation check."""
    return train_banks(model, {"single": bank}, data, args)["single"]


class EpochWrites:
    def __init__(self):
        self.examples = self.accepted = self.slot_visits = 0
        self.actions = Counter()
        self.sums = Counter()
        self.slots = []

    def record(self, write):
        n, k = write["examples"], write["slots"]
        self.examples += n
        self.slot_visits += k
        self.accepted += int(write["accepted"])
        self.actions[write["action"]] += 1
        self.slots.append(k)
        for key in RECALL_METRICS:
            self.sums[key] += n * write[key]
        self.sums["step_mean_Q"] += write["mean_Q_used"]
        for key in ("write_displacement_mse", "mean_Q_used", "mean_gain"):
            self.sums[key] += k * write[key]

    def summary(self):
        if not self.examples:
            return {"scored_examples": 0}
        return {
            "scored_examples": self.examples, "accepted_writes": self.accepted,
            "actions": dict(self.actions), "slots_by_step": self.slots,
            **{k: self.sums[k] / self.examples for k in RECALL_METRICS},
            "step_mean_Q": self.sums["step_mean_Q"] / len(self.slots),
            **{k: self.sums[k] / self.slot_visits for k in ("write_displacement_mse", "mean_Q_used", "mean_gain")},
        }


def train_banks(model, banks, data, args, *, mean_q_sources=None, warmup_modes=None, associative_bank=None):
    images, labels = data
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    order_rng = torch.Generator().manual_seed(args.seed + 1)
    noise_rng = torch.Generator(device=device).manual_seed(args.seed + 2)
    histories = {name: [] for name in banks}
    mean_q_sources = mean_q_sources or {}
    if warmup_modes is None:
        mode = getattr(args, "warmup", "none")
        warmup_modes = {name: name if mode == "compare" else mode for name, bank in banks.items() if bank is not None}
    if any(name not in banks or banks[name] is None or mode not in WARMUP_MODES
           for name, mode in warmup_modes.items()):
        raise ValueError("Specify a valid warm-up schedule for each participating bank")
    order = list(banks)
    for matched, source in mean_q_sources.items():
        if (order.index(source) >= order.index(matched) or banks[matched].process_noise != "fixed"
                or banks[source].process_noise != "local"):
            raise ValueError("Each mean-matched bank requires an earlier local bank and a scalar write variance")
    adaptive = [name for name, bank in banks.items() if bank is not None and bank.process_noise != "fixed"]
    # A diagnostic only. Preserve the exact cues and targets that passed through epoch one.
    probe_count = min(512, len(images) - 1)
    clean_probe, corrupted_probe = [], []
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        seen = 0
        drift_sum = 0.
        records = {name: EpochWrites() for name in banks}
        warming = {name for name in banks if epoch == 1 and warmup_modes.get(name, "none") != "none"}
        for ids in torch.randperm(len(images), generator=order_rng).split(args.batch_size):
            x, y = images[ids].to(device), labels[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            h = model.encoder(x)
            loss = model.per_image_loss(model.head(h), x, y).mean()
            target = h.detach()
            if associative_bank is not None:
                associative_bank.write(target)
            damaged = corrupt(target, noise_rng, args.erase_prob, args.noise_std)
            writes = {}
            for name, bank in banks.items():
                if bank is None or name in warming:
                    continue
                if name in mean_q_sources:
                    # This batch's selected donor layout includes newly initialized and surviving slots.
                    source_write = writes[mean_q_sources[name]]
                    if source_write is not None:
                        bank.Q = source_write["mean_Q_used"]
                write = bank.observe(target, damaged)
                writes[name] = write
                if write is not None:
                    records[name].record(write)
            seen += len(x)
            if epoch == 1 and (writes or warming) and seen > len(images) - probe_count:
                n = min(len(x), seen - (len(images) - probe_count))
                clean_probe.append(target[-n:].clone())
                corrupted_probe.append(damaged[-n:].clone())
            loss.backward()
            optimizer.step()
            if adaptive:
                with torch.no_grad():
                    # MnistEncoder has neither stochastic layers nor running statistics.
                    drift = (model.encoder(x).double() - target.double()).square().mean(1)
                drift_sum += drift.sum().item()
                for name in adaptive:
                    if name in writes:
                        banks[name].update_process_noise(drift, writes[name])
            total_loss += loss.item() * len(x)
        if epoch == 1 and clean_probe:
            probe_y, probe_q = torch.cat(clean_probe), torch.cat(corrupted_probe)
            clean_probe.clear()
            corrupted_probe.clear()
        clustered = [banks[name] for name in banks if name in warming and warmup_modes[name] == "cluster"]
        if clustered:
            ids = warmup_indices(len(images), args.capacity, args.seed)
            model.eval()
            reference = encode(model, images[ids], args.batch_size)
            for bank in clustered:
                bank.warm_start(reference, args.seed)
            model.train()
        for name, bank in banks.items():
            row = dict(epoch=epoch, direct_task_loss=total_loss / seen, **records[name].summary())
            if bank is not None:
                row.update(R=bank.R, global_Q_end=bank.Q,
                           slots_end=0 if bank.centers is None else len(bank.centers))
                if bank.slot_process_noise is not None:
                    row["slot_Q_end"] = bank.slot_process_noise.tolist()
                if probe_count and bank.centers is not None:
                    row["epoch1_probe"] = {
                        "count": len(probe_y),
                        "clean_mse": (bank.read(probe_y) - probe_y).double().square().mean().item(),
                        "corrupted_mse": (bank.read(probe_q) - probe_y).double().square().mean().item(),
                    }
            if adaptive:
                row["encoder_drift_mse"] = drift_sum / seen
            histories[name].append(row)
        print(f"{model.task} epoch {epoch}/{args.epochs}  direct loss {total_loss / seen:.5f}"
              f"  banks {', '.join(banks)}", flush=True)
    return histories


def paired(bypass, memory):
    bypass, memory = torch.cat(bypass).double(), torch.cat(memory).double()
    differences = memory - bypass
    delta = differences.mean().item()
    ci = None
    if len(differences) > 1:
        margin = 1.96 * differences.std().item() / math.sqrt(len(differences))
        ci = [delta - margin, delta + margin]
    return {"bypass": bypass.mean().item(), "memory": memory.mean().item(), "delta": delta, "ci95": ci}


def evaluate(model, bank, data, args):
    results, _ = evaluate_banks(model, {"single": bank}, data, args)
    return results["single"]


@torch.inference_mode()
def evaluate_banks(model, banks, data, args, reference="fixed", *, contrasts=None):
    """One frozen checkpoint and identical test cues for every arm and the bypass."""
    model.eval()
    images, labels = data
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(args.seed + 3)
    loss_name = "pixel_mse" if model.task == "autoencoder" else "cross_entropy"
    names = ["hidden_mse", loss_name]
    if model.task == "classification":
        names.append("accuracy")
    samples = {mode: {view: {metric: [] for metric in names} for view in ("clean", "corrupted")}
               for mode in ("bypass", *banks)}
    digit_counts = {mode: {view: torch.zeros(10, dtype=torch.long) for view in samples[mode]}
                   for mode in banks} if model.task == "classification" else {}
    for x, y in zip(images.split(args.batch_size), labels.split(args.batch_size)):
        x, y = x.to(device), y.to(device)
        target = model.encoder(x)
        damaged = corrupt(target, generator, args.erase_prob, args.noise_std)
        for view, cue in (("clean", target), ("corrupted", damaged)):
            features = {"bypass": cue, **{mode: bank.read(cue) for mode, bank in banks.items()}}
            for mode, h in features.items():
                output = model.head(h)
                scores = samples[mode][view]
                scores["hidden_mse"].append((h - target).square().mean(1).cpu())
                scores[loss_name].append(model.per_image_loss(output, x, y).cpu())
                if model.task == "classification":
                    predicted = output.argmax(1)
                    scores["accuracy"].append((predicted == y).cpu())
                    if mode in digit_counts:
                        digit_counts[mode][view] += torch.bincount(predicted.cpu(), minlength=10)
    tolerance = args.ae_tolerance if model.task == "autoencoder" else args.ce_tolerance
    results = {}
    for mode in banks:
        result = {view: {k: paired(samples["bypass"][view][k], rows) for k, rows in metrics.items()}
                  for view, metrics in samples[mode].items()}
        ci = result["clean"][loss_name]["ci95"]
        result["clean_equivalence"] = {
            "metric": loss_name, "tolerance": tolerance,
            "within_tolerance": None if ci is None else -tolerance <= ci[0] and ci[1] <= tolerance,
        }
        if mode in digit_counts:
            result["predicted_digit_counts"] = {view: counts.tolist() for view, counts in digit_counts[mode].items()}
        results[mode] = result
    if contrasts is None:
        contrasts = {mode: ((mode,), (reference,)) for mode in banks if reference in banks and mode != reference}
    differences = {}
    for name, (positive, negative) in contrasts.items():
        differences[name] = {}
        for view in ("clean", "corrupted"):
            differences[name][view] = {}
            for metric in names:
                # Sum per-image scores so a capacity interaction retains the within-image pairing.
                plus = sum(torch.cat(samples[m][view][metric]).double() for m in positive)
                minus = sum(torch.cat(samples[m][view][metric]).double() for m in negative)
                diff = paired([minus], [plus])
                differences[name][view][metric] = {key: diff[key] for key in ("delta", "ci95")}
    return results, differences


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_write_option(parser)
    add_hopfield_write(parser)
    parser.add_argument("--profile", choices=PROFILES, default="proposal",
                        help="Proposal trains on observed cues; legacy reproduces the original two-view objective")
    parser.add_argument("--readout", choices=("zero-fill", "unmasked", "full"),
                        help="Frozen cue-only posterior, unmasked scalar residual, or ordinary prototype read")
    parser.add_argument("--task", choices=("both", "autoencoder", "classification"), default="both")
    parser.add_argument("--compare-hopfield-gass", action="store_true",
                        help="Also enroll detached vectors in Hopfield GASS from the first batch and score its direct read")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, help="Epochs per model (proposal 20, legacy 2)")
    parser.add_argument("--warmup", choices=(*WARMUP_MODES, "compare"), default="none",
                        help="Compare immediate writes, writes starting at epoch 2, or epoch-1 centroid initialization")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--retain-slots", type=int, default=1,
                        help="Protect up to this many slots from net removal as the bank grows")
    parser.add_argument("--initial-variance", type=float, default=1.)
    parser.add_argument("--variance-floor", type=float, default=1e-6)
    parser.add_argument("--process-variance", type=float, default=0.01)
    parser.add_argument("--retrieval", choices=(*RETRIEVAL_RULES, "compare"),
                        help="hopfield-corrected uses beta=1/R and a prototype-norm log prior")
    parser.add_argument("--process-noise", choices=("fixed", "global", "local", "compare"),
                        help="Compare trains all three memory arms alongside a single model per task")
    parser.add_argument("--drift-beta", type=float, default=0.1, help="EMA weight for measured encoder drift")
    parser.add_argument("--erase-prob", type=float, default=0.35)
    parser.add_argument("--noise-std", type=float, default=0.35)
    parser.add_argument("--ae-tolerance", type=float, default=0.002)
    parser.add_argument("--ce-tolerance", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-limit", type=int, help="Seeded subset from the official train split")
    parser.add_argument("--test-limit", type=int, help="Use only the first N official test images")
    args = parser.parse_args(argv)
    if args.hopfield_write != "baseline":
        args.compare_hopfield_gass = True
    for field, value in PROFILES[args.profile].items():
        if getattr(args, field) is None:
            setattr(args, field, value)
    if args.warmup != "none" and args.epochs < 2:
        parser.error("Warm-up requires at least two epochs")
    if args.warmup == "compare" and "compare" in (args.process_noise, args.retrieval):
        parser.error("Select one noise and retrieval rule for the paired warm-up comparison")
    if not 1 <= args.retain_slots <= args.capacity:
        parser.error("retain-slots must be between 1 and capacity")
    if not 0 <= args.drift_beta <= 1:
        parser.error("drift-beta must be between zero and one")
    if args.profile == "proposal" and args.process_noise in ("local", "compare") and args.drift_beta == 0:
        parser.error("the proposal requires a positive drift-beta for per-prototype adaptation")
    if args.output is None:
        suffix = "" if args.process_noise == "fixed" else f"_noise_{args.process_noise}"
        if args.retrieval != "gaussian":
            suffix += f"_retrieval_{args.retrieval}"
        if args.retain_slots != 1:
            suffix += f"_retain_{args.retain_slots}"
        if args.profile == "proposal":
            suffix = "_proposal" + suffix
        if args.readout != "full":
            suffix += f"_{args.readout}"
        if args.warmup != "none":
            suffix += f"_warmup_{args.warmup}"
        if args.compare_hopfield_gass:
            suffix += "_with_hopfield_gass"
        suffix += write_suffix(args.global_soft_write) + arm_suffix(args)
        args.output = HERE / "results" / f"mnist{suffix}.json"
    if min(args.epochs, args.batch_size, args.dim, args.capacity, args.threads) < 1:
        parser.error("epochs, batch size, dimension, capacity, and threads must be positive")
    if any(n is not None and n < 1 for n in (args.train_limit, args.test_limit)):
        parser.error("Dataset limits must be positive")
    if not 0 <= args.erase_prob <= 1 or not 0 <= args.noise_std < math.inf:
        parser.error("Require 0 <= erase-prob <= 1 and finite nonnegative noise-std")
    if not all(0 <= x < math.inf for x in (args.ce_tolerance, args.ae_tolerance)) or not 0 < args.lr < math.inf:
        parser.error("Tolerances must be finite and nonnegative and lr finite and positive")
    return args


def summarize_arm(history, held_out, *, cue_objective=False):
    count = sum(row["scored_examples"] for row in history)
    stream = {k: sum(row.get(k, 0) * row["scored_examples"] for row in history) / count
              for k in RECALL_METRICS} if count else {}
    if count:
        stream["prewrite_mse"] = (stream["prewrite_corrupted_mse"] if cue_objective else
                                 (stream["prewrite_clean_mse"] + stream["prewrite_corrupted_mse"]) / 2)
    return {"history": history, "stream_examples": count, "stream": stream, "held_out": held_out}


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    x, y, tx, ty = load_mnist(args.data_dir)
    if args.train_limit is not None and args.train_limit < len(x):
        ids = torch.randperm(len(x), generator=torch.Generator().manual_seed(args.seed + 4))[:args.train_limit]
        x, y = x[ids], y[ids]
    tx, ty = tx[:args.test_limit], ty[:args.test_limit]
    settings = {k: v for k, v in vars(args).items() if k not in ("data_dir", "output")}
    report = {"dataset": "MNIST", "train_examples": len(x), "test_examples": len(tx),
              "torch": str(torch.__version__), "config": settings, "tasks": {}}
    tasks = ("autoencoder", "classification") if args.task == "both" else (args.task,)
    for task in tasks:
        torch.manual_seed(args.seed)
        model = DigitModel(task, args.dim).to(args.device)
        noises = ("fixed", "global", "local") if args.process_noise == "compare" else (args.process_noise,)
        rules = RETRIEVAL_COMPARISON if args.retrieval == "compare" else (args.retrieval,)
        schedules = WARMUP_MODES if args.warmup == "compare" else (args.warmup,)
        banks = {}
        warmup_modes = {}
        for rule in rules:
            for noise in noises:
                name = noise if len(rules) == 1 else rule
                if len(noises) > 1 and len(rules) > 1:
                    name = f"{rule}_{noise}"
                for warmup in schedules:
                    arm = warmup if args.warmup == "compare" else name
                    banks[arm] = OnlineGASS(args.capacity, args.initial_variance, args.variance_floor,
                                            args.process_variance, process_noise=noise, drift_beta=args.drift_beta,
                                            retrieval=rule, retain_slots=args.retain_slots, profile=args.profile,
                                            global_soft_write=args.global_soft_write is not False)
                    warmup_modes[arm] = warmup
        reference = next(iter(banks))
        associative_bank = selected_bank(args) if args.compare_hopfield_gass else None
        histories = train_banks(model, banks, (x, y), args, warmup_modes=warmup_modes, associative_bank=associative_bank)
        readers = banks
        if args.readout != "full":
            model.eval()
            calibration = calibration_data(model, x, args.seed, args.batch_size, include_masks=True)
            readers = {name: FrozenGASS.calibrate(bank, *calibration, batch_size=args.batch_size,
                                                  zero_fill=args.readout == "zero-fill")
                       for name, bank in banks.items()}
        evaluating = readers if associative_bank is None else {**readers, "hopfield_gass": associative_bank}
        held_out, versus_reference = evaluate_banks(model, evaluating, (tx, ty), args, reference)
        if associative_bank is not None:
            comparison = {"slots": len(associative_bank.centers), "held_out": held_out["hopfield_gass"],
                          "minus_reference": versus_reference.pop("hopfield_gass")}
        arms = {mode: summarize_arm(history, held_out[mode], cue_objective=args.profile == "proposal")
                for mode, history in histories.items()}
        if len(arms) == 1:
            report["tasks"][task] = arms[reference]
        else:
            difference = f"retrieval_minus_{reference}" if len(rules) > 1 else "adaptive_minus_fixed"
            if args.warmup == "compare":
                difference = "warmup_minus_none"
            report["tasks"][task] = {"arms": arms, difference: versus_reference}
        if associative_bank is not None:
            report["tasks"][task]["hopfield_gass"] = comparison
        if args.readout != "full":
            checkpoint = args.output.parent / f"{args.output.stem}_{task}.pt"
            if checkpoint == args.output:
                raise ValueError("Report and checkpoint paths must differ")
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("wb", dir=checkpoint.parent, delete=False) as tmp:
                torch.save({"task": task, "dim": args.dim, "model": model.state_dict(),
                            **({"hopfield_gass": associative_bank.state_dict()} if associative_bank is not None else {}),
                            "readers": {name: reader.state_dict() for name, reader in readers.items()},
                            "write_variances": {name: {"P": b.variances, "Q_j": b.slot_process_noise}
                                                for name, b in banks.items()}}, tmp)
            Path(tmp.name).replace(checkpoint)
            report["tasks"][task]["checkpoint"] = checkpoint.name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, delete=False, encoding="utf8") as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
