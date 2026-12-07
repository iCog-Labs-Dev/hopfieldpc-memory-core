"""Train the supervised JKU lookup and ablate its read on paired clean test examples."""
import argparse
import hashlib
import json
import sys
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path

import torch
from hflayers import HopfieldLayer
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from benchmarks.mnist_baseline import load_mnist

latch = import_module("experiment-id 8.experiment")
SLOTS = 20
DIGIT_DIM = 32
DIGIT_BATCH = 256
MODES = ("enabled", "bypass", "values_rotated", "keys_and_values_rotated")


def modules(task):
    if task == "latch":
        return nn.ModuleDict({
            "encoder": nn.Identity(), "lookup": HopfieldLayer(latch.ALPHABET, quantity=SLOTS),
            "head": nn.Linear(latch.LENGTH * latch.ALPHABET, 1),
        })
    return nn.ModuleDict({
        "encoder": nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, DIGIT_DIM)),
        "lookup": HopfieldLayer(DIGIT_DIM, quantity=SLOTS), "head": nn.Linear(DIGIT_DIM, 10),
    })


def queries(model, x):
    z = model["encoder"](x)
    return z.unsqueeze(1) if z.ndim == 2 else z


def train(task, data, seed, epochs):
    x, y = data[0]
    if task == "latch":
        reference, slots = latch.training_reference(x, seed)
        lookup, head, run = latch.fit("jku", data[0], data[1], reference=reference,
                                      slots=slots, seed=seed, epochs=epochs)
        assert slots == SLOTS
        return nn.ModuleDict({"encoder": nn.Identity(), "lookup": lookup, "head": head}), run["history"]
    torch.manual_seed(seed)
    model = modules(task)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    order = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids in torch.randperm(len(y), generator=order).split(DIGIT_BATCH):
            q = queries(model, x[ids])
            logits = model["head"](model["lookup"](q).flatten(1))
            loss = F.cross_entropy(logits, y[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.detach().item() * len(ids)
        history.append({"epoch": epoch, "train_cross_entropy": total_loss / len(y)})
        print(f"MNIST seed {seed}, epoch {epoch}/{epochs}, loss {total_loss / len(y):.4f}", flush=True)
    return model, history


def digest_tensors(named_tensors):
    digest = hashlib.sha256()
    for name, tensor in sorted(named_tensors):
        digest.update(f"{name} {tensor.dtype} {list(tensor.shape)}\n".encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def slot_control(lookup, q, shift, rotate_keys=False):
    # The default HopfieldLayer ties the raw key and value slot tensors.
    # Rotate row references passed to the public tuple-input API at read time.
    assert lookup.target_weights is None and lookup.batch_first
    keys = lookup.lookup_weights.expand(len(q), -1, -1)
    values = lookup.lookup_weights.roll(shift, dims=1).expand_as(keys)
    return lookup.hopfield((values if rotate_keys else keys, q, values))


def latch_linear_weight(model):
    # Each position sees only one of 20 symbols. Compose the entire learned
    # symbol table with the position-specific classifier, including all JKU biases.
    table = model["lookup"](torch.eye(latch.ALPHABET).unsqueeze(0))[0]
    head = model["head"]
    return (head.weight.reshape(latch.LENGTH, latch.ALPHABET) @ table.T).reshape_as(head.weight)


def as_class_logits(output):
    # Cross-entropy with logits [0, b] equals binary cross-entropy with logit b.
    return torch.cat((torch.zeros_like(output), output), dim=1) if output.shape[1] == 1 else output


@torch.inference_mode()
def evaluate(task, model, test):
    model.eval().requires_grad_(False)
    x, y = test
    y = y.long()
    modes = list(MODES)
    head, lookup = model["head"], model["lookup"]
    compiled = None
    if task == "latch":
        compiled = latch_linear_weight(model)
        modes.append("compiled_linear")
    outputs = {mode: [] for mode in modes}
    # Exhaust each nonidentity cyclic assignment. Across the 19 shifts and
    # the intact read, each key receives each of the 20 values exactly once.
    rotation_hits = [0] * SLOTS
    offset = 0
    for batch in x.split(latch.BATCH_SIZE if task == "latch" else DIGIT_BATCH):
        q = queries(model, batch)
        features = {"enabled": lookup(q), "bypass": q,
                    "values_rotated": slot_control(lookup, q, 1),
                    "keys_and_values_rotated": slot_control(lookup, q, 1, rotate_keys=True)}
        for mode, feature in features.items():
            outputs[mode].append(as_class_logits(head(feature.flatten(1))))
        batch_y = y[offset:offset + len(batch)]
        for shift in range(2, SLOTS):
            values = slot_control(lookup, q, shift)
            preds = as_class_logits(head(values.flatten(1))).argmax(1)
            rotation_hits[shift] += int((preds == batch_y).sum())
        offset += len(batch)
        if compiled is not None:
            outputs["compiled_linear"].append(as_class_logits(F.linear(batch.flatten(1), compiled, head.bias)))
    logits = {mode: torch.cat(rows) for mode, rows in outputs.items()}
    full = logits["enabled"]
    full_pred = full.argmax(1)
    full_hit = full_pred == y
    metrics = {}
    for mode, scores in logits.items():
        if not scores.isfinite().all():
            raise FloatingPointError(f"Nonfinite {mode} logits")
        pred = scores.argmax(1)
        hit = pred == y
        metrics[mode] = {
            "correct": int(hit.sum()), "accuracy": hit.double().mean().item(),
            "cross_entropy": F.cross_entropy(scores.double(), y).item(),
            "enabled_only_correct": int((full_hit & ~hit).sum()),
            "condition_only_correct": int((~full_hit & hit).sum()),
            "changed_predictions": int((pred != full_pred).sum()),
            "max_abs_logit_change": (scores - full).abs().max().item(),
        }
    for mode in ("keys_and_values_rotated", "compiled_linear"):
        if mode in logits:
            torch.testing.assert_close(logits[mode], full, rtol=1e-5, atol=1e-4)
    rotation_hits[:2] = [metrics["enabled"]["correct"], metrics["values_rotated"]["correct"]]
    return metrics, rotation_hits


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    upstream = distribution("hopfield-layers")
    source = json.loads(upstream.read_text("direct_url.json") or "{}")
    for task in args.tasks:
        if task == "mnist":
            x, y, tx, ty = load_mnist(ROOT / "data")
            data = ((x, y), None, (tx, ty))
        else:
            data = (*latch.notebook_split(), latch.sequences(4096, seed=44))
        tx, ty = data[2]
        test_hash = digest_tensors([("inputs", tx), ("labels", ty)])
        for seed in args.seeds:
            tag = f"{task}_seed{seed}_epochs{args.epochs}"
            checkpoint = args.checkpoint_dir / f"{tag}.pt"
            if not args.eval_only:
                model, history = train(task, data, seed, args.epochs)
                temporary = checkpoint.with_suffix(".pt.tmp")
                torch.save({"state": model.state_dict(), "history": history, "task": task,
                            "epochs": args.epochs, "seed": seed}, temporary)
                temporary.replace(checkpoint)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (saved["task"], saved["epochs"], saved["seed"]) != (task, args.epochs, seed):
                raise ValueError(f"Unexpected checkpoint metadata in {checkpoint}")
            model = modules(task)
            model.load_state_dict(saved["state"], strict=True)
            before = digest_tensors(model.state_dict().items())
            metrics, rotation_hits = evaluate(task, model, data[2])
            after = digest_tensors(model.state_dict().items())
            if after != before:
                raise RuntimeError("Evaluation changed a checkpoint tensor")
            report = {
                "task": task, "seed": seed, "epochs": args.epochs, "train_count": len(data[0][1]),
                "test_count": len(ty), "test_sha256": test_hash, "slots": SLOTS,
                "batch_size": latch.BATCH_SIZE if task == "latch" else DIGIT_BATCH,
                "threads": args.threads, "device": "cpu", "torch": str(torch.__version__),
                "hopfield_layers": upstream.version, "upstream_commit": source.get("vcs_info", {}).get("commit_id"),
                "parameter_counts": {name: sum(p.numel() for p in mod.parameters()) for name, mod in model.items()},
                "state_sha256_before": before, "state_sha256_after": after,
                "history": saved["history"], "metrics": metrics,
                "correct_by_value_shift": rotation_hits,
            }
            path = args.output_dir / f"{tag}.json"
            temp = path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(path)
            print(f"{tag}: " + ", ".join(f"{k} {v['accuracy']:.2%}" for k, v in metrics.items()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=["mnist", "latch"], default=["mnist", "latch"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "reports" / "experiment10_ablation")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and thread count and distinct seeds.")
    run(args)
