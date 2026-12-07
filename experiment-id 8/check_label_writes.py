"""Change only training labels and trace which Experiment 8 states depend on them."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from experiment import (
    ALPHABET,
    BATCH_SIZE,
    LENGTH,
    ROOT,
    build_lookup,
    evaluate,
    fit,
    notebook_split,
    predict,
    read_symbols,
    sequences,
    training_reference,
)
from torch.nn import functional as F

SEED, SHUFFLE_SEED, EPOCHS = 42, 2026, 18
SYSTEMS = ("jku", "dynamic", "gass")


def state_digest(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(str((name, value.shape, value.dtype)).encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def fold_lookup(lookup, head, table, test):
    # For one-hot tokens, lookup(x) = x @ table. Absorb table into each position's weights.
    weights = (head.weight.reshape(LENGTH, ALPHABET) @ table.T).reshape_as(head.weight)
    max_error, disagreements = 0., 0
    for batch in test.split(BATCH_SIZE):
        original = predict(lookup, head, batch)
        folded = F.linear(batch.flatten(1), weights, head.bias).squeeze(1)
        max_error = max(max_error, (original - folded).abs().max().item())
        disagreements += int(((original > 0) != (folded > 0)).sum())
    return {"max_abs_logit_difference": max_error, "prediction_disagreements": disagreements}


def run_condition(shuffle):
    torch.set_num_threads(1)
    (x, y), validation = notebook_split()
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(SHUFFLE_SEED))
    labels = y[order] if shuffle else y
    test = sequences(4096, seed=44)
    reference, slots = training_reference(x, SEED)
    results = {}
    for system in SYSTEMS:
        trace = {"initial": [], "batch": [], "epoch": []}

        def observe(event, lookup, head, trace=trace):
            trace[event].append(state_digest(lookup))
            if event == "initial":
                trace["initial_head"] = state_digest(head)

        lookup, head, _ = fit(system, (x, labels), validation, reference=reference, slots=slots,
                              seed=SEED, epochs=EPOCHS, observe=observe)
        scores = evaluate(lookup, head, test)
        with torch.no_grad():
            table = read_symbols(lookup, torch.eye(ALPHABET).unsqueeze(0)).squeeze(0)
            result = {"trace": trace, "table": table.numpy(), "head": head.weight.detach().numpy(),
                      "test": scores, "task_trainable_lookup_parameters":
                      sum(p.numel() for p in lookup.parameters() if p.requires_grad)}
            if system == "jku":
                result["stored_patterns"] = lookup.lookup_weights.detach().numpy()
                result["folded"] = fold_lookup(lookup, head, table, test[0])
        results[system] = result
        print(f"{system}, shuffled={shuffle}: {scores['correct']}/{scores['count']}", flush=True)
    return int((y != labels).sum()), results


def compare(original, shuffled):
    a, b = original["trace"], shuffled["trace"]
    if a["initial"] != b["initial"] or a["initial_head"] != b["initial_head"]:
        raise ValueError("Initial lookup or classifier differs between the paired runs.")
    result = {"identical_initial_lookup_and_head": True,
              "task_trainable_lookup_parameters": original["task_trainable_lookup_parameters"]}
    for event in ("batch", "epoch"):
        differences = [left != right for left, right in zip(a[event], b[event], strict=True)]
        result[event + "_checkpoints"] = len(differences)
        result[event + "_lookup_states_different"] = sum(differences)
    result["original_lookup_changed_from_initial"] = a["initial"][0] != a["epoch"][-1]
    for field in ("table", "head", "stored_patterns"):
        if field in original:
            result[field + "_max_abs_difference"] = float(abs(original[field] - shuffled[field]).max())
    for name, run in (("original", original), ("shuffled", shuffled)):
        result[name + "_test"] = run["test"]
        if "folded" in run:
            result[name + "_folded"] = run["folded"]
    return result


def control_runs(seed):
    torch.set_num_threads(1)
    train, validation = notebook_split()
    test = sequences(4096, seed=44)
    reference, slots = training_reference(train[0], seed)
    controls = {}
    for system in ("jku", "jku_frozen", "plain_matrix"):
        torch.manual_seed(seed)
        initial = build_lookup(system, slots, reference, seed)
        with torch.no_grad():
            table = read_symbols(initial, torch.eye(ALPHABET).unsqueeze(0)).squeeze(0)
        if system == "jku":
            original_table = table.clone()
        counts = {}

        def record_gradients(event, lookup, head, counts=counts):
            if event == "batch":
                n = sum(p.numel() for p in lookup.parameters() if p.grad is not None)
                counts.setdefault("first_batch", n)
                counts["max_per_batch"] = max(n, counts.get("max_per_batch", 0))

        lookup, head, training = fit(system, train, validation, seed=seed, epochs=EPOCHS,
                                     reference=reference, slots=slots, observe=record_gradients)
        history = training["history"]
        controls[system] = {
            "initial_table_max_abs_difference_to_jku": (table - original_table).abs().max().item(),
            "trainable_parameters_including_head": training["trainable_parameters"],
            "lookup_parameter_elements_with_grad_tensor": counts,
            "epoch_one_validation_accuracy": history[0]["validation"]["accuracy"],
            "first_epoch_at_99pct_validation": next((row["epoch"] for row in history
                if row["validation"]["accuracy"] >= .99), None),
            "test": evaluate(lookup, head, test),
        }
    return controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--controls", action="store_true",
                        help="Compare supervised JKU with a frozen lookup and a trainable symbol matrix.")
    args = parser.parse_args()
    report = {"epochs": EPOCHS, "train_count": 3072, "torch": str(torch.__version__)}
    if args.controls:
        report["controls_by_seed"] = {seed: control_runs(seed) for seed in (42, 43, 44)}
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            (_, original), (changed, shuffled) = pool.map(run_condition, (False, True))
        report.update(training_seed=SEED, label_permutation_seed=SHUFFLE_SEED, labels_changed=changed,
                      systems={name: compare(original[name], shuffled[name]) for name in SYSTEMS})
    filename = "lookup_controls.json" if args.controls else "label_writes.json"
    output = args.output or ROOT / "reports" / "experiment8_latch" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
