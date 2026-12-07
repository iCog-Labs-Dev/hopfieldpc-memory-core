"""Train the grayscale recall memories for repeated passes over each episode's associations."""
import argparse
import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import distribution
from pathlib import Path

import torch
from torch.nn import functional as F

from recall import (BETA, DELAYS, FIRST_EPISODE, ROOT, SLOTS, WARM_SEED, DynamicMemory, ExternalMemory,
                    GassMemory, episode_inputs, load_data, memories, read_at, save_examples, score, summarize,
                    swap_score, write_pairs)


BATCH_SIZE = 6
LEARNING_RATE = 0.01
PROBE_BETAS = (BETA, 80.)


class TrainableJKU(ExternalMemory):
    """Use the same JKU reader with gradient-trained key and value slots."""

    def __init__(self, keys, values):
        super().__init__("jku_trained_slots", keys, values)
        self.keys = torch.nn.Parameter(self.keys)
        self.values = torch.nn.Parameter(self.values)
        self.optimizer = torch.optim.Adam([self.keys, self.values], lr=LEARNING_RATE)

    def train_batch(self, keys, values):
        self.optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(self.read(keys), values)
        loss.backward()
        self.optimizer.step()

    def write(self, k, v):
        self.train_batch(k.unsqueeze(0), v.unsqueeze(0))


def initial_memories(warm):
    return {**memories(warm), "jku_trained_slots": TrainableJKU(*warm)}


def train_epoch(memory, keys, values, epoch):
    for k, v in zip(keys.split(BATCH_SIZE), values.split(BATCH_SIZE), strict=True):
        if isinstance(memory, TrainableJKU):
            memory.train_batch(k, v)
        elif isinstance(memory, DynamicMemory):
            memory.bank.online_update(torch.cat((k, v), 1))
        elif isinstance(memory, GassMemory):
            if epoch == 1:
                memory.bank.online_update(k, v)
            else:
                memory.bank.refine_window(k, v)
        else:
            write_pairs(memory, k, v)
    if isinstance(memory, DynamicMemory):
        memory.bank.adapt_structure(torch.cat((keys, values), 1), epoch=epoch)
    elif isinstance(memory, GassMemory):
        memory.bank.adapt_structure(keys, values, epoch=epoch)


@torch.no_grad()
def probe(memory, cues, beta):
    with read_at(memory, beta) as reader:
        return reader.read(cues)


def saved_completion(saved, base, epochs, preview_path=None):
    keys, values, cues = saved
    if len(keys) != SLOTS:
        raise ValueError(f"Expected {SLOTS} prepared patterns for the equal-capacity comparison.")
    truth = torch.arange(SLOTS)
    result = {}
    examples = {}
    for name, initial in base.items():
        memory = copy.deepcopy(initial)
        history = []
        for epoch in range(1, epochs + 1):
            train_epoch(memory, keys, values, epoch)
            row = {"epoch": epoch}
            for beta in PROBE_BETAS:
                outputs = probe(memory, cues, beta)
                hits, mse, _ = score(outputs, values, truth)
                row[f"beta{beta:g}"] = {"correct": int(hits.sum()), "bottom_mse": mse}
                if preview_path is not None and epoch == epochs and beta == 80.:
                    examples[name] = outputs
            if isinstance(memory, (GassMemory, DynamicMemory)):
                row["active_slots"] = memory.bank.active_count
            history.append(row)
        result[name] = history
    if preview_path is not None:
        labels = {"jku": "JKU FIFO", "jku_trained_slots": "JKU trained", "dynamic": "Dynamic",
                  "gass": "GASS", "nearest": "Nearest", "no_write": "No write"}
        save_examples(preview_path, cues, values, examples, method_labels=labels)
    return result


def paired_trial(base, test, eligible, seed, epochs):
    keys, values, cue_sets, order, swapped = episode_inputs(test, eligible, seed)
    candidates = values[:SLOTS]
    result = {}
    for name, initial in base.items():
        a, b = copy.deepcopy(initial), copy.deepcopy(initial)
        conditions = {}
        for epoch in range(1, epochs + 1):
            train_epoch(a, keys[:SLOTS], candidates, epoch)
            train_epoch(b, keys[:SLOTS], candidates[swapped], epoch)
            if epoch == 1 and epochs > 1:
                for beta in PROBE_BETAS:
                    qa, qb = probe(a, cue_sets["top"], beta), probe(b, cue_sets["top"], beta)
                    conditions[f"epoch1_beta{beta:g}_top_0"] = swap_score(qa, qb, candidates, order, swapped)
        previous = 0
        for delay in DELAYS:
            span = slice(SLOTS + previous, SLOTS + delay)
            write_pairs(a, keys[span], values[span])
            write_pairs(b, keys[span], values[span])
            previous = delay
            for beta in PROBE_BETAS:
                for label, cues in cue_sets.items():
                    qa, qb = probe(a, cues, beta), probe(b, cues, beta)
                    condition = f"epoch{epochs}_beta{beta:g}_{label}_{delay}"
                    conditions[condition] = swap_score(qa, qb, candidates, order, swapped)
        result[name] = conditions
    return {"seed": seed, "systems": result}


def run_trials(base, test, eligible, seeds, epochs, trial_dir):
    trials = []
    for seed in seeds:
        trial = paired_trial(base, test, eligible, seed, epochs)
        if trial_dir is not None:
            path = trial_dir / f"seed{seed}.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(trial, allow_nan=False), encoding="utf-8")
            temporary.replace(path)
        trials.append(trial)
        if len(trials) % 5 == 0:
            print(f"Completed episode {seed}", flush=True)
    return trials


def run_chunk(args):
    dataset, seeds, epochs, trial_dir = args
    torch.set_num_threads(1)
    _, warm, test, eligible, _ = load_data(dataset)
    return run_trials(initial_memories(warm), test, eligible, seeds, epochs, trial_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/experiment9_simpsons/simpsons64.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/experiment9_recall")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--trial-dir", type=Path, help="Optionally save each completed episode as it finishes.")
    args = parser.parse_args()
    if min(args.epochs, args.episodes, args.workers) < 1:
        parser.error("Choose positive epochs, episodes and workers.")
    torch.set_num_threads(1)
    saved, warm, test, eligible, meta = load_data(args.dataset)
    base = initial_memories(warm)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    natural = saved_completion(saved, base, args.epochs, args.output_dir / f"completions_epochs{args.epochs}_beta80.png")
    print("Saved-frame identification at beta 80:", {name: rows[-1]["beta80"]["correct"]
                                                     for name, rows in natural.items()}, flush=True)
    seeds = list(range(FIRST_EPISODE, FIRST_EPISODE + args.episodes))
    workers = min(args.workers, len(seeds))
    if args.trial_dir is not None:
        args.trial_dir.mkdir(parents=True, exist_ok=True)
    if workers == 1:
        trials = run_trials(base, test, eligible, seeds, args.epochs, args.trial_dir)
    else:
        chunks = [(args.dataset, seeds[i::workers], args.epochs, args.trial_dir) for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            trials = sorted((t for chunk in pool.map(run_chunk, chunks) for t in chunk), key=lambda t: t["seed"])
    digest = hashlib.sha256()
    with args.dataset.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    meta["sha256"] = digest.hexdigest()
    upstream = distribution("hopfield-layers")
    source = json.loads(upstream.read_text("direct_url.json") or "{}")
    report = {"data": meta, "slots": SLOTS, "epochs": args.epochs, "pairs_per_epoch": SLOTS,
              "batch_size": BATCH_SIZE, "training_beta_read": BETA, "probe_betas": PROBE_BETAS,
              "jku_slot_optimizer": "Adam", "jku_slot_learning_rate": LEARNING_RATE,
              "delays": DELAYS, "warmup_seed": WARM_SEED, "episodes": len(trials),
              "torch": str(torch.__version__), "hopfield_layers": upstream.version,
              "upstream_commit": source.get("vcs_info", {}).get("commit_id"),
              "natural": natural, "summary": summarize(trials), "trials": trials}
    path = args.output_dir / f"recall_epochs{args.epochs}.json"
    path.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(trials)} paired episodes to {path}", flush=True)


if __name__ == "__main__":
    main()
