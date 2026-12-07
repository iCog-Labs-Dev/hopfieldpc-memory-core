"""One-pass grayscale image completion and counterfactual association recall."""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[1:1] = [str(ROOT / "src"), str(ROOT / "experiment-id 5")]
from gass import GASSBank, GASSConfig
from hflayers import Hopfield

from hopfieldpc import GlobalDynamicConfig, GlobalDynamicHopfieldBank

SLOTS, HALF, BETA = 24, 32 * 64, 20.0
WARM_SEED, FIRST_EPISODE = 917, 9000
DELAYS = (0, 8, 32)
METHODS = ("jku", "dynamic", "gass", "nearest", "no_write")


def halves(images):
    pixels = torch.from_numpy(images).float().div_(255).reshape(-1, 2, HALF)
    return pixels[:, 0].contiguous(), pixels[:, 1].contiguous()


def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        train, test = data["train_images"], data["test_images"]
        ids, cues = data["pattern_indices"], data["cues"]
        if train.shape[1:] != (64, 64) or test.shape[1:] != (64, 64):
            raise ValueError("Expected the 64 x 64 grayscale preparation.")
        if np.any(cues[:, 32:]) or not np.array_equal(cues[:, :32], train[ids, :32]):
            raise ValueError("Saved cues must show the selected image's upper half only.")
        saved = (*halves(train[ids]), halves(cues)[0])
        # Exclude exact repeats and all-black halves, so a cue or target can be identified.
        def unique_rows(images, order, used_top, used_bottom, limit=None):
            keep = []
            for i in order:
                top, bottom = images[i, :32], images[i, 32:]
                k, v = top.tobytes(), bottom.tobytes()
                if k in used_top or v in used_bottom or not top.any() or not bottom.any():
                    continue
                used_top.add(k)
                used_bottom.add(v)
                keep.append(int(i))
                if limit is not None and len(keep) == limit:
                    break
            return keep

        seen_top = {img[:32].tobytes() for img in train[ids]}
        seen_bottom = {img[32:].tobytes() for img in train[ids]}
        test_ids = unique_rows(test, range(len(test)), seen_top, seen_bottom)
        order = np.random.default_rng(WARM_SEED).permutation(len(train))
        warm_ids = unique_rows(train, order, seen_top, seen_bottom, 2 * SLOTS)
        if len(test_ids) < 2 * (SLOTS + max(DELAYS)) or len(warm_ids) < 2 * SLOTS:
            raise ValueError("Insufficient distinct frames for the warm-up and held-out streams.")
        meta = {"pattern_indices": ids.tolist(), "pattern_seed": int(data["seed"]),
                "train_count": len(train), "test_count": len(test), "eligible_test_count": len(test_ids),
                "warmup_train_indices": warm_ids}
        return saved, halves(train[warm_ids]), test, test_ids, meta


def cosine(a, b):
    return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T


class ExternalMemory:
    """Bounded raw pair storage for JKU, hard nearest cue, and the no-write control."""

    def __init__(self, mode, keys, values, beta=BETA):
        self.mode, self.next_slot = mode, 0
        self.keys, self.values = keys[-SLOTS:].clone(), values[-SLOTS:].clone()
        self.reader = Hopfield(
            stored_pattern_as_static=True, state_pattern_as_static=True, pattern_projection_as_static=True,
            normalize_stored_pattern=False, normalize_stored_pattern_affine=False,
            normalize_state_pattern=False, normalize_state_pattern_affine=False,
            normalize_pattern_projection=False, normalize_pattern_projection_affine=False,
            disable_out_projection=True, scaling=beta,
        ).eval()

    def write(self, k, v):
        if self.mode != "no_write":
            self.keys[self.next_slot].copy_(k)
            self.values[self.next_slot].copy_(v)
            self.next_slot = (self.next_slot + 1) % len(self.keys)

    def read(self, q):
        if self.mode == "nearest":
            return self.values[cosine(q, self.keys).argmax(1)]
        inputs = (F.normalize(self.keys).unsqueeze(0), F.normalize(q).unsqueeze(0), self.values.unsqueeze(0))
        return self.reader(inputs).squeeze(0)


class DynamicMemory:
    def __init__(self, keys, values):
        cfg = GlobalDynamicConfig.auto(2 * HALF, initial_memories=SLOTS, max_memories=SLOTS, beta_read=BETA)
        self.bank = GlobalDynamicHopfieldBank(cfg)
        self.bank.initialize_from_embeddings(torch.cat((keys, values), 1), seed=WARM_SEED)

    def write(self, k, v):
        self.bank.online_update(torch.cat((k, v)).unsqueeze(0))

    def read(self, q):
        cue = torch.cat((q, torch.zeros_like(q)), 1)
        full, _ = self.bank.retrieve(cue, similarity=lambda a, b: cosine(a[:, :HALF], b[:, :HALF]))
        return full[:, HALF:]


class GassMemory:
    def __init__(self, keys, values):
        cfg = GASSConfig(read_score="cosine", write_score="cosine", retrieval_loss="squared",
                         read_beta=BETA, write_beta=BETA)
        self.bank = GASSBank(HALF, SLOTS, 2, SLOTS, cfg, key_dim=HALF)
        if not self.bank.initialize_from_embeddings(keys, values, seed=WARM_SEED):
            raise ValueError("Could not initialize GASS from the warm-up frames.")

    def write(self, k, v):
        self.bank.online_update(k.unsqueeze(0), v.unsqueeze(0))

    def read(self, q):
        return self.bank.read(q)


def memories(warm):
    return {"jku": ExternalMemory("jku", *warm), "dynamic": DynamicMemory(*warm),
            "gass": GassMemory(*warm), "nearest": ExternalMemory("nearest", *warm),
            "no_write": ExternalMemory("no_write", *warm)}


def write_pairs(memory, keys, values):
    for key, value in zip(keys, values, strict=True):
        memory.write(key, value)


@contextmanager
def read_at(memory, beta):
    """Change only the probe. Restore GASS's original read objective before its next write."""
    if beta == BETA or isinstance(memory, ExternalMemory) and memory.mode == "nearest":
        yield memory
    elif isinstance(memory, ExternalMemory):
        yield ExternalMemory(memory.mode, memory.keys, memory.values, beta)
    else:
        old = memory.bank.cfg
        setting = {"beta_read": beta} if isinstance(memory, DynamicMemory) else {"read_beta": beta}
        memory.bank.cfg = replace(old, **setting)
        try:
            yield memory
        finally:
            memory.bank.cfg = old


def score(output, candidates, truth):
    if not torch.isfinite(output).all():
        raise FloatingPointError("Nonfinite recall output.")
    errors = (output.double()[:, None] - candidates.double()[None, :]).square().mean(-1)
    best = errors.argmin(1)
    return best.eq(truth), errors.gather(1, truth[:, None]).mean().item(), best


def episode_inputs(test, eligible, seed):
    n = SLOTS + max(DELAYS)
    ids = np.random.default_rng(seed).choice(eligible, 2 * n, replace=False)
    k, _ = halves(test[ids[:n]])
    _, v = halves(test[ids[n:]])
    queries = k[:SLOTS]
    masked = queries.clone().reshape(SLOTS, 32, 64)
    masked[:, 8:24, 16:48] = 0
    cue_sets = {"top": queries, "masked_top": masked.flatten(1)}
    order = torch.arange(SLOTS)
    swapped = order.clone()
    swapped[-2:] = order[-2:].flip(0)
    return k, v, cue_sets, order, swapped


def swap_score(out_a, out_b, candidates, order, swapped):
    hit_a, mse_a, _ = score(out_a, candidates, order)
    hit_b, mse_b, _ = score(out_b, candidates, swapped)
    both = hit_a[-2:] & hit_b[-2:]
    return {"both_cues_follow_swap": bool(both.all()), "cues_follow_swap": int(both.sum()),
            "correct": int(hit_a.sum() + hit_b.sum()), "bottom_mse": (mse_a + mse_b) / 2}


def episode(base, test, eligible, seed, probe_beta=BETA, preview_dir=None):
    k, v, cue_sets, order, swapped = episode_inputs(test, eligible, seed)
    outcomes = {}
    examples = {}
    for name, initial in base.items():
        a = copy.deepcopy(initial)
        write_pairs(a, k[:SLOTS-2], v[:SLOTS-2])
        b = copy.deepcopy(a)
        write_pairs(a, k[SLOTS-2:SLOTS], v[order[-2:]])
        write_pairs(b, k[SLOTS-2:SLOTS], v[swapped[-2:]])
        previous = 0
        conditions = {}
        for delay in DELAYS:
            new_keys, new_values = k[SLOTS+previous:SLOTS+delay], v[SLOTS+previous:SLOTS+delay]
            write_pairs(a, new_keys, new_values)
            write_pairs(b, new_keys, new_values)
            previous = delay
            with read_at(a, probe_beta) as reader_a, read_at(b, probe_beta) as reader_b:
                for label, cues in cue_sets.items():
                    out_a, out_b = reader_a.read(cues), reader_b.read(cues)
                    if preview_dir is not None and seed == FIRST_EPISODE and delay == 0 and label == "top":
                        examples[name] = torch.stack((out_a[-2], out_b[-2], out_a[-1], out_b[-1]))
                    conditions[f"{label}_{delay}"] = swap_score(out_a, out_b, v[:SLOTS], order, swapped)
        outcomes[name] = conditions
    if examples:
        tops = k[[SLOTS-2, SLOTS-2, SLOTS-1, SLOTS-1]]
        bottoms = v[[SLOTS-2, SLOTS-1, SLOTS-1, SLOTS-2]]
        save_examples(preview_dir / f"swap_beta{probe_beta:g}.png", tops, bottoms, examples,
                      titles=("X · A", "X · B", "Y · A", "Y · B"))
    return {"seed": seed, "systems": outcomes}


def run_chunk(args):
    path, seeds, probe_beta, preview_dir = args
    torch.set_num_threads(1)
    _, warm, test, eligible, _ = load_data(path)
    base = memories(warm)
    return [episode(base, test, eligible, seed, probe_beta, preview_dir) for seed in seeds]


def completion(saved, warm):
    keys, values, cues = saved
    metrics, outputs = {}, {}
    for name, memory in memories(warm).items():
        write_pairs(memory, keys, values)
        outputs[name] = memory.read(cues)
        hits, mse, ranks = score(outputs[name], values, torch.arange(len(keys)))
        metrics[name] = {"correct": int(hits.sum()), "count": len(keys), "bottom_mse": mse,
                         "nearest_bottom_indices": ranks.tolist()}
    return metrics, outputs


def loaded_completion(saved):
    """Read the prepared pairs after native initialization, before any online updates."""
    keys, values, cues = saved
    if len(keys) != SLOTS:
        return None  # The equal-slot diagnostic requires one slot per prepared image.
    # Equal repetition satisfies the Dynamic k-means initializer's N > K contract.
    dynamic = DynamicMemory(keys.repeat(2, 1), values.repeat(2, 1))
    banks = {"dynamic": dynamic, "gass": GassMemory(keys, values),
             "jku": ExternalMemory("jku", keys, values), "nearest": ExternalMemory("nearest", keys, values)}
    result = {}
    for name, bank in banks.items():
        hits, mse, _ = score(bank.read(cues), values, torch.arange(len(keys)))
        result[name] = {"correct": int(hits.sum()), "count": len(keys), "bottom_mse": mse}
    return result


def save_examples(path, keys, values, outputs, titles=(), method_labels=None):
    from matplotlib import pyplot as plt

    count = min(6, len(keys))
    if method_labels is None:
        method_labels = {"jku": "JKU", "dynamic": "Dynamic", "gass": "GASS", "nearest": "Nearest"}
    rows = {"Cue": torch.zeros_like(values), "Target": values}
    rows.update({label: outputs[name] for name, label in method_labels.items()})
    fig, axes = plt.subplots(len(rows), count, figsize=(count * 1.2, len(rows) * 1.2), squeeze=False)
    for row, (label, bottom) in enumerate(rows.items()):
        for col in range(count):
            ax = axes[row, col]
            ax.imshow(torch.cat((keys[col], bottom[col])).reshape(64, 64), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if titles and row == 0:
                ax.set_title(titles[col])
            if col == 0:
                ax.set_ylabel(label)
    fig.tight_layout(pad=.4)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summarize(trials):
    summary = {}
    for name in trials[0]["systems"]:
        summary[name] = {}
        for condition in trials[0]["systems"][name]:
            rows = [t["systems"][name][condition] for t in trials]
            summary[name][condition] = {
                "both_cues_follow_swap": sum(r["both_cues_follow_swap"] for r in rows) / len(rows),
                "cues_follow_swap": sum(r["cues_follow_swap"] for r in rows) / (2 * len(rows)),
                "accuracy": sum(r["correct"] for r in rows) / (2 * SLOTS * len(rows)),
                "bottom_mse": sum(r["bottom_mse"] for r in rows) / len(rows),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/experiment9_simpsons/simpsons64.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/experiment9_recall")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--swap-read-beta", type=float, default=BETA,
                        help="Inverse temperature for held-out probes only. Writes use the primary settings.")
    args = parser.parse_args()
    if min(args.episodes, args.workers) < 1:
        parser.error("Choose a positive number of episodes and workers.")
    if not math.isfinite(args.swap_read_beta) or args.swap_read_beta <= 0:
        parser.error("Choose a finite positive read beta.")
    torch.set_num_threads(1)
    saved, warm, test, eligible, meta = load_data(args.dataset)
    natural, outputs = completion(saved, warm)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.swap_read_beta == BETA:
        save_examples(args.output_dir / "completions.png", saved[2], saved[1], outputs)
    print("Prepared bank (correct):", {m: row["correct"] for m, row in natural.items()}, flush=True)
    seeds = list(range(FIRST_EPISODE, FIRST_EPISODE + args.episodes))
    if args.workers == 1:
        base = memories(warm)
        trials = [episode(base, test, eligible, seed, args.swap_read_beta, args.output_dir) for seed in seeds]
    else:
        workers = min(args.workers, args.episodes)
        chunks = [(args.dataset, seeds[i::workers], args.swap_read_beta, args.output_dir) for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            trials = sorted((t for chunk in pool.map(run_chunk, chunks) for t in chunk), key=lambda t: t["seed"])
    upstream = distribution("hopfield-layers")
    source = json.loads(upstream.read_text("direct_url.json") or "{}")
    report = {"data": meta, "slots": SLOTS, "beta_read": BETA, "delays": DELAYS,
              "episodes": len(trials), "warmup_seed": WARM_SEED, "torch": str(torch.__version__),
              "hopfield_layers": upstream.version, "upstream_commit": source.get("vcs_info", {}).get("commit_id"),
              "natural": natural, "natural_initialized_on_patterns": loaded_completion(saved),
              "summary": summarize(trials), "trials": trials}
    filename = "recall.json"
    if args.swap_read_beta != BETA:
        report["swap_read_beta"] = args.swap_read_beta
        filename = f"recall_beta{args.swap_read_beta:g}.json"
    path = args.output_dir / filename
    path.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(trials)} paired episodes to {path}.", flush=True)


if __name__ == "__main__":
    main()
