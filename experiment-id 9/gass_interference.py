"""Identify which GASS read components carry the loss of old associations after new writes."""
import argparse
import copy
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from recall import FIRST_EPISODE, HERE, ROOT, SLOTS, GassMemory, episode_inputs, load_data, read_at, score
from train_recall import train_epoch


FIELDS = ("keys", "weights", "values")
BETAS = (20, 80)


def choices():
    for count in range(len(FIELDS) + 1):
        yield from itertools.combinations(FIELDS, count)


def read_metrics(memory, cues, candidates, truth, beta):
    with read_at(memory, beta) as reader:
        output = reader.read(cues)
        bank = reader.bank
        active = bank.mask
        logits = bank._read_logits(cues, bank.keys[active], bank.weights[active])
        votes = logits.argmax(1).bincount()
    hits, mse, _ = score(output, candidates, truth)
    return hits, mse, int(votes.max()), len(votes.nonzero())


def branch(initial, k, v, truth):
    memory = copy.deepcopy(initial)
    cues, candidates = k[:SLOTS], v[:SLOTS]
    for epoch in range(1, 21):
        train_epoch(memory, cues, candidates[truth], epoch)
    old = copy.deepcopy(memory)
    base = {beta: read_metrics(old, cues, candidates, truth, beta)[0] for beta in BETAS}
    new_mse = [0., 0.]
    for key, value in zip(k[SLOTS:], v[SLOTS:], strict=True):
        before = memory.read(key[None])[0]
        memory.write(key, value)
        after = memory.read(key[None])[0]
        new_mse[0] += (before - value).square().mean().item()
        new_mse[1] += (after - value).square().mean().item()
    if not torch.equal(old.bank.mask, memory.bank.mask):
        raise ValueError("Combining fields requires matching active slots.")
    result = {}
    hybrid = copy.deepcopy(memory)
    for restored in choices():
        for field in FIELDS:
            source = old if field in restored else memory
            getattr(hybrid.bank, field).copy_(getattr(source.bank, field))
        condition = "+".join(restored) or "none"
        result[condition] = {}
        for beta in BETAS:
            hits, mse, max_votes, used = read_metrics(hybrid, cues, candidates, truth, beta)
            if restored == FIELDS and not torch.equal(base[beta], hits):
                raise AssertionError("Restoring every read component must recover the original hits.")
            result[condition][str(beta)] = dict(correct=int(hits.sum()), mse=mse,
                                                 kept_correct=int((hits & base[beta]).sum()),
                                                 most_selected_slot_votes=max_votes, selected_slots=used)
    return dict(restored=result, slots=memory.bank.active_count,
                new_mse_before=new_mse[0] / (len(k) - SLOTS), new_mse_after=new_mse[1] / (len(k) - SLOTS))


def run_chunk(args):
    dataset, seeds = args
    torch.set_num_threads(1)
    _, warm, test, eligible, _ = load_data(dataset)
    initial = GassMemory(*warm)
    rows = []
    for seed in seeds:
        k, v, _, order, swapped = episode_inputs(test, eligible, seed)
        rows.append(dict(seed=seed, branches=[branch(initial, k, v, truth) for truth in (order, swapped)]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/experiment9_simpsons/simpsons64.npz")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/experiment9_recall/gass_interference.json")
    args = parser.parse_args()
    reference = json.loads((HERE / "results/recall_epochs20.json").read_text(encoding="utf-8"))
    if args.workers < 1 or not 1 <= args.episodes <= len(reference["trials"]):
        parser.error("Choose positive workers and an episode count within the archived run.")
    seeds = list(range(FIRST_EPISODE, FIRST_EPISODE + args.episodes))
    workers = min(args.workers, len(seeds))
    chunks = [(args.dataset, seeds[i::workers]) for i in range(workers)]
    if workers == 1:
        trials = run_chunk(chunks[0])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            trials = sorted((trial for group in pool.map(run_chunk, chunks) for trial in group),
                            key=lambda trial: trial["seed"])
    archived = {trial["seed"]: trial["systems"]["gass"] for trial in reference["trials"]}
    for trial in trials:
        for beta in BETAS:
            for delay, restored in [(0, "+".join(FIELDS)), (32, "none")]:
                observed = [b["restored"][restored][str(beta)] for b in trial["branches"]]
                expected = archived[trial["seed"]][f"epoch20_beta{beta}_top_{delay}"]
                if (sum(b["correct"] for b in observed) != expected["correct"] or
                        abs(sum(b["mse"] for b in observed) / 2 - expected["bottom_mse"]) > 1e-10):
                    raise AssertionError(f"Replay diverged from archived scores for seed {trial['seed']}.")
    report = dict(epochs=20, new_writes=32, slots_limit=SLOTS, probe_betas=BETAS, trials=trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified and saved {len(trials)} paired trials to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
