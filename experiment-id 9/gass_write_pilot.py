"""Compare post-training GASS writes on the old and newly arriving associations."""
import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from recall import HERE, ROOT, SLOTS, ExternalMemory, GassMemory, cosine, episode_inputs, load_data, read_at, score
from train_recall import probe, train_epoch


ARMS = ("ordinary", "slow_routing", "reference_marc", "routing_veto", "fixed_native", "fixed_rls",
        "frozen", "reserve_fifo", "fifo24")
BETAS = (20, 80)
SLOW_FACTOR = 0.1
TV_BUDGET = 0.10
RIDGE = 1.0
RESERVE_COSINE = 0.97


class ReserveMemory(GassMemory):
    """Store stream exemplars in the unused GASS rows and leave the practiced prototypes fixed."""

    def __init__(self, trained):
        self.bank = copy.deepcopy(trained.bank)
        self.free = (~self.bank.mask).nonzero().flatten()
        self.count = self.next_slot = 0

    def write(self, key, value):
        if len(self.free):
            slot = self.free[self.next_slot]
            self.bank.keys[slot].copy_(key)
            self.bank.values[slot].copy_(value)
            self.count = min(self.count + 1, len(self.free))
            self.next_slot = (self.next_slot + 1) % len(self.free)

    def read(self, cues, visible=None):
        output = super().read(cues)
        if self.count:
            slots = self.free[:self.count]
            keys = self.bank.keys[slots]
            if visible is not None:
                cues, keys = cues[:, visible], keys[:, visible]
            similarity, nearest = cosine(cues, keys).max(1)
            use = similarity >= RESERVE_COSINE
            output[use] = self.bank.values[slots[nearest[use]]]
        return output


def routing(bank, cues):
    active = bank.mask
    return bank._read_logits(cues, bank.keys[active], bank.weights[active]).softmax(1)


def rls_write(bank, cue, target, inverse):
    # Fixed addresses make the read linear in the active values.
    active = bank.mask
    address = routing(bank, cue).flatten().double()
    old_values = bank.values[active].double()
    weighted = inverse @ address
    gain = weighted / (1 + address @ weighted)
    error = target.flatten().double() - address @ old_values
    proposed = old_values + torch.outer(gain, error)
    bound = bank.cfg.logit_bound
    bank.values[active] = proposed.clamp(-bound, bound).to(bank.values)
    inverse.sub_(torch.outer(gain, weighted))
    return int((proposed.abs() > bound).any())


def evaluate_arm(trained, mode, k, v, truth, anchors, known_mask):
    if mode == "reserve_fifo":
        memory = ReserveMemory(trained)
    elif mode == "fifo24":
        memory = ExternalMemory("nearest", k[:SLOTS], v[truth])
    else:
        memory = copy.deepcopy(trained)
    eligible = torch.ones(SLOTS, dtype=torch.bool)
    eligible[anchors] = False
    if mode == "slow_routing":
        memory.bank.geometry.initial_key_step *= SLOW_FACTOR
        memory.bank.cfg = replace(memory.bank.cfg, mixture_rate=memory.bank.cfg.mixture_rate * SLOW_FACTOR)
    elif mode == "reference_marc":
        reference = (k[anchors], v[truth[anchors]])
        memory.bank.cfg = replace(memory.bank.cfg, retrieval_margin=0.)
    elif mode == "routing_veto":
        reference_cues = k[anchors]
        old_routes = routing(memory.bank, reference_cues)
    elif mode == "fixed_rls":
        addresses = routing(memory.bank, k[:SLOTS]).double()
        gram = addresses.T @ addresses
        inverse = torch.linalg.inv(RIDGE * torch.eye(len(gram), dtype=gram.dtype) + gram)
    online = {b: {"before": 0, "after": 0} for b in BETAS}
    vetoes = clipped_writes = 0
    for i in range(SLOTS, len(k)):
        cue, target = k[i:i+1], v[i:i+1]
        answer = torch.tensor([i])
        for beta in BETAS:
            hit, _, _ = score(probe(memory, cue, beta), v, answer)
            online[beta]["before"] += int(hit.sum())
        if mode == "reference_marc":
            memory.bank.online_update(cue, target, retrieval_reference=reference)
        elif mode == "routing_veto":
            candidate = copy.deepcopy(memory)
            candidate.bank.online_update(cue, target)
            distance = (routing(candidate.bank, reference_cues) - old_routes).abs().sum(1).mean() / 2
            if float(distance) <= TV_BUDGET:
                memory = candidate
            else:
                vetoes += 1
        elif mode == "fixed_native":
            # The native sweep computes its value proposal before updating keys and priors.
            memory.bank.online_update(cue, target)
            memory.bank.keys.copy_(trained.bank.keys)
            memory.bank.weights.copy_(trained.bank.weights)
        elif mode == "fixed_rls":
            clipped_writes += rls_write(memory.bank, cue, target, inverse)
        elif mode in ("reserve_fifo", "fifo24"):
            memory.write(cue[0], target[0])
        elif mode != "frozen":
            memory.bank.online_update(cue, target)
        for beta in BETAS:
            hit, _, _ = score(probe(memory, cue, beta), v, answer)
            online[beta]["after"] += int(hit.sum())
    results = {}
    answers = torch.cat((truth, torch.arange(SLOTS, len(k))))
    masked = k.clone().reshape(-1, 32, 64)
    masked[:, 8:24, 16:48] = 0
    visible = torch.ones((32, 64), dtype=torch.bool)
    visible[8:24, 16:48] = False
    visible = visible.flatten()
    for beta in BETAS:
        out = probe(memory, k, beta)
        hits, _, _ = score(out, v, answers)
        masked_hits, _, _ = score(probe(memory, masked.flatten(1), beta), v, answers)
        old_hits, mse, _ = score(out[:SLOTS], v[:SLOTS], truth)
        results[str(beta)] = dict(old24_correct=int(old_hits.sum()), old24_mse=mse,
                                  swapped_hits=old_hits[-2:].tolist(),
                                  old_other_56=int(hits[:SLOTS][eligible].sum()),
                                  old_anchor_56=int(hits[anchors].sum()),
                                  masked_old_other_56=int(masked_hits[:SLOTS][eligible].sum()),
                                  masked_new_final_56=int(masked_hits[SLOTS:].sum()),
                                  new_final_56=int(hits[SLOTS:].sum()), new_online_56=online[beta])
        if known_mask and mode in ("reserve_fifo", "fifo24"):
            if mode == "reserve_fifo":
                with read_at(memory, beta) as reader:
                    visible_out = reader.read(masked.flatten(1), visible)
            else:
                index = cosine(masked.flatten(1)[:, visible], memory.keys[:, visible]).argmax(1)
                visible_out = memory.values[index]
            visible_hits, _, _ = score(visible_out, v, answers)
            results[str(beta)].update(visible_old_other_56=int(visible_hits[:SLOTS][eligible].sum()),
                                      visible_new_final_56=int(visible_hits[SLOTS:].sum()))
    return dict(vetoes=vetoes, clipped_writes=clipped_writes,
                trained_gass_slots=trained.bank.active_count, scores=results)


def run_seeds(job):
    dataset, seeds, arms, known_mask = job
    torch.set_num_threads(1)
    _, warm, test, pool, _ = load_data(dataset)
    initial = GassMemory(*warm)
    trials = []
    for seed in seeds:
        k, v, _, order, swapped = episode_inputs(test, pool, seed)
        anchors = torch.from_numpy(np.random.default_rng(seed + 40000).choice(SLOTS - 2, 4, replace=False))
        rows = []
        for truth in (order, swapped):
            trained = copy.deepcopy(initial)
            for epoch in range(1, 21):
                train_epoch(trained, k[:SLOTS], v[truth], epoch)
            rows.append({arm: evaluate_arm(trained, arm, k, v, truth, anchors, known_mask) for arm in arms})
        trials.append(dict(seed=seed, anchor_indices=anchors.tolist(), branches=rows))
        print(f"Finished seed {seed}", flush=True)
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/experiment9_simpsons/simpsons64.npz")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--confirmation", action="store_true", help="Check the reserve and mask handling on later seeds.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose positive workers.")
    seeds = list(range(9024, 9036) if args.confirmation else range(9012, 9024))
    arms = ("ordinary", "frozen", "reserve_fifo", "fifo24") if args.confirmation else ARMS
    if args.output is None:
        name = "gass_reserve_confirmation" if args.confirmation else "gass_write_pilot"
        args.output = ROOT / f"reports/experiment9_recall/{name}.json"
    workers = min(args.workers, len(seeds))
    jobs = [(args.dataset, seeds[i::workers], arms, args.confirmation) for i in range(workers)]
    if workers == 1:
        trials = run_seeds(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            trials = sorted((row for group in pool.map(run_seeds, jobs) for row in group), key=lambda r: r["seed"])
    archive = json.loads((HERE / "results/recall_epochs20.json").read_text(encoding="utf-8"))
    recorded = {row["seed"]: row["systems"]["gass"] for row in archive["trials"]}
    for trial in trials:
        for beta in BETAS:
            for arm, delay in (("ordinary", 32), ("frozen", 0)):
                rows = [b[arm]["scores"][str(beta)] for b in trial["branches"]]
                expected = recorded[trial["seed"]][f"epoch20_beta{beta}_top_{delay}"]
                if (sum(r["old24_correct"] for r in rows) != expected["correct"] or
                        abs(sum(r["old24_mse"] for r in rows)/2 - expected["bottom_mse"]) > 1e-9):
                    raise AssertionError(f"Archived GASS score mismatch for {trial['seed']}.")
    report = dict(epochs=20, old=24, new=32, slow_factor=SLOW_FACTOR, routing_tv_budget=TV_BUDGET, ridge=RIDGE,
                  reserve_cosine=RESERVE_COSINE,
                  anchor_count=4, betas=BETAS, trials=trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified archived controls and wrote {args.output}.", flush=True)


if __name__ == "__main__":
    main()
