"""Experiment 8: per-symbol memory lookups on the JKU latch sequence task."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from importlib.metadata import distribution
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[1:1] = [str(ROOT / "src"), str(ROOT / "experiment-id 5")]
from gass import GASSBank, GASSConfig
from hflayers import HopfieldLayer
from hflayers.auxiliary.data import LatchSequenceSet

from hopfieldpc import GlobalDynamicConfig, GlobalDynamicHopfieldBank

LENGTH, ALPHABET = 32, 20
BATCH_SIZE, WINDOW = 32, 1024
SYSTEMS = ("jku", "dynamic", "gass", "direct")


def sequences(count, seed):
    # The upstream generator resets the global RNG. Isolate it from model initialization.
    with torch.random.fork_rng(devices=[]):
        dataset = LatchSequenceSet(count, num_instances=LENGTH, num_characters=ALPHABET, seed=seed)
        batch = dataset[:]
    return batch["data"], batch["target"]


def notebook_split():
    x, y = sequences(4096, seed=43)
    held = torch.cat((torch.arange(512), torch.arange(3584, 4096)))
    return (x[512:3584], y[512:3584]), (x[held], y[held])


def training_reference(sequences, seed):
    tokens = sequences.flatten(0, 1)
    token_ids = tokens.argmax(-1)
    vocabulary = token_ids.unique()
    rng = torch.Generator().manual_seed(seed)
    reference = tokens[torch.randperm(len(tokens), generator=rng)[:WINDOW]]
    # Trade a duplicate for a training exemplar of any rare symbol the window missed.
    for missing in vocabulary[~torch.isin(vocabulary, reference.argmax(-1))]:
        ids = reference.argmax(-1)
        replace_at = (ids == ids.bincount().argmax()).nonzero()[0, 0]
        reference[replace_at] = tokens[token_ids == missing][0]
    return reference, len(vocabulary)


def build_lookup(system, slots, reference, seed):
    if system == "direct":
        return nn.Identity()
    if system == "jku":
        return HopfieldLayer(input_size=ALPHABET, quantity=slots)
    if system in ("jku_frozen", "plain_matrix"):
        initial = HopfieldLayer(input_size=ALPHABET, quantity=slots).requires_grad_(False)
        if system == "jku_frozen":
            return initial
        matrix = nn.Linear(ALPHABET, ALPHABET, bias=False)
        with torch.no_grad():
            table = initial(torch.eye(ALPHABET).unsqueeze(0)).squeeze(0)
            matrix.weight.copy_(table.T)
        return matrix
    if system == "dynamic":
        cfg = GlobalDynamicConfig.auto(dim=ALPHABET, initial_memories=slots,
                                       min_active_memories=2, max_memories=slots)
        bank = GlobalDynamicHopfieldBank(cfg)
        bank.initialize_from_embeddings(reference, seed=seed)
    elif system == "gass":
        cfg = GASSConfig(read_score="cosine", write_score="cosine", retrieval_loss="squared",
                         window_size=len(reference))
        bank = GASSBank(ALPHABET, slots, 2, slots, cfg)
        if not bank.initialize_from_embeddings(reference, seed=seed):
            raise ValueError("The training reference must include every symbol to seed the GASS lookup.")
    else:
        raise ValueError(f"Unknown system {system!r}")
    return bank


def read_symbols(lookup, batch):
    tokens = batch.flatten(0, 1)
    if isinstance(lookup, GlobalDynamicHopfieldBank):
        retrieved, _ = lookup.retrieve(tokens)
        return retrieved.reshape_as(batch)
    if isinstance(lookup, GASSBank):
        return lookup.read(tokens).reshape_as(batch)
    return lookup(batch)


def predict(lookup, head, batch):
    return head(read_symbols(lookup, batch).flatten(1)).squeeze(1)


@torch.no_grad()
def evaluate(lookup, head, data):
    lookup.eval()
    head.eval()
    x, y = data
    logits = torch.cat([predict(lookup, head, batch) for batch in x.split(BATCH_SIZE)])
    if not logits.isfinite().all():
        raise FloatingPointError("Nonfinite latch prediction.")
    correct = int(((logits > 0) == y.bool()).sum())
    return {"count": len(y), "correct": correct, "accuracy": correct / len(y),
            "bce": F.binary_cross_entropy_with_logits(logits, y).item()}


def fit(system, train, validation, *, reference, slots, seed, epochs, observe=None):
    x, y = train
    torch.manual_seed(seed)
    lookup = build_lookup(system, slots, reference, seed)
    # Use exactly the same initial classifier weights for all four arms.
    torch.manual_seed(seed)
    head = nn.Linear(LENGTH * ALPHABET, 1)
    parameters = [p for p in (*lookup.parameters(), *head.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=0.001)
    is_bank = isinstance(lookup, (GASSBank, GlobalDynamicHopfieldBank))
    active = slots if is_bank or isinstance(lookup, HopfieldLayer) else 0
    result = {"trainable_parameters": sum(p.numel() for p in parameters),
              "initial_slots": active, "history": []}
    if is_bank:
        result["bank_config"] = asdict(lookup.cfg)
    if observe is not None:
        observe("initial", lookup, head)
    order = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        lookup.train()
        head.train()
        for ids in torch.randperm(len(y), generator=order).split(BATCH_SIZE):
            batch = x[ids]
            optimizer.zero_grad()
            logits = predict(lookup, head, batch)
            F.binary_cross_entropy_with_logits(logits, y[ids]).backward()
            nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            if is_bank:
                tokens = batch.flatten(0, 1)
                if isinstance(lookup, GASSBank) and epoch > 1:
                    lookup.refine_window(tokens)
                else:
                    lookup.online_update(tokens)
            if observe is not None:
                observe("batch", lookup, head)
        row = {"epoch": epoch}
        if is_bank:
            edits = lookup.adapt_structure(reference, epoch=epoch)
            row["edits"] = {key: edits[key] for key in ("pruned", "coalesced", "spawned")}
            active = lookup.active_count
        row.update(active_slots=active, validation=evaluate(lookup, head, validation))
        result["history"].append(row)
        if observe is not None:
            observe("epoch", lookup, head)
    return lookup, head, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiment8_latch")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose positive epochs and distinct training seeds.")

    torch.set_num_threads(1)
    train, validation = notebook_split()
    test = sequences(4096, seed=44)
    upstream = distribution("hopfield-layers")
    source = json.loads(upstream.read_text("direct_url.json") or "{}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        reference, slots = training_reference(train[0], seed)
        report = {"seed": seed, "epochs": args.epochs, "batch_size": BATCH_SIZE,
                  "reference_tokens": len(reference), "train_count": len(train[1]),
                  "sequence_length": LENGTH, "alphabet": ALPHABET,
                  "dataset_seed": 43, "test_seed": 44, "device": "cpu", "threads": 1,
                  "torch": str(torch.__version__), "hopfield_layers": upstream.version,
                  "upstream_commit": source.get("vcs_info", {}).get("commit_id"), "systems": {}}
        for system in SYSTEMS:
            lookup, head, result = fit(system, train, validation, reference=reference,
                                       slots=slots, seed=seed, epochs=args.epochs)
            result["test"] = evaluate(lookup, head, test)
            report["systems"][system] = result
            print(f"Seed {seed}, {system}: {result['test']['correct']}/{len(test[1])} correct", flush=True)
        path = args.output_dir / f"seed_{seed}.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
