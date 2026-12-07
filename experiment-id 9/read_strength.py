"""Measure read sharpness on the prepared bank with the post-write state held fixed."""
import argparse
import json
from pathlib import Path

import torch
from recall import ROOT, load_data, memories, read_at, score, write_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/experiment9_simpsons/simpsons64.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/experiment9_recall")
    args = parser.parse_args()
    torch.set_num_threads(1)
    (keys, values, cues), warm, _, _, _ = load_data(args.dataset)
    truth = torch.arange(len(keys))
    results = {}
    for name, memory in memories(warm).items():
        if name in ("nearest", "no_write"):
            continue
        write_pairs(memory, keys, values)
        results[name] = {}
        for beta in (20., 80., 320.):
            with read_at(memory, beta) as reader:
                correct, mse, _ = score(reader.read(cues), values, truth)
            results[name][int(beta)] = {"correct": int(correct.sum()), "count": len(truth), "bottom_mse": mse}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "read_strength.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                                        encoding="utf-8")


if __name__ == "__main__":
    main()
