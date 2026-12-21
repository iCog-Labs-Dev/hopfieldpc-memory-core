"""Export per-seed drift metrics and plot mean validation accuracy by epoch."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

READS = ("direct", "live", "frozen", "stale_examples", "fresh_examples")


def load_runs(folder: Path) -> dict[Path, dict]:
    """Load complete drift recordings with matching configurations."""
    runs = {
        p.parent: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(folder.glob("seed_*/metrics.json"))
    }
    if not runs:
        raise ValueError("No recorded seeds found.")
    first = next(iter(runs.values()))
    if len({run["seed"] for run in runs.values()}) != len(runs):
        raise ValueError("Duplicate seeds.")
    for run in runs.values():
        if (
            run["config"] != first["config"]
            or run["dataset"] != first["dataset"]
            or len(run["anchor_ids"]) != len(first["anchor_ids"])
        ):
            raise ValueError("Cannot pool different experiments.")
        if [r["epoch"] for r in run["epochs"]] != list(
            range(1, run["config"]["epochs"] + 1)
        ):
            raise ValueError(f"Incomplete run for seed {run['seed']}.")
    return runs


def epoch_rows(folder: Path) -> list[dict]:
    """Collect epoch metrics from complete runs with matching configurations."""
    rows = []
    for run in load_runs(folder).values():
        for r in run["epochs"]:
            rows.append(
                {
                    "seed": run["seed"],
                    "epoch": r["epoch"],
                    **{k: r["accuracy"].get(k) for k in READS},
                    **{"anchor_" + k: v for k, v in r["since_first"].items()},
                    "step_relative_l2": (r["since_previous"] or {}).get("relative_l2"),
                    "active": r["active"],
                    "untouched": r["untouched"],
                    "writes": r["writes"]["ema"],
                    **{
                        key + "_" + event: r.get(key, {}).get(event)
                        for key in ("live_vs_direct", "refresh_vs_stale")
                        for event in ("helped", "harmed")
                    },
                }
            )
    return rows


def plot(rows: list[dict], path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = sorted({r["epoch"] for r in rows})

    def series(key):
        for epoch in epochs:
            vals = [r[key] for r in rows if r["epoch"] == epoch]
            yield float("nan") if None in vals else 100 * mean(vals)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    fig.subplots_adjust(left=0.055, right=0.98, top=0.72, bottom=0.17, wspace=0.26)
    fig.text(
        0.055, 0.89, "Encoder drift and memory retrieval", fontsize=18, weight="bold"
    )
    n = len({r["seed"] for r in rows})
    fig.text(
        0.055,
        0.81,
        f"Fashion-MNIST   /   Mean of {n} seeds   /   Clean validation   /   Fixed warm-up center",
        color="#475569",
    )
    panels = [
        (
            "Anchor displacement",
            "Relative L2 (%)",
            [
                ("anchor_relative_l2", "From epoch 1", "#164e63"),
                ("step_relative_l2", "From previous epoch", "#c55c16"),
            ],
        ),
        (
            "Online memory",
            "Accuracy (%)",
            [
                ("direct", "Direct CNN", "#64748b"),
                ("live", "Live EMA", "#007f78"),
                ("frozen", "Frozen EMA", "#ad4468"),
            ],
        ),
        (
            "Same 80 exemplars",
            "Accuracy (%)",
            [
                ("fresh_examples", "Re-encoded", "#007f78"),
                ("stale_examples", "Original", "#ad4468"),
            ],
        ),
    ]
    for ax, (title, label, lines) in zip(axes, panels):
        for key, name, color in lines:
            ax.plot(
                epochs,
                list(series(key)),
                "o-",
                lw=2,
                markersize=4,
                label=name,
                color=color,
            )
        ax.set_title(title, loc="left", weight="bold", pad=9)
        ax.set_xticks(epochs)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(
            frameon=False,
            fontsize=9,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.23),
            ncol=len(lines),
            columnspacing=1,
            handlelength=1.5,
        )
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = epoch_rows(args.folder)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "epochs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output / "drift.png")


if __name__ == "__main__":
    main()
