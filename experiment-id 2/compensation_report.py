"""Summarize paired validation accuracy and online memory writes across seeds."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def epoch_rows(folder: Path) -> list[dict]:
    """Collect per-epoch metrics, with corruption AUCs only at the final epoch."""
    runs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(folder.glob("seed_*/metrics.json"))
    ]
    if not runs or len({r["seed"] for r in runs}) != len(runs):
        raise ValueError("Expected one run per seed.")
    rows = []
    for run in runs:
        keys = ("dataset", "config", "variants", "bank_settings", "read_only")
        if any(run.get(k) != runs[0].get(k) for k in keys) or len(
            run["anchor_ids"]
        ) != len(runs[0]["anchor_ids"]):
            raise ValueError("Cannot pool different experiment configurations.")
        settings = run.get("bank_settings", {})
        compare_betas = any(v["beta"] is not None for v in settings.values())
        end = run["config"]["epochs"]
        if "robustness" not in run or [e["epoch"] for e in run["epochs"]] != list(
            range(1, end + 1)
        ):
            raise ValueError(f"Incomplete results for seed {run['seed']}.")
        for epoch in run["epochs"]:
            for name, accuracy in epoch["accuracy"].items():
                correction = epoch.get("corrections", {}).get(name, {})
                paired = epoch["paired"].get(name, {})
                slots = epoch["slots"].get(name)
                extra = {}
                if compare_betas:
                    source = run["read_only"].get(name, name)
                    variant = settings.get(source, {})
                    extra = {
                        "beta": variant.get("beta"),
                        "center": "read_only"
                        if source != name
                        else variant.get("center"),
                        "mean_top_weight": epoch["mean_top_weight"].get(name),
                    }
                rows.append(
                    {
                        "seed": run["seed"],
                        "epoch": epoch["epoch"],
                        "method": name,
                        **extra,
                        "before": epoch["before"].get(name),
                        "accuracy": accuracy,
                        "helped": paired.get("helped"),
                        "harmed": paired.get("harmed"),
                        "writes": epoch["writes"].get(name),
                        "active": len(slots) if slots else None,
                        "mean_age_epochs": mean(s[0] for s in slots) if slots else None,
                        "idle_slots": sum(s[1] > 0 for s in slots) if slots else None,
                        "value_shift": correction.get("mean_displacement"),
                        "center_shift": correction.get("center_shift"),
                        **{
                            kind + "_auc": results.get(name, {}).get("auc")
                            if epoch["epoch"] == end
                            else None
                            for kind, results in run["robustness"].items()
                        },
                    }
                )
    return rows


def _plot_series(axes, data, epochs, n_seeds, label, color):
    """Draw paired means only where all seeds have a measurement."""
    read_only = all(row["writes"] is None for row in data)
    for ax, key, factor in zip(axes, ("accuracy", "writes"), (100, 1)):
        if read_only and key == "writes":
            continue
        values = []
        for epoch in epochs:
            samples = [row[key] for row in data if row["epoch"] == epoch]
            values.append(
                factor * mean(samples) if len(samples) == n_seeds else float("nan")
            )
        ax.plot(
            epochs,
            values,
            "--" if read_only else "o-",
            lw=2,
            ms=4,
            label=label,
            color=color,
        )


def plot_centering(rows: list[dict], path: Path) -> None:
    """Compare reads and writes at each beta with common axes across columns."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    betas = sorted({r["beta"] for r in rows if r["beta"] is not None})
    seeds = {r["seed"] for r in rows}
    epochs = sorted({r["epoch"] for r in rows if r["beta"] is not None})
    fig, axes = plt.subplots(
        2, len(betas), figsize=(10, 6.4), sharex=True, sharey="row", squeeze=False
    )
    fig.subplots_adjust(top=0.80, bottom=0.17, wspace=0.10, hspace=0.15)
    fig.text(
        0.12,
        0.93,
        "Online cosine retrieval on Fashion-MNIST",
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.12,
        0.88,
        f"Mean over {len(seeds)} seeds  /  Shared encoder  /  Independent EMA banks",
        color="#425a70",
    )
    for col, beta in enumerate(betas):
        axes[0, col].set_title(f"β = {beta:g}", loc="left", weight="bold")
        axes[1, col].set_xlabel("Epoch")
        for center, label, color in [
            ("fixed", "Fixed", "#344960"),
            ("uncentered", "Uncentered", "#bf5330"),
            ("adaptive", "Adaptive", "#007565"),
            ("read_only", "Read-only center", "#7757b1"),
            (None, "Direct CNN", "#767676"),
        ]:
            data = [
                r for r in rows if r["center"] == center and r["beta"] in (beta, None)
            ]
            _plot_series(axes[:, col], data, epochs, len(seeds), label, color)
    axes[0, 0].set_ylabel("Validation accuracy (%)")
    axes[1, 0].set_ylabel("Accepted writes")
    for ax in axes.flat:
        ax.set_xticks(epochs)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = sorted({r["epoch"] for r in rows if r["method"] == "ema"})
    seeds = {r["seed"] for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True)
    fig.subplots_adjust(top=0.76, bottom=0.29, wspace=0.24)
    fig.text(
        0.12, 0.92, "Online EMA memory on Fashion-MNIST", weight="bold", fontsize=16
    )
    fig.text(
        0.12,
        0.85,
        f"Clean validation  /  Mean over {len(seeds)} seeds  /  Shared encoder",
        color="#425a70",
    )
    for method, label, color in [
        ("ema", "EMA", "#344960"),
        ("adaptive_center", "Adaptive center", "#007565"),
        ("global", "Global", "#bf5330"),
        ("update_aware", "Update-aware", "#7757b1"),
        ("combined", "Combined", "#ac3771"),
        ("direct", "Direct CNN", "#767676"),
        ("read_only_center", "Read-only center", "#1474b0"),
    ]:
        data = [row for row in rows if row["method"] == method]
        _plot_series(axes, data, epochs, len(seeds), label, color)
    for ax, title in zip(
        axes, ("Accuracy after correction (%)", "Accepted writes during training")
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = epoch_rows(args.folder)
    args.output.mkdir(exist_ok=True, parents=True)
    centering = "beta" in rows[0]
    stem = "online_centering" if centering else "online"
    with (args.output / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    render = plot_centering if centering else plot
    render(rows, args.output / f"{stem}.png")


if __name__ == "__main__":
    main()
