"""Plot epoch-level tracking and retention diagnostics from a three-arm MNIST report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf8"))
    styles = {"fixed": ("Fixed Q", "#475569", "-"), "global": ("Global Q", "#007b76", "--"),
              "local": ("Per-prototype Q", "#ae4b1e", "-.")}
    tasks = list(report["tasks"])
    figure, axes = plt.subplots(len(tasks), 3, figsize=(12, 3.35 * len(tasks)),
                                layout="constrained", squeeze=False)
    for row, task in enumerate(tasks):
        arms = report["tasks"][task]["arms"]
        for mode, (label, color, style) in styles.items():
            history = arms[mode]["history"]
            epochs = [h["epoch"] for h in history]
            series = ([h["mean_Q_used"] for h in history],
                      [h["write_displacement_mse"] for h in history],
                      [h["epoch1_probe"]["corrupted_mse"] for h in history])
            for ax, values in zip(axes[row], series):
                ax.plot(epochs, values, label=label, color=color, linestyle=style, linewidth=1.9)
        history = arms["global"]["history"]
        axes[row, 0].plot([h["epoch"] for h in history], [h["encoder_drift_mse"] for h in history],
                          label="Measured encoder drift", color="#75539e", linestyle=":", linewidth=2)
        for ax, title in zip(axes[row], ("Process variance used", "Accepted write displacement¹",
                                         "Recall of epoch-1 corrupted cues")):
            ax.set_title(f"{task.capitalize()} · {title}", fontsize=10)
            ax.set_xlabel("Training epoch")
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["right", "top"]].set_visible(False)
        axes[row, 0].set_ylabel("Squared hidden-coordinate units")
        axes[row, 1].set_ylabel("Mean squared displacement")
        axes[row, 2].set_ylabel("Hidden-state MSE")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    figure.supxlabel("¹ Rejected writes contribute zero. Structural edits are counted separately.", fontsize=9)
    figure.savefig(args.report.with_suffix(".png"), dpi=160, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
