"""Aggregate paired adaptive-drift archives and render the recorded trajectories."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drift_study import BASE
from hopfield_writes import DRIFT_ARMS


NAMES = dict(
    hard="Hard",
    soft="Global soft",
    gated="Gated",
    uncertain="Uncertainty gate",
    innovation="Innovation Q",
    combined="Both",
    bounded="Both + Q cap",
    cutoff="Cutoff",
)
SEEDS = (42, 43, 44)


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        w.writeheader()
        w.writerows(rows)


def summarize(raw, case, key, a, file):
    layout, arm = key.split("/")
    last = a["trace"][-1]
    lin = a["lineage"].get("occlusion", a["lineage"].get("noisy"))
    e = a["replacements"]
    row = dict(
        protocol=raw["protocol"],
        case=case,
        seed=raw["seed"],
        capacity=raw["capacity"],
        layout=layout,
        arm=arm,
        archive=file,
        survivors=len(a["survivors"]),
        swaps=len(e),
        swaps_per_write=len(e) / a["steps"],
        write_seconds=a["write_seconds"],
        scoring_seconds=a["scoring_seconds"],
        bytes=a["tensor_bytes"],
        effective_mass_per_row=a["effective_per_row"],
        pair_mean_rms=last["pair_mean_rms"],
        pair_min_rms=last["pair_min_rms"],
        mean_q=mean(last["Q"]),
        mean_gain=mean(last["gain"]),
        mean_innovation_rms=mean(last["innovation_rms"]),
        mean_mass=mean(last["mass"]),
        mean_compatibility=mean(last["compatibility_mean"])
        if last["compatibility_mean"]
        else None,
        objective_before=mean(v["before"] for v in e) if e else None,
        objective_after=mean(v["after"] for v in e) if e else None,
        objective_improvement=mean(v["before"] - v["after"] for v in e) if e else None,
        pre_eviction_rms=mean(v["displacement_from_birth_rms"] for v in e)
        if e
        else None,
        initial_id=lin["initial"]["all"],
        birth_id=lin["birth_addresses_and_values"]["all"],
        values_id=lin["birth_addresses_final_values"]["all"],
        actual_id=lin["actual"]["all"],
        survivor_id=lin["actual"]["surviving"],
        evicted_id=lin["actual"]["evicted"],
        own_slot_wins=lin["own_slot_wins_surviving"],
    )
    if "target" in last:
        row.update(
            {
                k: last[k]
                for k in (
                    "slot_tracking_mse",
                    "target_read_mse",
                    "source_slot_displacement",
                    "rare_anchor_read_mse",
                )
            }
        )
        row["mean_tracking_mse"] = mean(t["slot_tracking_mse"] for t in a["trace"][5:])
        row["peak_source_displacement"] = max(
            t["source_slot_displacement"] for t in a["trace"][5:]
        )
    if a.get("enrolled"):
        for condition, scores in a["enrolled"].items():
            row["enrolled_" + condition + "_id"] = scores["enrolled_accuracy"]
            row["enrolled_" + condition + "_mse"] = scores["mse"]
            if a.get("pre_distractors"):
                row["before_" + condition + "_id"] = a["pre_distractors"][condition][
                    "enrolled_accuracy"
                ]
                row["before_" + condition + "_mse"] = a["pre_distractors"][condition][
                    "mse"
                ]
    if a.get("unseen"):
        row.update(clean_image_mse=a["unseen"]["clean"]["mse"])
        row.update(
            {
                "unseen_" + k: v
                for k, v in a["unseen"]["occlusion"].items()
                if v is not None
            }
        )
    if raw["protocol"] == "neural":
        for k in (
            "clean_hidden_mse",
            "damaged_hidden_mse",
            "current_anchor_id",
            "current_anchor_mse",
            "clean_task",
            "damaged_task",
        ):
            row[k] = a[k]
        vals = raw["tasks"][case]
        row.update(
            bypass_clean=vals["bypass_clean"],
            bypass_damaged=vals["bypass_damaged"],
            bypass_damaged_hidden_mse=vals["bypass_damaged_hidden_mse"],
        )
    return row


def formatted(val):
    return "—" if val is None else f"{val:.4g}"


def table(lines, rows, fields, group="arm"):
    lines += [
        "",
        "| "
        + ("Write arm" if group == "arm" else group)
        + " | "
        + " | ".join(fields)
        + " |",
        "|---|" + "---:|" * len(fields),
    ]
    for val in DRIFT_ARMS if group == "arm" else sorted({r[group] for r in rows}):
        selected = [r for r in rows if r[group] == val]
        if {r["seed"] for r in selected} != set(SEEDS):
            raise ValueError(f"Incomplete seeds for {val}")
        cols = []
        for f in fields.values():
            vals = [r[f] for r in selected if r[f] is not None]
            cols.append(formatted(mean(vals)) if vals else "—")
        lines.append("| " + str(NAMES.get(val, val)) + " | " + " | ".join(cols) + " |")


def figures(base, batches):
    raw = read(base / "synthetic_seed42.json.gz")["scenarios"]["abrupt"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    palette = {
        "hard": "#454a53",
        "gated": "#007f70",
        "uncertain": "#6661a7",
        "combined": "#cf5532",
        "bounded": "#286db0",
    }
    for arm, color in palette.items():
        tr = raw["frozen/" + arm]["trace"]
        x = [r["step"] for r in tr]
        axs[0, 0].plot(
            [r["centers"][0][0] for r in tr],
            [r["centers"][0][1] for r in tr],
            ".-",
            color=color,
            label=NAMES[arm],
            ms=3,
        )
        if arm != "hard":
            axs[0, 1].plot(
                x[1:], [r["compatibility_mean"][0] for r in tr[1:]], color=color
            )
        axs[1, 0].plot(x, [r["Q"][0] for r in tr], color=color)
        axs[1, 1].plot(x[1:], [r["gain"][0] for r in tr[1:]], color=color)
    tr = raw["frozen/hard"]["trace"]
    for i, mark in ((0, "o"), (-1, "X")):
        px, py = tr[i]["target"]
        axs[0, 0].scatter(
            px, py, s=65, marker=mark, facecolors="none", edgecolors="black"
        )
    axs[0, 0].set(
        title="Source-slot trajectory", xlabel="Coordinate 1", ylabel="Coordinate 2"
    )
    axs[0, 1].set(
        title="Mean absolute compatibility at source slot", ylabel="Compatibility"
    )
    axs[1, 0].set(title="Source-slot process variance", ylabel="Q")
    axs[1, 0].set_yscale("symlog", linthresh=0.001)
    axs[1, 1].set(title="Source-slot Kalman gain", ylabel="Gain")
    for ax in (axs[0, 1], axs[1, 0], axs[1, 1]):
        ax.axvline(4.5, color="0.65", ls=":", lw=1)
        ax.set_xlabel("Write step")
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        fontsize=8,
    )
    fig.suptitle(
        "Seed 42, fixed slots · same observations for an abrupt shift and persistent distractors"
    )
    fig.savefig(base / "drift_trajectories.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
    for ax, how in zip(axes, ("together", "individual")):
        for arm, color in palette.items():
            ys = [
                mean(
                    r["strongest_displacement"]
                    for r in batches
                    if r["size"] == n
                    and r["layout"] == "frozen"
                    and r["arm"] == arm
                    and r["schedule"] == how
                )
                for n in (1, 8, 32, 128, 256)
            ]
            ax.plot(range(5), ys, "o-", ms=3, label=NAMES[arm], color=color)
        ax.set(
            title=how.capitalize(),
            xlabel="Repeated observations",
            xticks=range(5),
            xticklabels=["1", "8", "32", "128", "256"],
        )
    axes[0].set_ylabel("Largest slot displacement (RMS)")
    axes[1].legend(fontsize=7)
    fig.suptitle("One batch versus successive writes · three-seed means, fixed slots")
    fig.savefig(base / "batch_sensitivity.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=BASE)
    base = p.parse_args().dir
    rows, batch = [], []
    for path in sorted(base.glob("*.json.gz")):
        raw = read(path)
        if raw["protocol"] == "batch":
            batch.extend(
                dict(
                    seed=raw["seed"],
                    **{k: v for k, v in m.items() if not isinstance(v, list)},
                )
                for m in raw["measurements"]
            )
            continue
        if raw["protocol"] == "synthetic":
            parts = raw["scenarios"]
        elif raw["protocol"] == "neural":
            parts = {k: v["arms"] for k, v in raw["tasks"].items()}
        else:
            parts = {raw["dataset"]: raw["arms"]}
        for case, arms in parts.items():
            for key, a in arms.items():
                rows.append(summarize(raw, case, key, a, path.name))
    if len(rows) != 672 or len(batch) != 480:
        raise ValueError(
            f"Incomplete run: {len(rows)} primary rows and {len(batch)} batch rows"
        )
    write_csv(base / "per_seed.csv", rows)
    write_csv(base / "batch_per_seed.csv", batch)
    lines = [
        "# Adaptive drift measurements",
        "",
        "Arithmetic means over seeds 42, 43 and 44. Each comparison uses the same data order and corruption draws. Conditional rates average seeds with a nonempty subgroup. A dash indicates an empty subgroup. The archives include the exact slot identities, counts, events and per-slot traces. [Per-seed measurements](per_seed.csv) · [Batch measurements](batch_per_seed.csv) · [Study design and interpretation](../../ADAPTIVE_DRIFT.md)",
        "",
        "## Training-only calibration",
        "",
        "| EMA rate | Q floor | Q cap | Validation score ↓ |",
        "|---:|---:|---:|---:|",
    ]
    tune = json.loads((base / "validation.json").read_text())
    for c in tune["candidates"]:
        s = c["settings"]
        lines.append(
            f"| {s['rate']} | {s['lower']} | {s['upper']} | {c['score']:.6f} |"
        )
    for protocol in ("synthetic", "enrolled", "compressed", "neural"):
        lines += [
            "",
            "## "
            + {
                "synthetic": "Synthetic streams",
                "enrolled": "Episodic memory",
                "compressed": "Image compression",
                "neural": "Learning encoders",
            }[protocol],
        ]
        groups = sorted(
            {
                (r["case"], r["capacity"], r["layout"])
                for r in rows
                if r["protocol"] == protocol
            }
        )
        for case, k, layout in groups:
            vals = [
                r
                for r in rows
                if (r["protocol"], r["case"], r["capacity"], r["layout"])
                == (protocol, case, k, layout)
            ]
            lines += ["", f"### {case.capitalize()}, {k} slots, {layout}"]
            if protocol == "synthetic":
                fields = {
                    "Source tracking MSE": "slot_tracking_mse",
                    "Target read MSE": "target_read_mse",
                    "Slot displacement": "source_slot_displacement",
                        "Peak displacement": "peak_source_displacement",
                    "Rare cue MSE": "rare_anchor_read_mse",
                    "Old ID": "actual_id",
                    "Min spacing": "pair_min_rms",
                    "Swaps": "swaps",
                }
            elif protocol == "enrolled":
                fields = {
                    "Pre-exposure ID": "before_occlusion_id",
                    "Survivors": "survivors",
                    "Swaps": "swaps",
                    "Initial ID": "initial_id",
                    "Birth vectors ID": "birth_id",
                    "Final values ID": "values_id",
                    "Actual ID": "actual_id",
                    "Survivor ID": "survivor_id",
                    "Evicted ID": "evicted_id",
                }
            elif protocol == "compressed":
                fields = {
                    "Clean MSE": "clean_image_mse",
                    "Inside occlusion": "unseen_damaged_mse",
                    "Recovered FG": "unseen_missing_foreground_recovery",
                    "False FG": "unseen_false_foreground",
                    "Old ID": "actual_id",
                    "Survivors": "survivors",
                    "Survivor ID": "survivor_id",
                    "Swaps": "swaps",
                }
            else:
                fields = {
                    "Original cue ID": "actual_id",
                    "Current anchor MSE": "current_anchor_mse",
                    "Clean hidden MSE": "clean_hidden_mse",
                    "Damaged hidden MSE": "damaged_hidden_mse",
                    "Clean task": "clean_task",
                    "Damaged task": "damaged_task",
                    "Bypass clean": "bypass_clean",
                    "Bypass damaged": "bypass_damaged",
                }
            table(lines, vals, fields)
    lines += [
        "",
        "## Eviction of enrolled patterns",
        "",
        "Live episodic banks. Swap frequency covers all 69 writes, including the five rehearsal batches. Coverage costs are summed squared distances on each accepted replacement. Displacement is RMS since the evicted pattern entered its slot.",
    ]
    table(
        lines,
        [r for r in rows if r["protocol"] == "enrolled" and r["layout"] == "live"],
        {
            "Swaps per write": "swaps_per_write",
            "Coverage before": "objective_before",
            "Coverage after": "objective_after",
            "Displacement before eviction": "pre_eviction_rms",
            "Original slots left": "survivors",
            "Own slot wins among survivors": "own_slot_wins",
        },
    )
    lines += [
        "",
        "## Repeated distant observations",
        "",
        "Maximum slot displacement in per-coordinate RMS, averaged over seeds. Each schedule starts from a new identical bank.",
    ]
    for layout in ("frozen", "live"):
        for how in ("together", "individual"):
            lines += ["", f"### {layout.capitalize()}, {how}"]
            vals = [r for r in batch if r["layout"] == layout and r["schedule"] == how]
            wide = [
                dict(
                    seed=r["seed"],
                    arm=r["arm"],
                    **{
                        str(n): next(
                            x["strongest_displacement"]
                            for x in vals
                            if x["arm"] == r["arm"]
                            and x["seed"] == r["seed"]
                            and x["size"] == n
                        )
                        for n in (1, 8, 32, 128, 256)
                    },
                )
                for r in vals
                if r["size"] == 1
            ]
            table(lines, wide, {n: n for n in ("1", "8", "32", "128", "256")})
    lines += [
        "",
        "## Runtime and storage",
        "",
        "Full MNIST, 80 live slots. Timings include requested write diagnostics. CPU jobs ran concurrently.",
    ]
    table(
        lines,
        [
            r
            for r in rows
            if (r["protocol"], r["case"], r["capacity"], r["layout"])
            == ("compressed", "mnist", 80, "live")
        ],
        {
            "Write seconds": "write_seconds",
            "Scoring seconds": "scoring_seconds",
            "Tensor bytes": "bytes",
            "Effective mass per row": "effective_mass_per_row",
            "Mean final Q": "mean_q",
            "Mean gain": "mean_gain",
        },
    )
    lines += [
        "",
        "![Synthetic trajectories, compatibility, Q and Kalman gain](drift_trajectories.png)",
        "",
        "![Batch sensitivity of distant writes](batch_sensitivity.png)",
    ]
    (base / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    figures(base, batch)
    print(f"Wrote {len(rows)} primary rows and {len(batch)} batch rows")


if __name__ == "__main__":
    main()
