"""Summarize the raw paired reports and draw reproducible, standalone figures."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("hard", "legacy_soft", "soft", "gated", "cutoff", "retained", "soft_retained")
HERE = Path(__file__).resolve().parent
LABEL = {
    "hard": "Hard",
    "legacy_soft": "Legacy soft",
    "soft": "Augmented soft",
    "gated": "Gated",
    "cutoff": "Gated + cutoff",
    "retained": "Gated + retention",
    "soft_retained": "Soft + retention",
}
COLORS = dict(
    zip(
        ARMS,
        ["#35495e", "#945921", "#5384b1", "#07866a", "#a24f76", "#643fb2", "#848619"],
    )
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def summarize(raw, filename):
    results = []
    for key, a in raw["arms"].items():
        layout, arm = key.split("/")
        last, first = a["trace"][-1], a["trace"][0]
        incoming = [r["incoming_before"] - r["incoming_after"] for r in a["trace"][1:]]
        row = dict(
            protocol=raw["protocol"],
            dataset=raw.get(
                "dataset", "synthetic" if raw["protocol"] == "synthetic" else "mnist"
            ),
            capacity=first["active"],
            seed=raw["seed"],
            layout=layout,
            arm=arm,
            raw_file=filename,
        )
        row.update(
            clean_anchor_mse=last["anchor_clean_mse"],
            clean_anchor_id=last["anchor_id"],
            fixed_cue_anchor_mse=last["anchor_cue_mse"],
            fixed_cue_anchor_id=last["anchor_cue_id"],
            pair_mean_rms=last["pair_mean_rms"],
            pair_min_rms=last["pair_min_rms"],
            mean_spacing_ratio=last["pair_mean_rms"] / first["pair_mean_rms"],
            min_spacing_ratio=last["pair_min_rms"] / first["pair_min_rms"],
            cumulative_move=last["cumulative_move_rms"],
            net_slot_shift=last["net_slot_shift_rms"],
            incoming_improvement=mean(incoming),
            novelty=a["mean_novelty"],
            effective_per_observation=a["effective_mass"]
            / sum(p["rows"] for p in a["phases"].values()),
            distant_mass_per_observation=a["far_mass"]
            / sum(p["rows"] for p in a["phases"].values()),
            replacements=a["replacements"],
            rejected_updates=a["rejected"],
            write_seconds=a["write_seconds"],
            scoring_seconds=a["scoring_seconds"],
            active=a["active"],
            tensor_bytes=a["tensor_bytes"],
        )
        for group in ("enrolled", "unseen"):
            if not a.get(group):
                continue
            for condition, metrics in a[group].items():
                for name, value in metrics.items():
                    if value is not None:
                        row[f"{group}_{condition}_{name}"] = value
        for name in (
            "clean_mse",
            "corrupted_mse",
            "corrupted_accuracy",
            "rare_final_mse",
            "current_anchor_mse",
            "current_anchor_accuracy",
            "corrupted_task_accuracy",
        ):
            if name in a:
                row[name] = a[name]
        if raw["protocol"] == "neural":
            row["bypass_corrupted_accuracy"] = raw["bypass_corrupted_accuracy"]
            row["mean_encoder_step_drift"] = mean(raw["encoder_drift_by_step"])
        results.append(row)
    return results


def synthetic_plot(base):
    data = read(base / "synthetic_k8_seed42.json")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for col, arm in enumerate(("hard", "soft", "gated")):
        trace = data["arms"]["frozen/" + arm]["trace"]
        coords = np.array([t["centers"] for t in trace])
        for j in range(coords.shape[1]):
            (line,) = axes[0, col].plot(*coords[:, j].T, linewidth=1.1)
            axes[0, col].scatter(
                *coords[0, j], s=24, facecolors="none", edgecolors=line.get_color()
            )
            axes[0, col].scatter(*coords[-1, j], s=15, color=line.get_color())
        axes[0, col].set(
            title=LABEL[arm],
            xlabel="Coordinate 1",
            ylabel="Coordinate 2",
            xlim=(-4.5, 13),
            ylim=(-6, 13),
            aspect="equal",
        )
    sample = next(t for t in data["arms"]["frozen/gated"]["trace"] if t["step"] == 97)
    for i, key in enumerate(("responsibility", "effective")):
        im = axes[1, i].imshow(
            sample[key], vmin=0, vmax=1, aspect="auto", cmap="viridis"
        )
        axes[1, i].set(
            title=("Global responsibility", "Effective responsibility")[i],
            xlabel="Prototype",
            ylabel="Incoming observation",
        )
        fig.colorbar(im, ax=axes[1, i], shrink=0.76)
    for arm in ("hard", "soft", "gated", "cutoff", "retained"):
        trace = data["arms"]["frozen/" + arm]["trace"]
        axes[1, 2].plot(
            [t["step"] for t in trace],
            [t["anchor_cue_id"] for t in trace],
            label=LABEL[arm],
            color=COLORS[arm],
            linewidth=1.5,
        )
    axes[1, 2].set(
        title="Historical cue identification",
        ylabel="Fraction correct",
        xlabel="Minibatch",
        ylim=(-0.03, 1.03),
    )
    axes[1, 2].legend(fontsize=7)
    fig.suptitle(
        "Frozen synthetic bank, seed 42 · open circles show enrollment, dots the final state\n"
        "Heatmaps show the same 12 novel observations on the first distant minibatch"
    )
    fig.savefig(base / "prototype_evolution.png", dpi=155)
    plt.close(fig)


def retention_plot(base):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, layout in zip(axes, ("live", "frozen")):
        for arm in ("hard", "soft", "gated", "cutoff", "retained"):
            traces = [
                read(base / f"enrolled_mnist_k80_seed{s}.json")["arms"][
                    layout + "/" + arm
                ]["trace"]
                for s in (42, 43, 44)
            ]
            x = [t["step"] for t in traces[0]]
            y = np.array([[t["anchor_cue_id"] for t in tr] for tr in traces])
            ax.plot(x, y.mean(0), color=COLORS[arm], label=LABEL[arm])
            ax.fill_between(x, y.min(0), y.max(0), color=COLORS[arm], alpha=0.08)
        ax.axvline(5, linestyle=":", color="0.45")
        ax.set(
            title=layout.capitalize() + " layout",
            xlabel="Minibatches after enrollment",
            ylim=(0, 1.04),
        )
    axes[0].set_ylabel("Occluded enrolled digit · identification rate")
    axes[1].legend(fontsize=8)
    fig.suptitle(
        "80 enrolled MNIST patterns · five rehearsal batches, then 4,096 new images\n"
        "Lines are three-seed means. Shading spans the observed seed range"
    )
    fig.savefig(base / "enrolled_retention.png", dpi=155)
    plt.close(fig)


def digit_plot(base, tuning):
    """Replay four arms and verify the full enrolled-set metric before displaying examples."""
    import torch
    from compatibility_study import bank_for, corrupt, image_rows, pixel_data, rng

    torch.set_num_threads(2)
    seed, k = 42, 80
    saved = read(base / "enrolled_mnist_k80_seed42.json")["arms"]
    raw = pixel_data("mnist", True).data
    ids = torch.randperm(len(raw), generator=rng(seed))
    initial = image_rows(raw[ids[:k]])
    cue, _ = corrupt(initial, "occlusion", 0.4, rng(seed + 101))
    columns = [("Enrolled", initial), ("Occluded cue", cue)]
    for layout in ("live", "frozen"):
        for arm in ("hard", "gated"):
            bank = bank_for(arm, k, tuning["beta"], tuning["initial_scale"])
            bank.write(initial)
            for e in range(5):
                bank.write(
                    initial[torch.randperm(k, generator=rng(seed + e + 1))],
                    freeze_layout=layout == "frozen",
                )
            for block in ids[k : k + 4096].split(64):
                bank.write(image_rows(raw[block]), freeze_layout=layout == "frozen")
            pred = bank.read(cue)
            mse = (pred - initial).square().mean(dtype=torch.float64).item()
            if (
                abs(mse - saved[layout + "/" + arm]["enrolled"]["occlusion"]["mse"])
                > 1e-10
            ):
                raise ValueError("Visual replay disagrees with the per-seed benchmark")
            columns.append((f"{LABEL[arm]}\n{layout}", pred))
    fig, axes = plt.subplots(4, len(columns), figsize=(9, 6), layout="constrained")
    for j, (label, images) in enumerate(columns):
        for i in range(4):
            axes[i, j].imshow(images[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_axis_off()
        axes[0, j].set_title(label, fontsize=10)
    fig.suptitle(
        "MNIST · first four enrolled patterns, seed 42\nAfter five rehearsals and 4,096 new images"
    )
    fig.savefig(base / "enrolled_digits.png", dpi=160)
    plt.close(fig)


def table(lines, rows, fields):
    lines.extend(
        [
            "",
            "| Write arm | " + " | ".join(title for _, title in fields) + " |",
            "|---|" + "---:|" * len(fields),
        ]
    )
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        if len(arm_rows) != 3:
            raise ValueError(f"Expected three seeds for {arm}")
        values = [mean(r[key] for r in arm_rows) for key, _ in fields]
        lines.append(
            "| " + LABEL[arm] + " | " + " | ".join(f"{v:.4g}" for v in values) + " |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE / "results" / "compatibility")
    base = parser.parse_args().dir
    tune = read(base / "validation.json")
    protocols = ["probe_k2", "synthetic_k8", "neural_mnist_k80", "enrolled_mnist_k80"]
    protocols += [
        f"compressed_{name}_k{k}" for name in ("mnist", "fashion") for k in (32, 80)
    ]
    missing = [
        f"{case}_seed{s}.json"
        for case in protocols
        for s in (42, 43, 44)
        if not (base / f"{case}_seed{s}.json").is_file()
    ]
    if missing:
        raise SystemExit("Missing paired results: " + ", ".join(missing))
    rows = []
    for file in sorted(base.glob("*_seed*.json")):
        if not file.name.startswith("probe_"):
            rows.extend(summarize(read(file), file.name))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (base / "per_seed.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Compatibility study measurements",
        "",
        "Tables show arithmetic means over training seeds 42, 43 and 44. Error and movement are smaller-is-better. Identification and recovery rates are fractions. Each CSV row identifies its source JSON, which includes per-slot measurements, trajectories, distributions and condition-specific denominators. [Per-seed CSV](per_seed.csv)",
        "",
        "## Training-only selection",
        "",
        "| Address beta | Unrestricted score | Gated, scale 0.25 | Gated, scale 1 | Gated, scale 4 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for beta in (2, 8, 32):
        scores = [
            next(
                t["score"]
                for t in tune["trials"]
                if t["arm"] == arm and t["beta"] == beta and t["scale"] == s
            )
            for arm, s in (("soft", 1), ("gated", 0.25), ("gated", 1), ("gated", 4))
        ]
        lines.append(
            "| " + str(beta) + " | " + " | ".join(f"{v:.4f}" for v in scores) + " |"
        )
    lines.extend(
        [
            "",
            f"Selected beta {tune['beta']:g} on unrestricted soft writes, then initial dispersion multiplier {tune['initial_scale']:g} on gated writes at that beta. [Validation components by seed](validation.json)",
        ]
    )
    for protocol in ("synthetic", "enrolled", "compressed", "neural"):
        lines.extend(
            [
                "",
                "## "
                + dict(
                    synthetic="Synthetic stability",
                    enrolled="Enrolled-pattern retention",
                    compressed="Compressed image memory",
                    neural="Learning encoder",
                )[protocol],
            ]
        )
        groups = sorted(
            {
                (r["dataset"], r["capacity"], r["layout"])
                for r in rows
                if r["protocol"] == protocol
            }
        )
        for dataset, k, layout in groups:
            selected = [
                r
                for r in rows
                if (r["protocol"], r["dataset"], r["capacity"], r["layout"])
                == (protocol, dataset, k, layout)
            ]
            lines.extend(
                [
                    "",
                    f"### {dataset.upper() if dataset == 'mnist' else dataset.capitalize()} · {k} slots · {layout}",
                ]
            )
            common = [
                ("mean_spacing_ratio", "Mean spacing / initial"),
                ("incoming_improvement", "Incoming MSE reduction"),
                ("replacements", "Swaps"),
            ]
            if protocol == "compressed":
                fs = [
                    ("unseen_clean_mse", "Clean MSE"),
                    ("unseen_occlusion_mse", "Occluded MSE"),
                    ("unseen_occlusion_damaged_mse", "Inside occlusion"),
                    (
                        "unseen_occlusion_missing_foreground_recovery",
                        "Missing FG recovered",
                    ),
                    ("unseen_occlusion_false_foreground", "False FG"),
                    ("enrolled_occlusion_enrolled_accuracy", "Old ID"),
                ] + common
            elif protocol == "enrolled":
                fs = [
                    ("enrolled_clean_enrolled_accuracy", "Clean ID"),
                    ("enrolled_occlusion_enrolled_accuracy", "Occluded ID"),
                    ("enrolled_erasure_enrolled_accuracy", "Erasure ID"),
                    ("enrolled_gaussian_enrolled_accuracy", "Gaussian ID"),
                    ("enrolled_salt_pepper_enrolled_accuracy", "Impulse ID"),
                    ("enrolled_occlusion_damaged_mse", "Inside occlusion"),
                ] + common
            elif protocol == "synthetic":
                fs = [
                    ("corrupted_accuracy", "Old cue ID"),
                    ("clean_mse", "Old clean MSE"),
                    ("rare_final_mse", "Rare old MSE"),
                    ("min_spacing_ratio", "Min spacing / initial"),
                    ("distant_mass_per_observation", "Distant mass / row"),
                ] + common
            else:
                fs = [
                    ("clean_mse", "Clean hidden MSE"),
                    ("corrupted_mse", "Damaged hidden MSE"),
                    ("fixed_cue_anchor_id", "Original cue ID"),
                    ("current_anchor_accuracy", "Current anchor ID"),
                    ("corrupted_task_accuracy", "Damaged classifier accuracy"),
                    ("bypass_corrupted_accuracy", "Bypass accuracy"),
                ] + common
            table(lines, selected, fs)
    lines.extend(
        [
            "",
            "## Isolated weak-evidence probe",
            "",
            "Two fixed slots with identical starting states within each seed. The distant cue gives the closer slot compatibility 0.001. Each column starts from fresh enrollment. Movement is maximum slot displacement in per-coordinate RMS.",
            "",
            "| Write arm | One distant cue, mass at strongest slot | One distant cue, movement | 128 copies, mass at strongest slot | 128 copies, movement |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    probes = [
        read(base / f"probe_k2_seed{s}.json")["measurements"] for s in (42, 43, 44)
    ]
    for arm in ARMS:
        vals = [
            mean(p[arm][stage][field] for p in probes)
            for stage in ("distant_one", "distant_128")
            for field in ("max_slot_mass", "max_move_rms")
        ]
        lines.append(
            "| " + LABEL[arm] + " | " + " | ".join(f"{v:.5g}" for v in vals) + " |"
        )
    lines.extend(
        [
            "",
            "## Runtime and state",
            "",
            "Seconds per full MNIST run with capacity 80 and live replacement. Write timing includes creation of requested audit tensors. Scoring covers both enrolled and official test cues. Jobs ran concurrently on CPU, so times are descriptive.",
        ]
    )
    table(
        lines,
        [
            r
            for r in rows
            if (r["protocol"], r["dataset"], r["capacity"], r["layout"])
            == ("compressed", "mnist", 80, "live")
        ],
        [
            ("write_seconds", "Write seconds"),
            ("scoring_seconds", "Scoring seconds"),
            ("tensor_bytes", "Persistent tensor bytes"),
            ("cumulative_move", "Mean cumulative slot RMS movement"),
            ("novelty", "Mean unassigned mass"),
            ("rejected_updates", "Rejected proposals"),
        ],
    )
    lines.extend(
        [
            "",
            "![Synthetic prototype trajectories, write responsibilities and historical recall](prototype_evolution.png)",
            "",
            "![Enrolled MNIST retention trajectory](enrolled_retention.png)",
            "",
            "![First four enrolled MNIST digits and their retrieved patterns](enrolled_digits.png)",
            "",
        ]
    )
    synthetic_plot(base)
    retention_plot(base)
    digit_plot(base, tune)
    (base / "REPORT.md").write_text("\n".join(lines), encoding="utf8")
    print(f"Wrote {len(rows)} per-seed arm/layout measurements and three figures.")


if __name__ == "__main__":
    main()
