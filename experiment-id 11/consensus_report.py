"""Validate the paired studies, export per-seed results and plot the consensus evidence."""

import json
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from consensus_study import BASE, SEEDS, NEW, load, ambiguity_checks, promotion
from consensus_streams import CASES
from drift_report import summarize, write_csv
from hopfield_writes import CONSENSUS_ARMS


ORDER = (*CONSENSUS_ARMS, "uncertain", "consensus_both")
LABEL = dict(
    hard="Hard",
    soft="Global soft",
    gated="Original gate",
    combined="Local innovation",
    bounded="Bounded local",
    consensus_q="Consensus Q",
    consensus_predict="Consensus prediction",
    uncertain="Uncertainty gate only",
    consensus_both="Prediction + Q",
)


def synthetic_rows():
    rows = []
    for seed in SEEDS:
        for stage in (
            "frozen",
            "live",
            "interaction",
            "control_frozen",
            "control_live",
        ):
            path = BASE / (
                f"synthetic_{stage}_{seed}.json.gz"
                if not stage.startswith("control")
                else f"{stage}_{seed}.json.gz"
            )
            raw = load(path)
            ambiguity_checks(raw["cases"])
            for case, arms in raw["cases"].items():
                for arm, a in arms.items():
                    tr = a["trace"]
                    last = tr[-1]
                    votes = [v["consensus"] for v in tr if v["consensus"] is not None]
                    available = [v for v in votes if v["rho"] is not None]
                    rows.append(
                        dict(
                            seed=seed,
                            layout=raw["layout"],
                            arm=arm,
                            case=case,
                            archive=path.name,
                            steps=len(tr),
                            tracking=a["mean_tracking"],
                            disturbance=a["mean_disturbance"],
                            source_final=last["source_error"],
                            old_id=last["old_id"],
                            old_mse=last["old_mse"],
                            current_read_mse=last["current_read_mse"],
                            geometry_error=last["geometry_error"],
                            mean_spacing=last["separation_mean"],
                            min_spacing=last["separation_min"],
                            peak_overshoot=a["max_plateau_overshoot"],
                            peak_after_jump=max(
                                [
                                    0.0,
                                    *[
                                        t["projected_error"]
                                        for t in tr[5:]
                                        if t["projected_error"] is not None
                                    ],
                                ]
                            )
                            if case == "abrupt"
                            else None,
                            bytes=a["persistent_bytes"],
                            write_seconds=a["write_seconds"],
                            swaps=sum(t["replaced"] is not None for t in tr),
                            accepted=sum(v["reason"] == "accepted" for v in votes)
                            if votes
                            else None,
                            support_fraction=mean(v["fraction"] for v in votes)
                            if votes
                            else None,
                            rho=mean(v["rho"] for v in available)
                            if available
                            else None,
                            effective_mass=mean(v["effective_per_row"] for v in tr),
                            mean_gain=mean(mean(v["gain"]) for v in tr),
                            mean_base_q=mean(mean(v["Q_base"]) for v in tr),
                            mean_used_q=mean(mean(v["q_used"]) for v in votes)
                            if votes
                            else None,
                        )
                    )
    return rows


def real_rows():
    rows = []
    for seed in SEEDS:
        tags = [
            "enrolled_mnist_k80",
            "neural",
            *[f"compressed_{d}_k{k}" for d in ("mnist", "fashion") for k in (32, 80)],
        ]
        for tag in tags:
            newfile = f"{tag}_{seed}.json.gz"
            oldfile = f"{tag}_seed{seed}.json.gz"
            new = load(BASE / newfile)
            old = load(BASE.parent / "adaptive_drift" / oldfile)
            for case in new.get("tasks", {new.get("dataset"): None}):
                newer = new["tasks"][case] if tag == "neural" else new
                older = old["tasks"][case] if tag == "neural" else old
                for layout in ("live", "frozen"):
                    fresh = newer["arms"][layout + "/hard"]
                    prior = older["arms"][layout + "/hard"]
                    # Time-independent hard outcomes validate the archived baseline pairing.
                    for k in (
                        "lineage",
                        "survivors",
                        "replacements",
                        "enrolled",
                        "unseen",
                        "current_anchor_mse",
                        "clean_task",
                        "damaged_task",
                    ):
                        if fresh.get(k) != prior.get(k):
                            raise ValueError(
                                f"Hard reference mismatch: {tag}/{seed}/{case}/{layout}/{k}"
                            )
                    if tag == "neural" and any(
                        newer[k] != older[k]
                        for k in ("bypass_clean", "bypass_damaged", "encoder_drift")
                    ):
                        raise ValueError("Encoder trajectories differ")
                    for arm in (*CONSENSUS_ARMS, "uncertain"):
                        rerun = arm in ("hard", *NEW)
                        file = newfile if rerun else "../adaptive_drift/" + oldfile
                        key = layout + "/" + arm
                        a = (newer if rerun else older)["arms"][key]
                        if arm in NEW and not a["vote_reasons"].get("accepted", 0):
                            control = older["arms"][layout + "/uncertain"]
                            for metric in (
                                "lineage",
                                "replacements",
                                "enrolled",
                                "unseen",
                                "clean_task",
                                "damaged_task",
                                "current_anchor_mse",
                            ):
                                if a.get(metric) != control.get(metric):
                                    raise ValueError(
                                        f"Abstaining bank differs from the uncertainty-only control: {key}/{metric}"
                                    )
                        row = summarize(new if rerun else old, case, key, a, file)
                        row.update(
                            steps=a["steps"],
                            accepted=a.get("vote_reasons", {}).get("accepted", 0)
                            if arm in NEW
                            else None,
                            support_fraction=a.get("mean_supported_fraction"),
                            votes=a.get("vote_reasons"),
                        )
                        rows.append(row)
    return rows


def fmt(v):
    return "—" if v is None else f"{v:.5g}"


def avg(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return mean(vals) if vals else None


def table(lines, header, rows):
    lines += [
        "",
        "| " + " | ".join(header) + " |",
        "|---|" + "---:|" * (len(header) - 1),
    ]
    lines.extend("| " + " | ".join(str(x) for x in r) + " |" for r in rows)


def arm_table(lines, rows, fields):
    data = []
    for arm in ORDER:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        if len(sub) != 3 or {r["seed"] for r in sub} != set(SEEDS):
            raise ValueError("Incomplete paired runs")
        data.append([LABEL[arm], *[fmt(avg(sub, k)) for k in fields.values()]])
    table(lines, ["Writer", *fields], data)


def figures():
    raw = load(BASE / "synthetic_frozen_42.json.gz")["cases"]
    tr = raw["translation"]["consensus_predict"]["trace"]
    target = np.asarray([t["target"] for t in tr])
    direction = (target[-1] - target[0]).mean(axis=0)
    direction /= np.linalg.norm(direction)
    time = np.arange(1, len(tr) + 1)
    fig, ax = plt.subplots(3, 2, figsize=(11, 9), layout="constrained", sharex=True)
    for j in range(8):
        observations = []
        for t in tr:
            c = t["consensus"]
            observations.append(
                np.dot(c["innovations"][c["slots"].index(j)], direction)
                if j in c["slots"]
                else np.nan
            )
        ax[0, 0].plot(time, observations, alpha=0.65, lw=1)
    ax[0, 0].plot(
        time,
        [np.dot(t["consensus"]["forecast"], direction) for t in tr],
        "k--",
        label="Accepted shared forecast",
    )
    ax[0, 0].set(
        ylabel="Displacement along translation",
        title="Independent innovations, one line per slot",
    )
    ax[0, 0].legend(fontsize=8)
    for arm, color in (
        ("hard", "#565963"),
        ("gated", "#8567a2"),
        ("combined", "#d47735"),
        ("consensus_q", "#176d89"),
        ("consensus_predict", "#148264"),
    ):
        ts = raw["translation"][arm]["trace"]
        center = np.asarray([t["centers"][0] for t in ts])
        ax[0, 1].plot(
            time, (center - target[0, 0]) @ direction, label=LABEL[arm], c=color
        )
        ax[1, 1].plot(time, [max(t["tracking"], 1e-8) for t in ts], color=color)
    ax[0, 1].plot(time, (target[:, 0] - target[0, 0]) @ direction, "k:", label="Target")
    ax[0, 1].set(title="Prototype 0 trajectory", ylabel="Position along translation")
    ax[0, 1].legend(fontsize=7, ncol=2)
    ax[1, 1].set(
        title="Population tracking error", yscale="log", ylabel="Per-coordinate MSE"
    )
    for case, color in (
        ("translation", "#148264"),
        ("far", "#a25239"),
        ("opposing", "#6761ac"),
    ):
        ts = raw[case]["consensus_predict"]["trace"]
        v = [t["consensus"] for t in ts]
        ax[1, 0].plot(time, [t["fraction"] for t in v], label=case, c=color)
        ax[2, 0].plot(
            time,
            [max(t["rho"], 1e-6) if t["rho"] is not None else np.nan for t in v],
            c=color,
        )
        ax[2, 1].scatter(
            [i for i, t in zip(time, v) if t["reason"] == "accepted"],
            [case] * sum(t["reason"] == "accepted" for t in v),
            c=color,
            s=16,
        )
    cfg = json.loads((BASE / "validation.json").read_text())["selected"]
    ax[1, 0].axhline(cfg["min_fraction"], ls=":", c="black")
    ax[1, 0].set(
        title="Independent support",
        ylabel="Fraction of eight slots",
        ylim=(-0.04, 1.06),
    )
    ax[1, 0].legend(fontsize=8)
    ax[2, 0].set(
        title="Disagreement when quorum is available",
        ylabel="Normalized disagreement",
        yscale="log",
    )
    ax[2, 0].axhline(cfg["max_rho"], ls=":", c="black")
    ax[2, 1].set(title="Accepted forecasts", yticks=["translation", "far", "opposing"])
    for a in ax[-1]:
        a.set_xlabel("Online write")
    fig.suptitle("Cross-prototype consensus · frozen bank, seed 42")
    fig.savefig(BASE / "consensus_trajectory.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for case, color in (
        ("translation", "#118068"),
        ("far", "#be643f"),
        ("opposing", "#6b60a6"),
    ):
        ts = raw[case]["consensus_q"]["trace"]
        v = [t["consensus"] for t in ts]
        ax[0, 0].plot(time, [mean(t["Q_base"]) for t in ts], ls=":", c=color)
        ax[0, 0].plot(time, [mean(t["q_used"]) for t in v], label=case, c=color)
        ax[0, 1].plot(time, [mean(t["gain"]) for t in ts], c=color)
        ax[0, 2].plot(time, [t["effective_per_row"] for t in ts], c=color)
        ax[1, 0].plot(time, [t["separation_min"] for t in ts], c=color)
        ax[1, 1].plot(time, [t["old_id"] for t in ts], c=color)
        h = np.asarray([t["compatibility_hist"] for t in ts]).sum(0)
        ax[1, 2].plot(range(len(h)), h / h.sum(), "o-", c=color)
    for a, title in zip(
        ax.flat,
        (
            "Mean Q (used solid, base dotted)",
            "Mean Kalman gain",
            "Effective mass per observation",
            "Minimum pairwise separation",
            "Historical cue identification",
            "Pair compatibility distribution",
        ),
    ):
        a.set_title(title, fontsize=10)
    ax[0, 0].legend(fontsize=8)
    for a in ax.flat[:-1]:
        a.set_xlabel("Online write")
    ax[1, 2].set(
        xlabel="Compatibility bin upper edge",
        ylabel="Fraction of pairs",
        xticks=range(7),
        xticklabels=["1e-6", ".001", ".01", ".1", ".5", ".9", "1"],
    )
    fig.suptitle("Consensus process uncertainty · frozen bank, seed 42")
    fig.savefig(BASE / "consensus_diagnostics.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True, layout="constrained")
    for ax, layout in zip(axes, ("frozen", "live")):
        for arm, color in (
            ("hard", "#565963"),
            ("soft", "#6761ac"),
            ("combined", "#d47735"),
            ("consensus_predict", "#148264"),
        ):
            series = []
            for seed in SEEDS:
                path = (
                    BASE / f"enrolled_mnist_k80_{seed}.json.gz"
                    if arm in ("hard", "consensus_predict")
                    else BASE.parent
                    / "adaptive_drift"
                    / f"enrolled_mnist_k80_seed{seed}.json.gz"
                )
                tr = load(path)["arms"][layout + "/" + arm]["trace"]
                series.append([v["old_cue_id"] for v in tr])
            x = [v["step"] for v in tr]
            y = np.asarray(series)
            ax.plot(x, y.mean(0), label=LABEL[arm], color=color)
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.09)
        ax.axvline(5, ls=":", c="0.5")
        ax.set(
            title=layout.capitalize() + " slots",
            xlabel="Minibatches after enrollment",
            ylim=(0, 1.03),
        )
    axes[0].set_ylabel("Occluded original-pattern identification")
    axes[1].legend(fontsize=8)
    fig.suptitle(
        "80 enrolled digits · five rehearsal batches followed by 4,096 distractors"
    )
    fig.savefig(BASE / "episodic_retention.png", dpi=150)
    plt.close(fig)


def main():
    syn = synthetic_rows()
    real = real_rows()
    write_csv(BASE / "synthetic_per_seed.csv", syn)
    write_csv(
        BASE / "real_per_seed.csv",
        [{k: v for k, v in r.items() if k != "votes"} for r in real],
    )
    tuning = json.loads((BASE / "validation.json").read_text())
    decision = promotion(BASE)
    assert decision == json.loads((BASE / "decision.json").read_text())
    lines = [
        "# Cross-prototype consensus measurements",
        "",
        "Tables are means of seeds 42, 43 and 44. Error is smaller-is-better. ID and recovered foreground are fractions. Each row in the CSV points to its underlying archive. [Synthetic per-seed data](synthetic_per_seed.csv) · [Real per-seed data](real_per_seed.csv) · [Design and interpretation](../../CONSENSUS.md)",
        "",
        "## Frozen synthetic qualification",
    ]
    table(
        lines,
        [
            "Writer",
            "Seed",
            "Translation error reduction",
            "Extra near disturbance / spacing²",
            "Extra far disturbance / spacing²",
            "Passed",
        ],
        [
            [
                LABEL[a],
                s["seed"],
                fmt(s["tracking_improvement"]),
                fmt(s["extra_disturbance"]["near"]),
                fmt(s["extra_disturbance"]["far"]),
                s["passed"],
            ]
            for a, x in decision.items()
            for s in x["seeds"]
        ],
    )
    for layout in ("frozen", "live"):
        lines += [
            "",
            f"## {layout.capitalize()} synthetic banks",
            "",
            "Post-warm-up mean per-coordinate tracking MSE relative to the stipulated true targets. In stationary-target cases this is disturbance. The secondary interaction was tested after the separate writers.",
        ]
        order = [a for a in ORDER if a != "consensus_both" or layout == "frozen"]
        table(
            lines,
            ["Stream", *[LABEL[a] for a in order]],
            [
                [
                    c,
                    *[
                        fmt(
                            avg(
                                [
                                    r
                                    for r in syn
                                    if (r["case"], r["layout"], r["arm"])
                                    == (c, layout, a)
                                ],
                                "tracking",
                            )
                        )
                        for a in order
                    ],
                ]
                for c in CASES
            ],
        )
    lines += [
        "",
        "## Held target after translation",
        "",
        "Maximum positive signed displacement past the target on the plateau, projected onto the translation direction. The forced-replay control feeds back the last moving-batch forecast at every plateau step.",
    ]
    table(
        lines,
        [
            "Seed",
            "Ordinary prediction",
            "Forced repeated forecast",
            "Soft supported slots on duplicate cue",
            "Distinct supported slots",
            "Naive soft gate accepted",
        ],
        [
            [
                s,
                fmt(max(0.0, *(v["normal_projection"] for v in t["plateau"]))),
                fmt(max(0.0, *(v["replay_projection"] for v in t["plateau"]))),
                t["naive_supported"],
                t["distinct_supported"],
                t["naive_accepted"],
            ]
            for s in SEEDS
            for t in [load(BASE / f"synthetic_frozen_{s}.json.gz")["probes"]]
        ],
    )
    lines += [
        "",
        "For an abrupt shared jump, the following columns use all post-jump steps with fixed slots. Positive overshoot is signed distance beyond the new target along the jump direction.",
    ]
    arm_table(
        lines,
        [r for r in syn if r["case"] == "abrupt" and r["layout"] == "frozen"],
        {
            "Mean tracking MSE": "tracking",
            "Maximum positive overshoot": "peak_after_jump",
        },
    )
    for proto, title in (
        ("enrolled", "Episodic recall"),
        ("compressed", "Standalone image memory"),
        ("neural", "Learning encoders"),
    ):
        lines += ["", "## " + title]
        for case, k, layout in sorted(
            {
                (r["case"], r["capacity"], r["layout"])
                for r in real
                if r["protocol"] == proto
            }
        ):
            lines += ["", f"### {case}, capacity {k}, {layout}"]
            fields = (
                {
                    "All occluded ID": "actual_id",
                    "Surviving slots": "survivors",
                    "Survivor ID": "survivor_id",
                    "Evicted ID": "evicted_id",
                    "Clean ID": "enrolled_clean_id",
                }
                if proto == "enrolled"
                else (
                    {
                        "Clean MSE": "clean_image_mse",
                        "Inside occlusion MSE": "unseen_damaged_mse",
                        "Recovered FG": "unseen_missing_foreground_recovery",
                        "False FG": "unseen_false_foreground",
                        "Enrolled ID": "actual_id",
                    }
                    if proto == "compressed"
                    else {
                        "Original anchor ID": "actual_id",
                        "Current anchor MSE": "current_anchor_mse",
                        "Clean task": "clean_task",
                        "Damaged task": "damaged_task",
                        "Bypass clean": "bypass_clean",
                        "Bypass damaged": "bypass_damaged",
                    }
                )
            )
            fields.update(
                {
                    "Supported fraction": "support_fraction",
                    "Forecasts accepted": "accepted",
                }
            )
            arm_table(
                lines,
                [
                    r
                    for r in real
                    if (r["protocol"], r["case"], r["capacity"], r["layout"])
                    == (proto, case, k, layout)
                ],
                fields,
            )
    lines += [
        "",
        "## Threshold sensitivity",
        "",
        "Training seeds 201–203. Each entry gives the lowest and highest balanced error among the grid settings sharing that value. [Complete grid](validation.json)",
    ]
    for key in tuning["selected"]:
        table(
            lines,
            [key, "Best error", "Worst error"],
            [
                [v, fmt(min(z)), fmt(max(z))]
                for v in sorted({t["settings"][key] for t in tuning["trials"]})
                for z in [
                    [t["error"] for t in tuning["trials"] if t["settings"][key] == v]
                ]
            ],
        )
    lines += [
        "",
        "On fresh official MNIST training batches, a fixed 80-slot bank produced the following independent support. This diagnostic did not change the selected settings. [All calibration batches](image_support_validation.json)",
    ]
    iv = json.loads((BASE / "image_support_validation.json").read_text())
    table(
        lines,
        [
            "Batch",
            "Confidence",
            "Quorum fraction",
            "Mean supported fraction",
            "Max supported fraction",
            "Accepted / batches",
        ],
        [
            [
                b,
                c,
                f,
                fmt(mean(r["supported"] for r in z)),
                fmt(max(r["supported"] for r in z)),
                f"{sum(r['reason'] == 'accepted' for r in z)}/{len(z)}",
            ]
            for b, c, f in sorted(
                {(r["batch"], r["confidence"], r["fraction"]) for r in iv}
            )
            for z in [
                [
                    r
                    for r in iv
                    if (r["batch"], r["confidence"], r["fraction"]) == (b, c, f)
                ]
            ]
        ],
    )
    lines += [
        "",
        "## Computational cost",
        "",
        "One CPU write, 80 slots, 784 coordinates, 256 observations, float64, no returned diagnostics, frozen layout. Time is the median of seven unprofiled replays. Transient bytes are the allocator peak above the larger endpoint of a separate CPU memory timeline. [Timing samples and allocator totals](cost.json)",
    ]
    cost = json.loads((BASE / "cost.json").read_text())
    table(
        lines,
        [
            "Writer",
            "Persistent tensor bytes",
            "Transient CPU tensor bytes",
            "Median write ms",
        ],
        [
            [
                LABEL[a],
                v["persistent_bytes"],
                v["temporary_above_endpoints"],
                fmt(1000 * v["median_seconds"]),
            ]
            for a, v in cost.items()
        ],
    )
    lines += [
        "",
        "![Individual innovations, shared movement, support and disagreement](consensus_trajectory.png)",
        "",
        "![Gain, uncertainty, compatibility, separation and retention](consensus_diagnostics.png)",
        "",
        "![Episodic recall across five rehearsals and 4,096 distractors, with seed ranges](episodic_retention.png)",
    ]
    (BASE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    figures()
    print(f"{len(syn)} synthetic and {len(real)} real per-seed comparisons")


if __name__ == "__main__":
    main()
