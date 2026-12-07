"""Paired drift geometry, sparse-support and encoder results for the temporal study."""

from collections import Counter
import json
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from consensus_study import load
from drift_report import write_csv
from hopfield_writes import TEMPORAL_ARMS, TEMPORAL_WINDOWS
from temporal_encoder_drift import BASE, SEEDS
from temporal_streams import CASES
from temporal_study import sparse_decision, encoder_decision


def average(values):
    v = [x for x in values if x is not None]
    return mean(v) if v else None


def fmt(x):
    return "—" if x is None else f"{x:.5g}"


def table(lines, head, rows):
    lines.extend(
        ["", "| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    )
    lines.extend("| " + " | ".join(str(x) for x in row) + " |" for row in rows)


def stats(records):
    decisions = [v for v in records if v["reason"] != "collecting"]
    reasons = Counter(v["reason"] for v in decisions)
    return dict(
        decisions=len(decisions),
        accepted=reasons["accepted"],
        reject_support=reasons["support"],
        reject_small=reasons["small"],
        reject_disagreement=reasons["disagreement"],
        accept_rate=reasons["accepted"] / len(decisions) if decisions else None,
        batch_support=average(
            [v.get("batch_supported", len(v["slots"])) for v in records]
        ),
        decision_support=average([len(v["slots"]) for v in decisions]),
        mean_rho=average([v["rho"] for v in decisions]),
        within_duplicates=sum(v.get("duplicates_within", 0) for v in records),
        cross_duplicates=sum(v.get("duplicates_across", 0) for v in records),
        discarded_votes=sum(v.get("discarded_votes", 0) for v in records),
        oldest_age=average([v.get("oldest_age", 0) for v in decisions]),
    )


def synthetic_rows():
    rows = []
    for seed in SEEDS:
        for stage in ("frozen", "live", "compact"):
            f = BASE / f"{stage}_{seed}.json.gz"
            if not f.exists():
                continue
            for case, arms in load(f)["cases"].items():
                for arm, a in arms.items():
                    trace = a["trace"]
                    votes = [t["consensus"] for t in trace if t["consensus"]]
                    if arm in TEMPORAL_WINDOWS:
                        window = TEMPORAL_WINDOWS[arm]
                        previous = None
                        for step, vote in enumerate(votes, 1):
                            if previous is not None and vote["previous"] != previous:
                                raise ValueError(
                                    "Delayed forecast differs from previous output"
                                )
                            phase = (step - 1) % window + 1
                            if (
                                vote["block_step"] != phase
                                or vote["oldest_age"] >= phase
                                or (vote["reason"] == "collecting") != (phase < window)
                                or (vote["reason"] == "accepted")
                                != any(vote["forecast"])
                            ):
                                raise ValueError("Inconsistent temporal evidence trace")
                            previous = vote["forecast"]
                    rows.append(
                        dict(
                            seed=seed,
                            stage=stage,
                            case=case,
                            arm=arm,
                            archive=f.name,
                            tracking=a["mean_tracking"],
                            disturbance=a["mean_disturbance"],
                            old_id=trace[-1]["old_id"],
                            old_mse=trace[-1]["old_mse"],
                            current_mse=trace[-1]["current_read_mse"],
                            swaps=sum(t["replaced"] is not None for t in trace),
                            gain=mean(mean(t["gain"]) for t in trace),
                            Q=mean(mean(t["Q_base"]) for t in trace),
                            seconds=a["write_seconds"],
                            **stats(votes),
                        )
                    )
    return rows


def geometry_rows(seed, raw):
    rows = []
    for task, t in raw["tasks"].items():
        for source, records in [
            ("optimizer_batch", t["steps"]),
            ("fixed_panel", t["intervals"]["1"]),
        ]:
            for epoch in (1, 2, 3):
                sel = [
                    r
                    for r in records
                    if (r.get("end", r.get("step")) - 1) // 32 + 1 == epoch
                ]
                for weight in ("samples", "equal_regions"):
                    vals = [r[weight] for r in sel]
                    for v in vals:
                        if v["energy"] and abs(v["C"] + v["U"] - 1) > 1e-10:
                            raise ValueError("Coherence identity failed")
                    total = sum(v["energy"] for v in vals)
                    rows.append(
                        dict(
                            seed=seed,
                            task=task,
                            epoch=epoch,
                            source=source,
                            weight=weight,
                            mean_C=average([v["C"] for v in vals]),
                            mean_U=average([v["U"] for v in vals]),
                            energy=total / len(vals),
                            pooled_C=1
                            - sum(v["unexplained_energy"] for v in vals) / total
                            if total
                            else None,
                            zero_energy=sum(v["energy"] == 0 for v in vals),
                            occupied=mean(r["regions"] for r in sel),
                        )
                    )
    return rows


def alignment(trace, external, w, weight):
    ends = {r["end"]: r[weight] for r in external["intervals"][str(w)]}
    dots = []
    sq = err = on_true = on_err = 0.0
    ratios = []
    accepted = 0
    for v in trace:
        if v["reason"] == "collecting":
            continue
        z = ends[v["step"]]
        truth = np.asarray(z["mean"])
        pred = np.asarray(v["forecast"])
        energy = float(truth @ truth)
        error = float((pred - truth) @ (pred - truth))
        sq += energy
        err += error
        if v["reason"] == "accepted":
            accepted += 1
            on_true += energy
            on_err += error
            if energy and np.linalg.norm(pred):
                dots.append(
                    float((pred @ truth) / (np.linalg.norm(pred) * np.sqrt(energy)))
                )
                ratios.append(float(np.linalg.norm(pred) / np.sqrt(energy)))
    return dict(
        cosine=average(dots),
        ratio=average(ratios),
        accepted_nmse=on_err / on_true if on_true else None,
        nmse=err / sq if sq else None,
        aligned=len(dots),
        accepted_blocks=accepted,
    )


def encoder_rows(seed, geo):
    f = BASE / f"encoder_{seed}.json.gz"
    rows = []
    if not f.exists():
        return rows
    data = load(f)
    old = load(BASE.parent / "adaptive_drift" / f"neural_seed{seed}.json.gz")
    for task, v in data["tasks"].items():
        ext = geo["tasks"][task]
        if not np.allclose(
            v["encoder_drift"],
            [z["samples"]["energy"] for z in ext["steps"]],
            rtol=1e-5,
            atol=1e-10,
        ):
            raise ValueError("External and observed encoder runs are not paired")
        for key, a in v["arms"].items():
            layout, arm = key.split("/")
            if arm == "hard" and any(
                a[k] != old["tasks"][task]["arms"][key][k]
                for k in ("damaged_task", "clean_task", "current_anchor_mse", "lineage")
            ):
                raise ValueError("Historical hard control mismatch")
            trace = a["vote_trace"]
            last = a["trace"][-1]
            row = dict(
                seed=seed,
                layout=layout,
                task=task,
                arm=arm,
                archive=f.name,
                steps=a["steps"],
                old_id=last["old_cue_id"],
                old_mse=last["anchor_cue_mse"]
                if "anchor_cue_mse" in last
                else a["lineage"]["noisy"]["actual"]["mse"],
                current=a["current_anchor_mse"],
                current_id=a["current_anchor_id"],
                clean_task=a["clean_task"],
                damaged_task=a["damaged_task"],
                clean_hidden=a["clean_hidden_mse"],
                damaged_hidden=a["damaged_hidden_mse"],
                bypass_clean=v["bypass_clean"],
                bypass_damaged=v["bypass_damaged"],
                swaps=len(a["replacements"]),
                survivors=len(a["survivors"]),
                seconds=a["write_seconds"],
                **stats(trace),
            )
            for weight in ("samples", "equal_regions"):
                row.update(
                    {
                        weight + "_" + k: val
                        for k, val in alignment(
                            trace, ext, TEMPORAL_WINDOWS.get(arm, 1), weight
                        ).items()
                    }
                )
            rows.append(row)
    return rows


def grouped(rows, fields):
    return [fmt(average([r[k] for r in rows])) for k in fields]


def figures(geo, syn, enc):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    for j, task in enumerate(("classification", "autoencoder")):
        for key, label in (("samples", "Samples"), ("equal_regions", "Equal regions")):
            z = [
                r
                for r in geo
                if r["source"] == "optimizer_batch"
                and r["weight"] == key
                and r["task"] == task
            ]
            for ax, field in ((axes[0, j], "mean_C"), (axes[1, j], "energy")):
                y = np.array(
                    [
                        [
                            next(
                                r[field]
                                for r in z
                                if r["seed"] == s and r["epoch"] == e
                            )
                            for e in (1, 2, 3)
                        ]
                        for s in SEEDS
                    ]
                )
                ax.plot((1, 2, 3), y.mean(0), "o-", label=label)
                ax.fill_between((1, 2, 3), y.min(0), y.max(0), alpha=0.12)
        axes[0, j].set(
            title=task.capitalize(), ylim=(0, 1.04), ylabel="Mean one-step coherence"
        )
        axes[1, j].set(xlabel="Epoch", ylabel="Mean displacement energy", yscale="log")
        for a in axes[:, j]:
            a.set_xticks([1, 2, 3])
    axes[0, 0].legend()
    fig.suptitle("Same-input optimizer displacement · three-seed means and ranges")
    fig.savefig(BASE / "encoder_geometry.png", dpi=150)
    plt.close(fig)
    r = load(BASE / "frozen_42.json.gz")["cases"]["sparse"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    ordered_arms = (
        "consensus_q",
        "feasible_q",
        "temporal_q2",
        "temporal_q4",
        "temporal_q8",
        "temporal_q16",
    )
    for index, arm in enumerate(ordered_arms):
        tr = r[arm]["trace"]
        t = [v["step"] for v in tr]
        d = [v["consensus"] for v in tr]
        axes[0, 0].plot(t, [max(v["tracking"], 1e-8) for v in tr], label=arm, lw=1.3)
        axes[1, 0].scatter(
            [i for i, x in zip(t, d) if x["reason"] == "accepted"],
            [index] * sum(x["reason"] == "accepted" for x in d),
            s=12,
        )
    tr = r["temporal_q4"]["trace"]
    d = [v["consensus"] for v in tr]
    axes[0, 1].plot(t, [v["batch_supported"] for v in d], label="Current batch")
    axes[0, 1].plot(t, [len(v["slots"]) for v in d], label="Accumulated")
    axes[0, 1].plot(t, [v["required"] for v in d], ":", color="k", label="Required")
    axes[0, 1].legend(fontsize=8)
    axes[0, 0].set(title="Sparse translation", ylabel="Population MSE", yscale="log")
    axes[0, 0].legend(fontsize=7, ncol=2)
    axes[0, 1].set(title="Independent support, four-batch window", ylabel="Slots")
    axes[1, 0].set_yticks(range(len(ordered_arms)), ordered_arms)
    axes[1, 0].set(
        title="Accepted estimates",
        xlabel="Online write",
        xlim=(1, t[-1]),
        ylim=(-0.5, len(ordered_arms) - 0.5),
    )
    axes[1, 1].plot(t, [mean(v["q_used"]) for v in d], label="Used Q")
    axes[1, 1].plot(t, [mean(v["Q_base"]) for v in tr], label="Base Q")
    axes[1, 1].set(title="One-write bonus and movement variance", xlabel="Online write")
    axes[1, 1].legend()
    fig.suptitle("Disjoint evidence windows · frozen slots, seed 42")
    fig.savefig(BASE / "sparse_windows.png", dpi=150)
    plt.close(fig)
    if enc:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for task in ("classification", "autoencoder"):
            z = [r for r in enc if r["layout"] == "frozen" and r["task"] == task]
            ordered = list(TEMPORAL_WINDOWS)
            for a, key in zip(ax, ("accept_rate", "samples_cosine")):
                a.plot(
                    range(len(ordered)),
                    [
                        average([r[key] for r in z if r["arm"] == arm])
                        for arm in ordered
                    ],
                    "o-",
                    label=task,
                )
                a.set_xticks(range(len(ordered)), ["1", "2", "4", "8", "16"])
                a.set_xlabel("Window (minibatches)")
        ax[0].set(ylabel="Fraction of completed blocks", title="Accepted consensus")
        ax[1].set(
            ylabel="Cosine similarity",
            ylim=(-1, 1),
            title="Accepted estimate versus actual displacement",
        )
        ax[0].legend()
        fig.savefig(BASE / "encoder_votes.png", dpi=150)
        plt.close(fig)


def main():
    syn = synthetic_rows()
    geo = []
    enc = []
    for seed in SEEDS:
        g = load(BASE / f"geometry_{seed}.json.gz")
        geo += geometry_rows(seed, g)
        enc += encoder_rows(seed, g)
    for name, z in (("synthetic", syn), ("geometry", geo), ("encoder", enc)):
        if z:
            write_csv(BASE / f"{name}_per_seed.csv", z)
    decision = json.loads((BASE / "sparse_decision.json").read_text())
    assert decision == sparse_decision()
    lines = [
        "# Spatiotemporal consensus measurements",
        "",
        "Arithmetic means across seeds 42, 43 and 44. Errors are per coordinate unless stated. Missing directions and empty denominators are shown as dashes. [Design and interpretation](../../TEMPORAL_CONSENSUS.md) · [Per-seed geometry](geometry_per_seed.csv) · [Synthetic results](synthetic_per_seed.csv)",
        "",
        "## Paired encoder geometry",
    ]
    for source in ("optimizer_batch", "fixed_panel"):
        lines += ["", f"### {source.replace('_', ' ')}"]
        table(
            lines,
            [
                "Task",
                "Epoch",
                "Weighting",
                "Mean C",
                "Mean U",
                "Energy",
                "Energy-weighted C",
                "Zero-energy steps",
            ],
            [
                [
                    t,
                    e,
                    w,
                    *grouped(
                        z, ("mean_C", "mean_U", "energy", "pooled_C", "zero_energy")
                    ),
                ]
                for t in ("classification", "autoencoder")
                for e in (1, 2, 3)
                for w in ("samples", "equal_regions")
                for z in [
                    [
                        r
                        for r in geo
                        if (r["task"], r["epoch"], r["weight"], r["source"])
                        == (t, e, w, source)
                    ]
                ]
            ],
        )
    lines += [
        "",
        "## Feasible-quorum calibration",
        "",
        "Separate training-only trials. FP is acceptance on negative cases including coordinated interference. FN is rejection on true translations. [Observations and per-setting outcomes](validation.json)",
    ]
    v = json.loads((BASE / "validation.json").read_text())
    table(
        lines,
        ["Confidence", "Fraction", "FP", "FN", "Balanced error"],
        [
            [
                x["confidence"],
                x["fraction"],
                fmt(x["fp"]),
                fmt(x["fn"]),
                fmt(x["score"]),
            ]
            for x in v["trials"]
        ],
    )
    for stage in ("frozen", "live", "compact"):
        z = [r for r in syn if r["stage"] == stage]
        if not z:
            continue
        arms = [a for a in TEMPORAL_ARMS if any(r["arm"] == a for r in z)]
        lines += [
            "",
            f"## {stage.capitalize()} synthetic tracking",
            "",
            "Mean post-warm-up MSE to the stipulated targets. Independent motions and coordinated distractors use their own external targets.",
        ]
        table(
            lines,
            ["Stream", *arms],
            [
                [
                    c,
                    *[
                        fmt(
                            average(
                                [
                                    r["tracking"]
                                    for r in z
                                    if r["case"] == c and r["arm"] == a
                                ]
                            )
                        )
                        for a in arms
                    ],
                ]
                for c in CASES
            ],
        )
    lines += [
        "",
        "### Effect of float32 accumulation",
        "",
        "Paired against the full-precision run of every frozen scenario and seed. A decision change counts a difference in the total number of accepted blocks for a case and seed.",
    ]
    frozen = {
        (r["arm"], r["case"], r["seed"]): r for r in syn if r["stage"] == "frozen"
    }
    table(
        lines,
        [
            "Window",
            "Runs",
            "Max absolute change in tracking MSE",
            "Max absolute change in original ID",
            "Runs with acceptance count change",
        ],
        [
            [
                a,
                len(z),
                fmt(max(abs(r["tracking"] - b["tracking"]) for r, b in z)),
                fmt(max(abs(r["old_id"] - b["old_id"]) for r, b in z)),
                sum(r["accepted"] != b["accepted"] for r, b in z),
            ]
            for a in TEMPORAL_WINDOWS
            for z in [
                [
                    (r, frozen[(a, r["case"], r["seed"])])
                    for r in syn
                    if r["stage"] == "compact" and r["arm"] == a
                ]
            ]
            if z
        ],
    )
    lines += ["", "## Sparse qualification"]
    table(
        lines,
        [
            "Window",
            "Seed",
            "Tracking improvement",
            "Extra distant disturbance / spacing²",
            "Accepted",
            "Duplicate accepts",
            "Passed",
        ],
        [
            [
                arm,
                s["seed"],
                fmt(s["improvement"]),
                fmt(s["extra_disturbance"]),
                s["votes"],
                s["repeat_accepts"],
                s["passed"],
            ]
            for arm, out in decision.items()
            for s in out["seeds"]
        ],
    )
    if enc:
        lines += [
            "",
            "## Learning encoders",
            "",
            "Cosine and norm ratios average defined accepted directions. Forecast NMSE compares against sample-weighted true window translations. Abstention is a zero forecast. [Per-seed encoder scores and agreement for both weightings](encoder_per_seed.csv)",
        ]
        for t in ("classification", "autoencoder"):
            for l in ("frozen", "live"):
                lines += ["", f"### {t}, {l}"]
                table(
                    lines,
                    [
                        "Arm",
                        "Original ID",
                        "Current anchor MSE",
                        "Clean task",
                        "Damaged task",
                        "Bypass damaged",
                        "Accepted",
                        "Decisions",
                        "Accepted cosine",
                        "Norm ratio",
                        "Forecast NMSE",
                    ],
                    [
                        [
                            a,
                            *grouped(
                                z,
                                (
                                    "old_id",
                                    "current",
                                    "clean_task",
                                    "damaged_task",
                                    "bypass_damaged",
                                    "accepted",
                                    "decisions",
                                    "samples_cosine",
                                    "samples_ratio",
                                    "samples_nmse",
                                ),
                            ),
                        ]
                        for a in TEMPORAL_ARMS
                        for z in [
                            [
                                r
                                for r in enc
                                if (r["arm"], r["task"], r["layout"]) == (a, t, l)
                            ]
                        ]
                        if z
                    ],
                )
        qualified = [k for k, x in decision.items() if x["passed"]]
        pixels = json.loads((BASE / "pixel_decision.json").read_text())
        assert pixels == encoder_decision(qualified)
        lines += ["", "## Pixel benchmark decision", ""]
        passed = [k for k, v in pixels.items() if v["passed"]]
        lines += [
            "Qualified combinations: " + ", ".join(passed)
            if passed
            else "No writer met the encoder improvement and retention criterion on all three seeds. The full raw-image benchmarks were not run.",
            "",
            "[Per-seed promotion components](pixel_decision.json)",
        ]
        if passed:
            px = []
            for f in sorted(BASE.glob("pixels_*.json.gz")):
                d = load(f)
                for key, a in d["arms"].items():
                    scores = (
                        a["unseen"] if d["protocol"] == "compressed" else a["enrolled"]
                    )
                    oc = scores["occlusion"]
                    px.append(
                        dict(
                            seed=d["seed"],
                            dataset=d["dataset"],
                            protocol=d["protocol"],
                            capacity=d["capacity"],
                            writer=key,
                            inside=oc["damaged_mse"],
                            foreground=oc["missing_foreground_recovery"],
                            false_foreground=oc["false_foreground"],
                            clean=scores["clean"]["mse"],
                            old_id=a["trace"][-1]["old_cue_id"],
                        )
                    )
            if len(list(BASE.glob("pixels_*.json.gz"))) != 18:
                raise ValueError("Incomplete conditional pixel evaluation")
            write_csv(BASE / "pixels_per_seed.csv", px)
            lines += ["", "[Completed full image comparisons](pixels_per_seed.csv)"]
    cost = json.loads((BASE / "cost.json").read_text())
    lines += [
        "",
        "## CPU storage and timing",
        "",
        "80 slots, 784 coordinates, batches of 64. Persistent bytes include cross-batch fingerprints. Transient bytes are the largest of the sampled CPU allocator peaks above the larger endpoint. [Per-step bytes and timing samples](cost.json)",
    ]
    table(
        lines,
        [
            "Arm",
            "Peak persistent tensor bytes",
            "Sampled transient tensor bytes",
            "Sampled Python transient bytes",
            "Mean median write ms",
        ],
        [
            [
                a,
                v["peak_persistent"],
                v["peak_sampled_transient"],
                v["peak_python_traced"],
                fmt(v["mean_median_ms"]),
            ]
            for a, v in cost.items()
        ],
    )
    lines += [
        "",
        "![Paired encoder drift geometry](encoder_geometry.png)",
        "",
        "![Sparse evidence accumulation and Q](sparse_windows.png)",
    ]
    if enc:
        lines += [
            "",
            "![Forecast frequency and interval-matched agreement](encoder_votes.png)",
        ]
    (BASE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    figures(geo, syn, enc)
    print("Per-seed rows:", len(syn), len(geo), len(enc))


if __name__ == "__main__":
    main()
