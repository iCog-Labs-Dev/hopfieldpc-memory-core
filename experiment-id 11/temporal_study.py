"""Run the frozen sparse gate before encoder experiments, and the encoder gate before pixels."""

import argparse
import json
from statistics import mean

import torch

from compatibility_study import save
from consensus_study import load, trajectory
from drift_challenges import neural
from drift_study import archive, images
from hopfield_writes import (
    TEMPORAL_ARMS,
    TEMPORAL_WINDOWS,
    DRIFT_SETTINGS,
    TEMPORAL_SETTINGS,
)
from temporal_encoder_drift import BASE, SEEDS
from temporal_streams import CASES, calibration, temporal_stream


LONG = tuple(a for a, w in TEMPORAL_WINDOWS.items() if w > 1)
CONTROLS = tuple(a for a in TEMPORAL_ARMS if a not in LONG)


def synthetic(seed, layout, settings, arms, compact=False):
    cases = {}
    for case in CASES:
        result = {}
        for arm in arms:
            cfg = dict(settings, compact=compact) if arm in TEMPORAL_WINDOWS else None
            a = trajectory(seed, case, layout, cfg, (arm,), source=temporal_stream)[arm]
            if case in CASES[:5]:
                post = a["trace"][8:]
                a["mean_tracking"] = mean(s["tracking"] for s in post)
                a["mean_disturbance"] = mean(s["disturbance"] for s in post)
            result[arm] = a
        cases[case] = result
    for first, second in (
        ("sparse", "sparse_coordinated"),
        ("translation", "coordinated"),
        ("old_shift", "old_unrelated"),
    ):
        for arm in arms:
            assert [t["state_hash"] for t in cases[first][arm]["trace"]] == [
                t["state_hash"] for t in cases[second][arm]["trace"]
            ]
    return dict(
        seed=seed, layout=layout, cases=cases, settings=settings, compact=compact
    )


def sparse_decision():
    outcomes = {arm: [] for arm in LONG}
    for seed in SEEDS:
        cases = load(BASE / f"frozen_{seed}.json.gz")["cases"]
        for arm in LONG:
            track = (
                1
                - cases["sparse"][arm]["mean_tracking"]
                / cases["sparse"]["feasible_q"]["mean_tracking"]
            )
            extra = (
                cases["sparse_far"][arm]["mean_disturbance"]
                - cases["sparse_far"]["feasible_q"]["mean_disturbance"]
            ) / cases["sparse_far"][arm]["spacing"]
            votes = sum(
                t["consensus"]["reason"] == "accepted"
                for t in cases["sparse"][arm]["trace"]
            )
            repeats = sum(
                t["consensus"]["reason"] == "accepted"
                for t in cases["repeat_blocks"][arm]["trace"]
            )
            outcomes[arm].append(
                dict(
                    seed=seed,
                    improvement=track,
                    extra_disturbance=extra,
                    votes=votes,
                    repeat_accepts=repeats,
                    passed=track >= 0.2
                    and extra <= 0.01
                    and votes > 0
                    and repeats == 0,
                )
            )
    return {
        arm: dict(seeds=rows, passed=all(r["passed"] for r in rows))
        for arm, rows in outcomes.items()
    }


def encoder_decision(passed):
    result = {}
    for seed in SEEDS:
        data = load(BASE / f"encoder_{seed}.json.gz")
        for arm in passed:
            for task in ("classification", "autoencoder"):
                arms = data["tasks"][task]["arms"]
                for layout in ("frozen", "live"):
                    a, b = [arms[layout + "/" + k] for k in (arm, "feasible_q")]
                    track = 1 - a["current_anchor_mse"] / b["current_anchor_mse"]
                    task_gain = (
                        a["damaged_task"] - b["damaged_task"]
                        if task == "classification"
                        else 1 - a["damaged_task"] / b["damaged_task"]
                    )
                    # ID is a count out of the original K anchors. Compare count
                    # differences so exactly four lost IDs out of 80 passes 5%.
                    k = data["capacity"]
                    old = (
                        round(k * a["trace"][-1]["old_cue_id"])
                        - round(k * b["trace"][-1]["old_cue_id"])
                    ) / k
                    result.setdefault(f"{layout}/{task}/{arm}", []).append(
                        dict(
                            seed=seed,
                            tracking_gain=track,
                            task_gain=task_gain,
                            retention_delta=old,
                            passed=track >= 0.05
                            and task_gain
                            >= (0.01 if task == "classification" else 0.02)
                            and old >= -0.05,
                        )
                    )
    return {
        key: dict(seeds=rows, passed=all(r["passed"] for r in rows))
        for key, rows in result.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=(
            "tune",
            "frozen",
            "decision",
            "live",
            "compact",
            "encoder",
            "pixel-decision",
            "pixels",
        ),
        required=True,
    )
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    stage = args.stage
    torch.set_num_threads(2 if stage in ("encoder", "pixels") else 1)
    if stage == "tune":
        save(BASE / "validation.json", calibration())
        return
    settings = json.loads((BASE / "validation.json").read_text())["selected"]
    if settings != TEMPORAL_SETTINGS:
        raise ValueError("Factory settings differ from calibrated settings")
    if stage != "frozen":
        decision = sparse_decision()
        qualified = tuple(k for k, v in decision.items() if v["passed"])
        if stage == "decision":
            save(BASE / "sparse_decision.json", decision)
            print("Qualified", qualified)
            return
        if not qualified:
            print("No temporal window passed sparse qualification.")
            return
        if stage in ("pixels", "pixel-decision"):
            decision = encoder_decision(qualified)
            save(BASE / "pixel_decision.json", decision)
            promoted = tuple(
                dict.fromkeys(
                    k.split("/")[-1] for k, v in decision.items() if v["passed"]
                )
            )
            if stage == "pixel-decision" or not promoted:
                print("Pixel qualification", promoted)
                return
    for seed in args.seeds:
        if stage in ("frozen", "live", "compact"):
            arms = (
                TEMPORAL_ARMS
                if stage == "frozen"
                else qualified
                if stage == "compact"
                else (*CONTROLS, *qualified)
            )
            data = synthetic(
                seed,
                "live" if stage == "live" else "frozen",
                settings,
                arms,
                stage == "compact",
            )
            archive(BASE / f"{stage}_{seed}.json.gz", data)
        elif stage == "encoder":
            data = neural(
                seed,
                DRIFT_SETTINGS,
                arms=TEMPORAL_ARMS,
                live_arms=(*CONTROLS, *qualified),
                record_votes=True,
            )
            archive(BASE / f"encoder_{seed}.json.gz", data)
        elif stage == "pixels":
            for name in ("mnist", "fashion"):
                for protocol, k in (
                    ("enrolled", 80),
                    ("compressed", 32),
                    ("compressed", 80),
                ):
                    data = images(
                        protocol,
                        name,
                        k,
                        seed,
                        DRIFT_SETTINGS,
                        arms=(*CONTROLS, *promoted),
                        record_votes=True,
                    )
                    archive(BASE / f"pixels_{protocol}_{name}_{k}_{seed}.json.gz", data)
        print(stage, seed, flush=True)


if __name__ == "__main__":
    main()
