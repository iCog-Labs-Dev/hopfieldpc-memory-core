"""Calibrate, evaluate frozen synthetic banks, then conditionally run real-data protocols."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from compatibility_study import HERE, HIST_EDGES, identity_rate, rng, save
from consensus_streams import CASES, calibration, stream
from drift_study import archive, images
from drift_audit import persistent
from drift_challenges import neural
from hopfield_writes import CONSENSUS_ARMS, bank_for
from hopfieldpc.gass.consensus import geometric_median


BASE = HERE / "results" / "consensus"
SEEDS = (42, 43, 44)
NEW = ("consensus_q", "consensus_predict")


def load(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def serial(x):
    return x.tolist() if isinstance(x, torch.Tensor) else x


def state_hash(bank):
    h = hashlib.sha256()
    for name, x in sorted(vars(bank).items()):
        if isinstance(x, torch.Tensor):
            h.update(name.encode())
            h.update(x.contiguous().cpu().numpy().tobytes())
    e = getattr(bank, "window_evidence", None)
    if e:
        for name, v in sorted(vars(e).items()):
            h.update(name.encode())
            h.update(
                v.contiguous().cpu().numpy().tobytes()
                if isinstance(v, torch.Tensor)
                else str(v).encode()
            )
    return h.hexdigest()


def trajectory(seed, case, layout, settings, arms, *, source=stream):
    p, steps = source(seed, case)
    pair = torch.pdist(p)
    spacing = float(
        torch.cdist(p, p).fill_diagonal_(torch.inf).amin(1).square().median()
        / p.size(1)
    )
    cue = p + 0.15 * torch.randn(p.shape, generator=rng(seed + 90), dtype=p.dtype)
    out = {}
    for arm in arms:
        bank = bank_for(arm, len(p), 32.0, 0.25, consensus=settings)
        bank.write(p)
        trace = []
        elapsed = 0.0
        for step, (x, target) in enumerate(steps, 1):
            before = bank.centers
            clock = perf_counter()
            d = bank.write(x, diagnostics=True, freeze_layout=layout == "frozen")
            elapsed += perf_counter() - clock
            current = bank.centers
            c = d.get("compatibility")
            cs = d.get("consensus")
            along = None
            shift = (target - p).mean(0)
            if shift.norm() > 1e-8:
                along = float(((current - target) @ (shift / shift.norm())).mean())
            trace.append(
                dict(
                    step=step,
                    tracking=float((current - target).square().mean()),
                    source_error=float((current[0] - target[0]).square().mean()),
                    old_mse=float((bank.read(cue) - p).square().mean()),
                    old_id=identity_rate(bank.read(cue), p),
                    current_read_mse=float(
                        (bank.read(target) - target).square().mean()
                    ),
                    disturbance=float((current - p).square().mean()),
                    max_disturbance=float((current - p).square().mean(1).max()),
                    projected_error=along,
                    separation_min=float(torch.pdist(current).min()),
                    separation_mean=float(torch.pdist(current).mean()),
                    geometry_error=float(
                        (torch.pdist(current) - torch.pdist(target)).square().mean()
                        / pair.square().mean()
                    ),
                    centers=current.tolist(),
                    target=target.tolist(),
                    mass=d["mass"].tolist(),
                    gain=d["gain"].tolist(),
                    Q_base=bank.slot_process_noise.tolist(),
                    R=d["R"].tolist(),
                    P=bank.variances.tolist(),
                    compatibility_hist=None
                    if c is None
                    else torch.bincount(
                        torch.bucketize(c.flatten(), c.new_tensor(HIST_EDGES)),
                        minlength=len(HIST_EDGES) + 1,
                    ).tolist(),
                    compatibility_mean=None if c is None else float(c.mean()),
                    effective_per_row=float(d["mass"].sum() / len(x)),
                    step_motion=float((current - before).square().mean()),
                    replaced=d["replaced"],
                    consensus=None
                    if cs is None
                    else {k: serial(v) for k, v in cs.items()},
                    state_hash=state_hash(bank),
                )
            )
        post = trace[5:] if not case.startswith("old_") else trace[4:]
        hold = [
            max(0.0, v["projected_error"])
            for v in trace[21:]
            if v["projected_error"] is not None
        ]
        out[arm] = dict(
            trace=trace,
            spacing=spacing,
            mean_tracking=mean(s["tracking"] for s in post),
            mean_disturbance=mean(s["disturbance"] for s in post),
            max_plateau_overshoot=max(hold, default=None),
            write_seconds=elapsed,
            persistent_bytes=persistent(bank),
        )
    return out


def ambiguity_checks(cases):
    for a, b in (("translation", "coordinated"), ("old_shift", "old_unrelated")):
        for arm, x in cases[a].items():
            assert [s["state_hash"] for s in x["trace"]] == [
                s["state_hash"] for s in cases[b][arm]["trace"]
            ]


def promotion(base):
    decisions = {}
    for arm in NEW:
        per = []
        for seed in SEEDS:
            d = load(base / f"synthetic_frozen_{seed}.json.gz")["cases"]
            tracking = (
                1
                - d["translation"][arm]["mean_tracking"]
                / d["translation"]["gated"]["mean_tracking"]
            )
            extra = {
                c: (d[c][arm]["mean_disturbance"] - d[c]["gated"]["mean_disturbance"])
                / d[c][arm]["spacing"]
                for c in ("near", "far")
            }
            per.append(
                dict(
                    seed=seed,
                    tracking_improvement=tracking,
                    extra_disturbance=extra,
                    passed=tracking >= 0.2 and max(extra.values()) <= 0.01,
                )
            )
        decisions[arm] = dict(seeds=per, passed=all(s["passed"] for s in per))
    return decisions


def false_vote_and_replay(seed, settings):
    p, steps = stream(seed, "translation")
    # Exact duplicates of a cue orthogonal to a circle of equal-norm centers.
    far = (steps[-1][1] - p).mean(0) * 10
    x = far.repeat(128, 1)
    bank = bank_for("consensus_predict", len(p), 32.0, 0.25, consensus=settings)
    bank.write(p)
    d = bank.write(x, freeze_layout=True, diagnostics=True)
    r = d["responsibility"]
    mass = r.sum(0)
    valid = mass >= settings["min_distinct"]
    z = (r[:, valid] / mass[valid]).T @ x - p[valid]
    naive = geometric_median(z)
    power = naive.square().mean()
    rho = (z - naive).square().mean(1).median() / (power + 1e-12)
    soft_accept = (
        len(z) >= 3
        and len(z) / len(p) >= settings["min_fraction"]
        and power / bank.dispersion[valid].median() >= settings["min_power"]
        and rho <= settings["max_rho"]
    )
    # Fork on the final moving batch, then hold the target fixed. The counterfactual
    # deliberately reuses its last forecast and never runs as a production arm.
    b = bank_for("consensus_predict", len(p), 32.0, 0.25, consensus=settings)
    b.write(p)
    for sample, _ in steps[:21]:
        b.write(sample, freeze_layout=True)
    replay = type(b).from_state_dict(b.state_dict())
    fixed = b.shared_displacement.clone()
    axis = (steps[20][1] - p).mean(0)
    axis = axis / axis.norm()
    series = []
    for x, target in steps[21:]:
        replay.shared_displacement = fixed.clone()
        b.write(x, freeze_layout=True)
        replay.write(x, freeze_layout=True)
        series.append(
            dict(
                normal_projection=float(((b.centers - target) @ axis).mean()),
                replay_projection=float(((replay.centers - target) @ axis).mean()),
                normal_mse=float((b.centers - target).square().mean()),
                replay_mse=float((replay.centers - target).square().mean()),
            )
        )
    return dict(
        naive_supported=int(valid.sum()),
        naive_rho=float(rho),
        naive_accepted=bool(soft_accept),
        distinct_supported=len(d["consensus"]["slots"]),
        distinct_reason=d["consensus"]["reason"],
        replay_forecast_rms=float(fixed.square().mean().sqrt()),
        plateau=series,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(
            "tune",
            "frozen",
            "decision",
            "live",
            "real",
            "interaction",
            "control",
        ),
        required=True,
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    base = args.out
    torch.set_num_threads(2 if args.stage == "real" else 1)
    if args.stage == "tune":
        save(base / "validation.json", calibration())
        return
    settings = json.loads((base / "validation.json").read_text())["selected"]
    if args.stage == "decision":
        decision = promotion(base)
        save(base / "decision.json", decision)
        print(decision)
        return
    if args.stage in ("live", "real", "interaction"):
        decision = promotion(base)
        if not any(v["passed"] for v in decision.values()):
            print("Synthetic promotion criterion was not met.")
            return
    for seed in args.seeds:
        if args.stage == "control":
            for layout in ("frozen", "live"):
                cases = {
                    c: trajectory(seed, c, layout, settings, ("uncertain",))
                    for c in CASES
                }
                ambiguity_checks(cases)
                archive(
                    base / f"control_{layout}_{seed}.json.gz",
                    dict(seed=seed, layout=layout, cases=cases),
                )
        elif args.stage == "real":
            # Baselines with identical data order, seeds and detached encoder are
            # archived in adaptive_drift. Re-run hard as a pairing control.
            opts = dict(
                arms=("hard", *(a for a in NEW if decision[a]["passed"])),
                consensus=settings,
            )
            results = neural(seed, {}, **opts)
            archive(base / f"neural_{seed}.json.gz", results)
            for proto, name, k in [("enrolled", "mnist", 80)] + [
                ("compressed", name, k)
                for name in ("mnist", "fashion")
                for k in (32, 80)
            ]:
                path = base / f"{proto}_{name}_k{k}_{seed}.json.gz"
                archive(path, images(proto, name, k, seed, {}, **opts))
                print(path.name, flush=True)
        else:
            layout = "frozen" if args.stage in ("frozen", "interaction") else "live"
            arms = (
                ("consensus_both",) if args.stage == "interaction" else CONSENSUS_ARMS
            )
            cases = {c: trajectory(seed, c, layout, settings, arms) for c in CASES}
            ambiguity_checks(cases)
            path = base / f"synthetic_{args.stage}_{seed}.json.gz"
            archive(
                path,
                dict(
                    seed=seed,
                    layout=layout,
                    cases=cases,
                    settings=settings,
                    probes=false_vote_and_replay(seed, settings)
                    if args.stage == "frozen"
                    else None,
                ),
            )
            print(path.name, flush=True)


if __name__ == "__main__":
    main()
