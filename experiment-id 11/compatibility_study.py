"""Paired write ablations. All tuning uses the official MNIST training split."""

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import torch
from torchvision.datasets import FashionMNIST, MNIST

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from standalone_pixel_recall import CONDITIONS, corrupt, rng
from run_mnist import DigitModel
from hopfield_writes import ARMS, bank_for

SEEDS = (42, 43, 44)
HIST_EDGES = (1e-6, 0.001, 0.01, 0.1, 0.5, 0.9)


def image_rows(raw):
    return raw.flatten(1).float().div_(255)


def pixel_data(name, train):
    cls = MNIST if name == "mnist" else FashionMNIST
    return cls(ROOT / "data", train=train, download=False)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def scalar_mean_error(bank, target):
    return (bank.read(target) - target).square().mean().item()


def identity_rate(pred, anchors):
    winners = torch.cdist(pred.double(), anchors.double()).argmin(1)
    return float((winners == torch.arange(len(anchors))).double().mean())


def calibration():
    raw = pixel_data("mnist", True).data
    trials = []
    for arm, scales in (("soft", (1.0,)), ("gated", (0.25, 1.0, 4.0))):
        for scale in scales:
            for beta in (2.0, 8.0, 32.0):
                scores = []
                for seed in (101, 102, 103):
                    order = torch.randperm(len(raw), generator=rng(seed))
                    initial, stream, held = image_rows(raw[order[:720]]).split(
                        (80, 512, 128)
                    )
                    bank = bank_for(arm, 80, beta, scale)
                    bank.write(initial)
                    for batch in stream.split(64):
                        bank.write(batch)
                    errors = []
                    for j, group in enumerate((initial, held)):
                        cue, _ = corrupt(group, "occlusion", 0.4, rng(seed + 10 + j))
                        pred = bank.read(cue)
                        errors.append(
                            float((pred - group).square().mean() / group.var())
                        )
                        if j == 0:
                            miss = 1 - identity_rate(pred, group)
                    scores.append(
                        dict(
                            seed=seed,
                            enrolled_nmse=errors[0],
                            validation_nmse=errors[1],
                            enrolled_miss=miss,
                            score=sum(errors) + miss,
                        )
                    )
                trials.append(
                    dict(
                        arm=arm,
                        beta=beta,
                        scale=scale,
                        seeds=scores,
                        score=sum(x["score"] for x in scores) / len(scores),
                    )
                )
    beta = min((x for x in trials if x["arm"] == "soft"), key=lambda x: x["score"])[
        "beta"
    ]
    scale = min(
        (x for x in trials if x["arm"] == "gated" and x["beta"] == beta),
        key=lambda x: x["score"],
    )["scale"]
    return dict(beta=beta, initial_scale=scale, trials=trials)


def spacing(p):
    distances = torch.pdist(p) / math.sqrt(p.size(1))
    return dict(
        pair_mean_rms=float(distances.mean()), pair_min_rms=float(distances.min())
    )


class Monitor:
    def __init__(self, anchors):
        k = len(anchors)
        self.steps = self.replacements = self.rejections = self.observations = 0
        self.elapsed = self.scoring = self.novelty = self.far_mass = (
            self.aggregate_mass
        ) = 0.0
        self.cumulative = torch.zeros(k, dtype=torch.float64)
        self.hist = {
            name: torch.zeros(len(HIST_EDGES) + 1, dtype=torch.long)
            for name in ("responsibility", "effective", "novelty")
        }
        self.scale = float(
            torch.cdist(anchors.double(), anchors.double())
            .square()
            .fill_diagonal_(torch.inf)
            .amin(1)
            .median()
            / anchors.size(1)
        )
        self.trace, self.phases, self.last = [], {}, {}
        if anchors.size(1) == 784:
            self.probe, _ = corrupt(anchors, "occlusion", 0.4, rng(913))
        else:
            self.probe = anchors + 0.15 * anchors.std() * torch.randn(
                anchors.shape, generator=rng(913)
            )

    def record(self, data, phase, dim):
        self.steps += 1
        self.replacements += int(data["replaced"] is not None)
        self.rejections += int(not data["accepted"])
        effective = data["effective"]
        n = len(effective)
        self.observations += n
        movement = data["movement"] / math.sqrt(dim)
        self.cumulative += movement
        novelty = float(data["novelty"].sum())
        self.novelty += novelty
        far = data["squared_residual"] > 2 * self.scale
        far_mass = float(effective[far].sum())
        self.far_mass += far_mass
        self.aggregate_mass += float(effective.sum())
        # Slots far from EVERY row identify movement attributable solely to distant cues.
        distant = far.all(0)
        row = self.phases.setdefault(
            phase,
            dict(
                rows=0,
                novelty_sum=0.0,
                far_mass=0.0,
                far_only_mass=0.0,
                far_only_movement_rms_sum=0.0,
                far_only_slot_batches=0,
                max_far_only_move=0.0,
                max_far_only_mass=0.0,
                replacements=0,
            ),
        )
        row["rows"] += n
        row["novelty_sum"] += novelty
        row["far_mass"] += far_mass
        row["replacements"] += int(data["replaced"] is not None)
        if distant.any():
            dm = data["mass"][distant]
            row["far_only_mass"] += float(dm.sum())
            row["max_far_only_mass"] = max(row["max_far_only_mass"], float(dm.max()))
            row["far_only_slot_batches"] += int(distant.sum())
            row["far_only_movement_rms_sum"] += float(movement[distant].sum())
            row["max_far_only_move"] = max(
                row["max_far_only_move"], float(movement[distant].max())
            )
        for key in self.hist:
            x = data[key].contiguous().flatten()
            edges = x.new_tensor(HIST_EDGES)
            self.hist[key] += torch.bincount(
                torch.bucketize(x, edges), minlength=len(edges) + 1
            )
        self.last = {key: data[key].tolist() for key in ("R", "gain", "mass")}

    def sample(self, bank, anchor, phase, step, before, after, data):
        read = bank.read(self.probe)
        row = dict(
            step=step,
            phase=phase,
            anchor_clean_mse=scalar_mean_error(bank, anchor),
            anchor_id=identity_rate(bank.read(anchor), anchor),
            active=len(bank.centers),
            anchor_cue_id=identity_rate(read, anchor),
            anchor_cue_mse=float((read - anchor).square().mean()),
            net_slot_shift_rms=float(
                (bank.centers - anchor).square().mean(1).sqrt().mean()
            ),
            **spacing(bank.centers),
            cumulative_move_rms=float(self.cumulative.mean()),
            replacements=self.replacements,
            incoming_before=before,
            incoming_after=after,
        )
        if data is not None and data.get("guard"):
            row["guard"] = dict(accepted=data["accepted"], **data["guard"])
        if anchor.size(1) == 2:
            row["centers"] = bank.centers.tolist()
            row["rare_cue_mse"] = float((read[7] - anchor[7]).square().mean())
            if data is not None and step in (1, 49, 97, 112):
                for key in ("responsibility", "effective", "novelty"):
                    row[key] = data[key][:12].tolist()
        self.trace.append(row)

    def result(self, bank):
        s = getattr(bank, "dispersion", None)
        tensors = [bank.centers, bank.variances, bank.slot_process_noise] + (
            [] if s is None else [s]
        )
        return dict(
            trace=self.trace,
            phases=self.phases,
            steps=self.steps,
            replacements=self.replacements,
            rejected=self.rejections,
            active=len(bank.centers),
            write_seconds=self.elapsed,
            scoring_seconds=self.scoring,
            tensor_bytes=sum(t.numel() * t.element_size() for t in tensors),
            histogram_edges=HIST_EDGES,
            histograms={k: v.tolist() for k, v in self.hist.items()},
            mean_novelty=self.novelty / self.observations,
            far_mass=self.far_mass,
            effective_mass=self.aggregate_mass,
            per_slot=dict(
                P=bank.variances.tolist(),
                Q=bank.slot_process_noise.tolist(),
                S=None if s is None else s.tolist(),
                cumulative_move_rms=self.cumulative.tolist(),
                **self.last,
            ),
        )


def paired_training(initial, batches, beta, scale, layouts, sample_steps):
    banks, monitors = {}, {}
    for layout in layouts:
        for arm in ARMS:
            key = layout + "/" + arm
            bank = bank_for(arm, len(initial), beta, scale)
            bank.write(initial)
            if len(bank.centers) != len(initial):
                raise ValueError("Protocol requires distinct enrollment vectors")
            banks[key] = bank
            mon = monitors[key] = Monitor(initial)
            mon.sample(bank, initial, "enroll", 0, None, None, None)
    for step, (phase, rows) in enumerate(batches, 1):
        sample = step in sample_steps
        for key, bank in banks.items():
            mon = monitors[key]
            before = scalar_mean_error(bank, rows) if sample else None
            start = perf_counter()
            data = bank.write(
                rows, freeze_layout=key.startswith("frozen/"), diagnostics=True
            )
            mon.elapsed += perf_counter() - start
            mon.record(data, phase, rows.size(1))
            if sample:
                mon.sample(
                    bank,
                    initial,
                    phase,
                    step,
                    before,
                    scalar_mean_error(bank, rows),
                    data,
                )
    return banks, monitors


def image_scores(bank, clean, seed, enrolled=False, conditions=None):
    result = {}
    for j, (kind, (_, _, level)) in enumerate(CONDITIONS.items()):
        if conditions is not None and kind not in conditions:
            continue
        g = rng(seed + j)
        total = damaged = count = restored = missing = added = background = matches = 0
        for offset in range(0, len(clean), 256):
            target = clean[offset : offset + 256]
            cue, mask = corrupt(target, kind, level, g)
            pred = bank.read(cue)
            err = (pred - target).square()
            total += err.sum(dtype=torch.float64).item()
            damaged += err[mask].sum(dtype=torch.float64).item()
            count += int(mask.sum())
            lost = mask & (target >= 0.5) & (cue < 0.5)
            # Count newly added foreground where the cue AND target were background.
            blank = (target < 0.5) & (cue < 0.5)
            missing += int(lost.sum())
            restored += int(((pred >= 0.5) & lost).sum())
            background += int(blank.sum())
            added += int(((pred >= 0.5) & blank).sum())
            if enrolled:
                winners = torch.cdist(pred.double(), clean.double()).argmin(1)
                matches += int(
                    (winners == torch.arange(offset, offset + len(target))).sum()
                )
        result[kind] = dict(
            mse=total / clean.numel(),
            damaged_mse=damaged / count if count else None,
            missing_foreground_recovery=restored / missing if missing else None,
            false_foreground=added / background if background else None,
            enrolled_accuracy=matches / len(clean) if enrolled else None,
            damaged_coordinates=count,
            missing_foreground=missing,
            background=background,
        )
    return result


def finish_images(banks, monitors, initial, held, seed):
    out = {}
    for key, bank in banks.items():
        t = perf_counter()
        seen = image_scores(bank, initial, seed + 100, enrolled=True)
        unseen = image_scores(bank, held, seed + 200) if held is not None else None
        monitors[key].scoring += perf_counter() - t
        out[key] = dict(**monitors[key].result(bank), enrolled=seen, unseen=unseen)
    return out


def images(name, protocol, k, seed, tuning):
    raw = pixel_data(name, True).data
    order = torch.randperm(len(raw), generator=rng(seed))
    initial = image_rows(raw[order[:k]])
    if protocol == "compressed":
        stream = raw[order[k:]].split(256)
        batches = (("full_stream", image_rows(batch)) for batch in stream)
        count = len(stream)
        held = image_rows(pixel_data(name, False).data)
        layouts = ("live", "frozen") if k == 80 else ("live",)
        points = {1, count // 4, count // 2, 3 * count // 4, count}
    else:
        # Rehearse the enrolled collection, then expose it to disjoint new images.
        old = [
            ("rehearsal", initial[torch.randperm(k, generator=rng(seed + e + 1))])
            for e in range(5)
        ]
        new = [
            ("interference", image_rows(raw[ids]))
            for ids in order[k : k + 4096].split(64)
        ]
        batches = old + new
        count = len(batches)
        held, layouts, points = None, ("live", "frozen"), {1, 5, 6, 13, 21, 37, count}
    banks, mons = paired_training(
        initial, batches, tuning["beta"], tuning["initial_scale"], layouts, points
    )
    return dict(
        dataset=name,
        protocol=protocol,
        capacity=k,
        seed=seed,
        steps=count,
        train_patterns=len(raw) if protocol == "compressed" else k + 4096,
        test_patterns=0 if held is None else len(held),
        arms=finish_images(banks, mons, initial, held, seed),
    )


def synthetic(seed, tuning):
    g = rng(seed)
    p = torch.tensor(
        [
            [-3.0, -3.0],
            [-3.0, 3.0],
            [3.0, -3.0],
            [3.0, 3.0],
            [-0.4, 0.0],
            [0.4, 0.0],
            [0.0, 5.0],
            [0.0, -5.0],
        ]
    )
    phases = (
        "separated",
        "overlap",
        "repeated",
        "gradual",
        "abrupt",
        "rare_then_frequent",
        "novel",
    )
    batches = []
    for phase in phases:
        for t in range(16):
            z = torch.randn((32, 2), generator=g)
            if phase == "separated":
                x = p[torch.randint(0, 4, (32,), generator=g)] + 0.2 * z
            elif phase == "overlap":
                x = p[torch.randint(4, 6, (32,), generator=g)] + 0.65 * z
            elif phase == "repeated":
                x = p[3:4].repeat(32, 1)
            elif phase == "gradual":
                x = p[2] + torch.tensor([t / 8.0, t / 16.0]) + 0.2 * z
            elif phase == "abrupt":
                x = p[2] + torch.tensor([-2.0, 3.0]) + 0.2 * z
            elif phase == "rare_then_frequent":
                x = p[7 if t == 0 else 6] + 0.15 * z
            else:
                x = 12 + 0.2 * z
            batches.append((phase, x))
    points = {i for i in range(1, len(batches) + 1) if i % 4 == 0 or i % 16 == 1}
    banks, mons = paired_training(
        p, batches, tuning["beta"], tuning["initial_scale"], ("live", "frozen"), points
    )
    cue = p + 0.4 * torch.randn(p.shape, generator=g)
    return dict(
        seed=seed,
        protocol="synthetic",
        anchors=p.tolist(),
        arms={
            key: dict(
                **mons[key].result(b),
                clean_mse=scalar_mean_error(b, p),
                corrupted_mse=float((b.read(cue) - p).square().mean()),
                corrupted_accuracy=identity_rate(b.read(cue), p),
                rare_final_mse=scalar_mean_error(b, p[7:8]),
            )
            for key, b in banks.items()
        },
    )


def neural(seed, tuning):
    data = pixel_data("mnist", True)
    order = torch.randperm(len(data), generator=rng(seed))[:2048]
    x, y = image_rows(data.data[order]).reshape(-1, 1, 28, 28), data.targets[order]
    torch.manual_seed(seed)
    model = DigitModel("classification", 32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    with torch.no_grad():
        initial = model.encoder(x[:80]).detach()
    drift = []

    def stream():
        # All observers consume the very same pre-backpropagation minibatch.
        for epoch in range(3):
            for ids in torch.randperm(len(x), generator=rng(seed + epoch + 1)).split(
                64
            ):
                h = model.encoder(x[ids])
                yield "encoder_epoch_" + str(epoch + 1), h.detach()
                optimizer.zero_grad()
                torch.nn.functional.cross_entropy(model.head(h), y[ids]).backward()
                optimizer.step()
                with torch.no_grad():
                    drift.append(
                        float((model.encoder(x[ids]) - h.detach()).square().mean())
                    )

    banks, mons = paired_training(
        initial,
        stream(),
        tuning["beta"],
        tuning["initial_scale"],
        ("live", "frozen"),
        {1, 16, 32, 48, 64, 80, 96},
    )
    test = pixel_data("mnist", False)
    with torch.no_grad():
        h = torch.cat(
            [
                model.encoder(b.reshape(-1, 1, 28, 28))
                for b in image_rows(test.data[:1024]).split(128)
            ]
        )
        current = model.encoder(x[:80])
        cue = h.masked_fill(torch.rand(h.shape, generator=rng(seed + 5)) < 0.35, 0)
        metrics = {}
        for key, bank in banks.items():
            pred = bank.read(cue)
            metrics[key] = dict(
                **mons[key].result(bank),
                current_anchor_mse=scalar_mean_error(bank, current),
                current_anchor_accuracy=identity_rate(bank.read(current), current),
                clean_mse=scalar_mean_error(bank, h),
                corrupted_mse=float((pred - h).square().mean()),
                corrupted_task_accuracy=float(
                    (model.head(pred).argmax(1) == test.targets[: len(h)])
                    .float()
                    .mean()
                ),
            )
        bypass = float(
            (model.head(cue).argmax(1) == test.targets[: len(h)]).float().mean()
        )
    return dict(
        protocol="neural",
        seed=seed,
        encoder_drift_by_step=drift,
        bypass_corrupted_accuracy=bypass,
        arms=metrics,
    )


def interference_probe(seed, tuning):
    """The strongest compatible share for the distant cue is at most 0.001."""
    axis = torch.randn(8, generator=rng(seed), dtype=torch.float64)
    initial = torch.stack((-axis, axis))
    s = tuning["initial_scale"] * axis.square().mean()
    offset = axis / axis.norm() * math.sqrt(2 * len(axis) * s * math.log(1000))
    out = {}
    for name in ARMS:
        out[name] = {}
        for kind, x, repeats in (
            ("near_one", axis + 0.05 * offset, 1),
            ("distant_one", axis + offset, 1),
            ("distant_128", axis + offset, 128),
        ):
            bank = bank_for(name, 2, tuning["beta"], tuning["initial_scale"])
            bank.write(initial)
            row = bank.write(x.repeat(repeats, 1), freeze_layout=True, diagnostics=True)
            out[name][kind] = dict(
                max_slot_mass=float(row["mass"].max()),
                max_move_rms=float(row["movement"].max() / math.sqrt(len(axis))),
                novelty=float(row["novelty"].mean()),
                accepted=row["accepted"],
                old_recall_mse=scalar_mean_error(bank, initial),
                incoming_recall_mse=scalar_mean_error(bank, x[None]),
            )
    return dict(protocol="probe", seed=seed, measurements=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "compatibility")
    parser.add_argument(
        "--run",
        nargs="+",
        choices=("tune", "probe", "synthetic", "enrolled", "compressed", "neural"),
        default=["tune", "probe", "synthetic", "enrolled", "compressed", "neural"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("mnist", "fashion"),
        default=["mnist", "fashion"],
    )
    parser.add_argument("--capacities", nargs="+", type=int, default=[80, 32])
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tune_path = args.out / "validation.json"
    if "tune" in args.run:
        save(tune_path, calibration())
    tuning = json.loads(tune_path.read_text())
    for protocol in args.run:
        if protocol == "tune":
            continue
        for seed in args.seeds:
            for name in args.datasets if protocol == "compressed" else ["mnist"]:
                for k in args.capacities if protocol == "compressed" else [80]:
                    tag = {"synthetic": "synthetic_k8", "probe": "probe_k2"}.get(
                        protocol, f"{protocol}_{name}_k{k}"
                    )
                    path = args.out / f"{tag}_seed{seed}.json"
                    print(f"Running {path.name}", flush=True)
                    start = perf_counter()
                    if protocol == "probe":
                        result = interference_probe(seed, tuning)
                    elif protocol == "synthetic":
                        result = synthetic(seed, tuning)
                    elif protocol == "neural":
                        result = neural(seed, tuning)
                    else:
                        result = images(name, protocol, k, seed, tuning)
                    result.update(
                        write_beta=tuning["beta"],
                        initial_scale=tuning["initial_scale"],
                        elapsed_seconds=perf_counter() - start,
                        torch_version=str(torch.__version__),
                    )
                    save(path, result)
                    print(
                        f"Saved {path.name} in {result['elapsed_seconds']:.1f}s",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
