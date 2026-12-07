"""Controlled drift, accumulation and detached neural observer protocols."""

import math
from time import perf_counter

import torch

from compatibility_study import (
    DigitModel,
    identity_rate,
    image_rows,
    pixel_data,
    rng,
    scalar_mean_error,
)
from drift_audit import observers
from drift_validation import make_bank
from hopfield_writes import DRIFT_ARMS


SCENARIOS = (
    "stationary",
    "gradual",
    "abrupt",
    "isolated",
    "persistent",
    "identical",
    "rare",
)


def synthetic_stream(seed, scenario):
    g = rng(seed)
    angle = 2 * math.pi * float(torch.rand((), generator=g))
    rot = torch.tensor(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=torch.float64,
    )
    anchors = (
        torch.tensor(
            [
                [2.0, 0.0],
                [0.0, 2.0],
                [-2.0, 0.0],
                [0.0, -2.0],
                [-2.0, -2.0],
                [2.0, 2.0],
            ],
            dtype=torch.float64,
        )
        @ rot
    )
    offset = torch.tensor([2.4, -0.6], dtype=torch.float64) @ rot
    rows = []
    for i in range(24):
        # Common random numbers make abrupt drift and persistent distractors
        # exactly indistinguishable to the bank, including the stationary lead-in.
        noise = 0.08 * torch.randn((16, 2), generator=g, dtype=anchors.dtype)
        mix = torch.randint(len(anchors), (16,), generator=g)
        target = anchors[0]
        if i < 4 or scenario == "stationary":
            x = anchors[mix] + noise
        elif scenario == "gradual":
            target = anchors[0] + offset * (i - 3) / 20
            x = target + noise
        elif scenario in ("abrupt", "persistent"):
            x = anchors[0] + offset + noise
            if scenario == "abrupt":
                target = anchors[0] + offset
        elif scenario == "isolated":
            x = anchors[mix] + noise
            if i == 4:
                x[0] = anchors[0] + offset
        elif scenario == "identical":
            x = (anchors[0] + offset).expand(16, -1)
        else:
            x = anchors[-1 if i == 4 else 1] + noise
        rows.append((x, target))
    return anchors, rows


def synthetic(seed, settings):
    cases = {}
    for scenario in SCENARIOS:
        anchors, stream = synthetic_stream(seed, scenario)
        cue = anchors + 0.18 * torch.randn(anchors.shape, generator=rng(seed + 60))
        banks = observers(anchors, settings, cue)
        for obs in banks.values():
            obs.snapshot("enrollment", anchors[0])
        for step, (x, target) in enumerate(stream, 1):
            for obs in banks.values():
                obs.write(x, scenario, sample=True, target=target)
        cases[scenario] = {
            key: obs.result({"clean": anchors, "noisy": cue})
            for key, obs in banks.items()
        }
    return dict(protocol="synthetic", seed=seed, capacity=len(anchors), scenarios=cases)


def batch_probe(seed, settings):
    axis = torch.randn(8, generator=rng(seed), dtype=torch.float64)
    anchors = torch.stack((-axis, axis))
    s = 0.25 * axis.square().mean()
    x = axis + axis / axis.norm() * math.sqrt(2 * len(axis) * s * math.log(1000))
    results = []
    for size in (1, 8, 32, 128, 256):
        for layout in ("live", "frozen"):
            for arm in DRIFT_ARMS:
                for schedule in ("together", "individual"):
                    bank = make_bank(arm, 2, settings)
                    bank.write(anchors)
                    nsteps = size if schedule == "individual" else 1
                    obs = x.repeat(size // nsteps, 1)
                    peak_q = mass = 0.0
                    swaps = 0
                    for _ in range(nsteps):
                        d = bank.write(
                            obs, freeze_layout=layout == "frozen", diagnostics=True
                        )
                        peak_q = max(peak_q, float(bank.slot_process_noise.max()))
                        mass += float(d["mass"].sum())
                        swaps += int(d["replaced"] is not None)
                    results.append(
                        dict(
                            size=size,
                            layout=layout,
                            arm=arm,
                            schedule=schedule,
                            swaps=swaps,
                            strongest_displacement=float(
                                (bank.centers - anchors).square().mean(1).sqrt().max()
                            ),
                            maximum_q=peak_q,
                            final_q=bank.slot_process_noise.tolist(),
                            effective_mass=mass,
                            final_gain=d["gain"].tolist(),
                            final_mass=d["mass"].tolist(),
                        )
                    )
    return dict(protocol="batch", seed=seed, measurements=results)


def neural(seed, settings, **observer_settings):
    data = pixel_data("mnist", True)
    order = torch.randperm(len(data), generator=rng(seed))[:2048]
    x = image_rows(data.data[order]).reshape(-1, 1, 28, 28)
    y = data.targets[order]
    test = pixel_data("mnist", False)
    test_x = image_rows(test.data[:1024]).reshape(-1, 1, 28, 28)
    test_y = test.targets[:1024]
    tasks = {}
    for task in ("classification", "autoencoder"):
        torch.manual_seed(seed)
        model = DigitModel(task, 32)
        optim = torch.optim.Adam(model.parameters(), lr=0.001)
        with torch.no_grad():
            initial = model.encoder(x[:80])
        probe = initial + 0.15 * initial.std() * torch.randn(
            initial.shape, generator=rng(913)
        )
        banks = observers(initial, settings, probe, **observer_settings)
        for obs in banks.values():
            obs.snapshot("enrollment")
        drift = []
        step = 0
        for epoch in range(3):
            for ids in torch.randperm(len(x), generator=rng(seed + epoch + 1)).split(
                64
            ):
                step += 1
                h = model.encoder(x[ids])
                for obs in banks.values():
                    obs.write(
                        h.detach(),
                        f"epoch_{epoch + 1}",
                        sample=step in (1, 16, 32, 48, 64, 80, 96),
                    )
                optim.zero_grad()
                output = model.head(h)
                if task == "classification":
                    # Match the original encoder study's fused reduction.
                    loss = torch.nn.functional.cross_entropy(output, y[ids])
                else:
                    loss = (output - x[ids]).square().mean()
                loss.backward()
                optim.step()
                with torch.no_grad():
                    drift.append(
                        float((model.encoder(x[ids]) - h.detach()).square().mean())
                    )
        with torch.no_grad():
            h = torch.cat([model.encoder(b) for b in test_x.split(128)])
            current = model.encoder(x[:80])
            damaged = h.masked_fill(
                torch.rand(h.shape, generator=rng(seed + 5)) < 0.35, 0.0
            )

            def downstream(hidden):
                output = model.head(hidden)
                if task == "classification":
                    return float((output.argmax(1) == test_y).float().mean())
                return float((output - test_x).square().mean())

            arms = {}
            for key, obs in banks.items():
                t = perf_counter()
                pred_clean = obs.bank.read(h)
                pred_damaged = obs.bank.read(damaged)
                extra = dict(
                    clean_task=downstream(pred_clean),
                    damaged_task=downstream(pred_damaged),
                    clean_hidden_mse=float((pred_clean - h).square().mean()),
                    damaged_hidden_mse=float((pred_damaged - h).square().mean()),
                    current_anchor_mse=scalar_mean_error(obs.bank, current),
                    current_anchor_id=identity_rate(obs.bank.read(current), current),
                )
                obs.scoring += perf_counter() - t
                arms[key] = dict(
                    **obs.result({"clean": initial, "noisy": probe}), **extra
                )
            tasks[task] = dict(
                bypass_clean=downstream(h),
                bypass_damaged=downstream(damaged),
                bypass_damaged_hidden_mse=float((damaged - h).square().mean()),
                encoder_drift=drift,
                arms=arms,
            )
    return dict(
        protocol="neural",
        seed=seed,
        capacity=80,
        train_patterns=2048,
        test_patterns=1024,
        tasks=tasks,
    )
