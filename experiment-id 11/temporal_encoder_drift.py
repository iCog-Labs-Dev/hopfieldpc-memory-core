"""External paired-input encoder diagnostic. This program instantiates no memory."""

import argparse
from statistics import mean

import torch

from compatibility_study import HERE, DigitModel, image_rows, pixel_data, rng
from drift_study import archive

BASE = HERE / "results" / "temporal_consensus"
WINDOWS = (1, 2, 4, 8, 16)
SEEDS = (42, 43, 44)


def coherence(delta, weights):
    delta = delta.double()
    w = weights.double() / weights.double().sum()
    b = w @ delta
    total = float(w @ delta.square().mean(1))
    error = float(w @ (delta - b).square().mean(1))
    power = float(b.square().mean())
    return dict(
        mean=b.tolist(),
        energy=total,
        unexplained_energy=error,
        C=power / total if total else None,
        U=error / total if total else None,
    )


def measures(start, end, anchors):
    region = torch.cdist(start.double(), anchors.double()).argmin(1)
    counts = region.bincount(minlength=len(anchors))
    change = end.double() - start.double()
    return dict(
        regions=int((counts > 0).sum()),
        samples=coherence(change, torch.ones(len(start))),
        equal_regions=coherence(change, 1 / counts[region].double()),
    )


def run(seed):
    raw = pixel_data("mnist", True)
    ids = torch.randperm(len(raw), generator=rng(seed))
    x = image_rows(raw.data[ids[:2048]]).reshape(-1, 1, 28, 28)
    y = raw.targets[ids[:2048]]
    panel = image_rows(raw.data[ids[2048:2304]]).reshape(-1, 1, 28, 28)
    tasks = {}
    for task in ("classification", "autoencoder"):
        torch.manual_seed(seed)
        model = DigitModel(task, 32)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        with torch.no_grad():
            samples = [model.encoder(panel)]
            anchors = [model.encoder(x[:80])]
        records = []
        step = 0
        for epoch in range(3):
            for batch in torch.randperm(len(x), generator=rng(seed + epoch + 1)).split(
                64
            ):
                h = model.encoder(x[batch])
                opt.zero_grad()
                output = model.head(h)
                loss = (
                    torch.nn.functional.cross_entropy(output, y[batch])
                    if task == "classification"
                    else (output - x[batch]).square().mean()
                )
                loss.backward()
                opt.step()
                with torch.no_grad():
                    changed = model.encoder(x[batch])
                    records.append(
                        dict(
                            step=step + 1,
                            epoch=epoch + 1,
                            **measures(h.detach(), changed, anchors[-1]),
                        )
                    )
                    samples.append(model.encoder(panel))
                    anchors.append(model.encoder(x[:80]))
                step += 1
        intervals = {
            str(w): [
                dict(
                    start=t + 1,
                    end=t + w,
                    **measures(samples[t], samples[t + w], anchors[t]),
                )
                for t in range(0, step - w + 1, w)
            ]
            for w in WINDOWS
        }
        tasks[task] = dict(steps=records, intervals=intervals)
    return dict(seed=seed, panel_size=len(panel), tasks=tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    torch.set_num_threads(2)
    for seed in p.parse_args().seeds:
        data = run(seed)
        archive(BASE / f"geometry_{seed}.json.gz", data)
        for task, t in data["tasks"].items():
            for epoch in (1, 2, 3):
                rows = [r for r in t["steps"] if r["epoch"] == epoch]
                print(
                    seed,
                    task,
                    epoch,
                    *[
                        round(mean(r[k]["C"] for r in rows if r[k]["C"] is not None), 4)
                        for k in ("samples", "equal_regions")
                    ],
                    flush=True,
                )
