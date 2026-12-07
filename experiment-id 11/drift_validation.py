"""Select innovation settings using only MNIST training vectors and synthetic training streams."""

from itertools import product
from statistics import mean

import torch

from compatibility_study import (
    HERE,
    corrupt,
    identity_rate,
    image_rows,
    pixel_data,
    rng,
    save,
)
from hopfield_writes import bank_for
from hopfieldpc.gass.compatibility import DEFAULT_INITIAL_SCALE, DEFAULT_WRITE_BETA


def make_bank(arm, k, settings, *, consensus=None):
    return bank_for(
        arm,
        k,
        DEFAULT_WRITE_BETA,
        DEFAULT_INITIAL_SCALE,
        drift=settings,
        consensus=consensus,
    )


def validation():
    raw = pixel_data("mnist", True).data
    candidates = []
    for rate, lower, upper in product((0.05, 0.2), (0.0, 0.001), (0.01, 0.1, 1.0)):
        settings = dict(rate=rate, lower=lower, upper=upper)
        observations = []
        for seed in (101, 102, 103):
            ids = torch.randperm(len(raw), generator=rng(seed))[:720]
            initial, stream, held = image_rows(raw[ids]).split((80, 512, 128))
            b = make_bank("bounded", 80, settings)
            b.write(initial)
            for batch in stream.split(64):
                b.write(batch)
            old, _ = corrupt(initial, "occlusion", 0.4, rng(seed + 10))
            cue, _ = corrupt(held, "occlusion", 0.4, rng(seed + 11))
            retained = 1 - identity_rate(b.read(old), initial)
            unseen = float((b.read(cue) - held).square().mean() / held.var())
            # Two indistinguishable histories. Balance tracking the displaced source
            # with preserving it if the observations were unrelated arrivals.
            gen = rng(seed + 1000)
            anchors = torch.randn(6, 8, generator=gen)
            direction = torch.randn(8, generator=gen)
            drift = make_bank("bounded", 6, settings)
            drift.write(anchors)
            for step in range(1, 17):
                dest = anchors[0] + direction * (step / 16)
                drift.write(
                    dest + 0.05 * torch.randn(8, 8, generator=gen), freeze_layout=True
                )
            scale = direction.square().mean()
            tracking = float((drift.centers[0] - dest).square().mean() / scale)
            disturbance = float((drift.centers[0] - anchors[0]).square().mean() / scale)
            observations.append(
                dict(
                    seed=seed,
                    old_miss=retained,
                    unseen_nmse=unseen,
                    tracking=tracking,
                    disturbance=disturbance,
                    score=(retained + unseen + tracking + disturbance) / 4,
                )
            )
        candidates.append(
            dict(
                settings=settings,
                seeds=observations,
                score=mean(x["score"] for x in observations),
            )
        )
    best = min(candidates, key=lambda c: c["score"])
    return dict(selected=best["settings"], candidates=candidates)


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = validation()
    save(HERE / "results" / "adaptive_drift" / "validation.json", data)
    print(data["selected"], flush=True)
