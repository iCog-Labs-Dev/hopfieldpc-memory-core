"""One-pass blind recall of 80 enrolled MNIST vectors against the official JKU layer."""

import json
from importlib.metadata import distribution

import torch
from hflayers import Hopfield
from standalone_pixel_recall import CONDITIONS, HERE, ROOT, corrupt, rng
from torch.nn import functional as F

from benchmarks.mnist_baseline import load_mnist_tensors
from hopfieldpc.gass import HopfieldGASS


def jku(keys, queries, values, beta):
    layer = (
        Hopfield(
            stored_pattern_as_static=True,
            state_pattern_as_static=True,
            pattern_projection_as_static=True,
            normalize_stored_pattern=False,
            normalize_state_pattern=False,
            normalize_pattern_projection=False,
            normalize_stored_pattern_affine=False,
            normalize_state_pattern_affine=False,
            normalize_pattern_projection_affine=False,
            disable_out_projection=True,
            update_steps_max=0,
            scaling=beta,
        )
        .double()
        .eval()
    )
    padded = F.pad(values, (0, keys.size(1) - values.size(1)))
    return layer((keys[None], queries[None], padded[None]))[0, :, : values.size(1)]


def plot_enrolled_four(panels, image_id, dest):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(len(panels), 4, figsize=(7, 8))
    for row, (kind, images) in enumerate(panels.items()):
        for col, values in enumerate(images):
            ax = axes[row, col]
            ax.imshow(
                values.reshape(28, 28),
                cmap="gray",
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(
                    ("Enrolled target", "Cue", "JKU cosine", "Hopfield GASS")[col]
                )
            if col == 0:
                ax.set_ylabel(kind.replace("_", " "))
    fig.suptitle(
        f"One-pass recall · enrolled MNIST training digit 4 (index {image_id})"
    )
    fig.tight_layout()
    fig.savefig(dest, dpi=135)
    plt.close(fig)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    images, labels = load_mnist_tensors(ROOT / "data", train=True)
    package = distribution("hopfield-layers")
    report = {
        "capacity": 80,
        "external": json.loads(package.read_text("direct_url.json") or "{}"),
        "seeds": {},
    }
    dest = HERE / "results" / "jku_associative_recall.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    for seed in (42, 43, 44):
        ids = torch.randperm(len(images), generator=rng(seed))[:80]
        patterns = images[ids].flatten(1)
        bank = HopfieldGASS(80)
        bank.write(patterns)
        order = torch.randperm(len(patterns), generator=rng(seed + 21))
        target = patterns[order]
        preview = int((labels[ids[order]] == 4).nonzero()[0]) if seed == 42 else None
        panels = {}
        results = {}
        for index, (kind, (_, _, level)) in enumerate(CONDITIONS.items()):
            # Each reader receives the same cue. Targets, masks and identities are scoring data.
            cue, mask = corrupt(target, kind, level, rng(seed + 201 + index))
            q, keys, beta = bank._addresses(cue.double())
            recalled = bank.read(cue.double())
            matched = jku(keys, q, patterns.double(), beta)
            original = jku(
                F.normalize(patterns.double()),
                F.normalize(cue.double()),
                patterns.double(),
                20.0,
            )
            if preview is not None:
                panels[kind] = [v[preview] for v in (target, cue, original, recalled)]
            row = {"matched_jku_max_abs_error": (matched - recalled).abs().max().item()}
            for name, output in (
                ("hopfield_gass", recalled),
                ("jku_cosine_beta20", original),
            ):
                winners = torch.cdist(output, patterns.double()).argmin(1)
                error = (output - target).square()
                row[name] = {
                    "correct_pattern": int((winners == order).sum()),
                    "whole_mse": error.mean().item(),
                    "damaged_mse": error[mask].mean().item() if mask.any() else None,
                }
            results[kind] = row
        report["seeds"][seed] = results
        if preview is not None:
            plot_enrolled_four(
                panels, int(ids[order[preview]]), dest.with_suffix(".png")
            )
    dest.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(dest)


if __name__ == "__main__":
    main()
