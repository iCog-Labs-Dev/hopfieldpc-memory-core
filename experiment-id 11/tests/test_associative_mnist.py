import sys
from pathlib import Path

import pytest
import torch
from torchvision.datasets import MNIST

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from standalone_pixel_recall import CONDITIONS, ROOT, corrupt, rng

from hopfieldpc.gass import HopfieldGASS


def test_cached_mnist_clean_and_blind_occluded_enrollment():
    try:
        data = MNIST(ROOT / "data", train=True, download=False)
    except RuntimeError as exc:
        if "not found" in str(exc).lower():
            pytest.skip("MNIST is not cached")
        raise
    ids = torch.randperm(len(data), generator=rng(42))[:80]
    x = data.data[ids].flatten(1).float().div(255)
    bank = HopfieldGASS(80)
    for part in x.split(8):
        bank.write(part)
    for index, (kind, (_, _, severity)) in enumerate(CONDITIONS.items()):
        cue, region = corrupt(x, kind, severity, rng(243 + index))
        result = bank.read(cue)
        winners = torch.cdist(result, x).argmin(1)
        assert (winners == torch.arange(80)).sum() >= 75
        if kind == "occlusion":
            ink = (x >= 0.5) & region
            assert (result[ink] >= 0.5).double().mean() > 0.9
            assert (result[region] - x[region]).square().mean() < 0.02
