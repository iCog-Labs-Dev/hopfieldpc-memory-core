"""Check dataset selection across the launchers, UI and headless comparison."""
import runpy
import sys
from dataclasses import replace
from pathlib import Path

import torch

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))
from marc_mnist import cli
from marc_mnist.fashion import FASHION_MNIST, FashionMNIST
from marc_mnist.ui import GASSComparisonUI
from mnist_reconstruction.data import MNIST
from gass_mnist_benchmark import _variants


def test_fashion_and_digit_launchers_select_their_own_dataset(monkeypatch):
    selected = []
    monkeypatch.setattr(cli, "run_comparison", lambda args, **kwargs: selected.append(args.dataset))
    for prefix in ("fashion", "mnist"):
        script = EXPERIMENT / f"{prefix}_autoencoder_ui_gass_proof.py"
        for options in ([], ["--benchmark"]):
            monkeypatch.setattr(sys, "argv", [str(script), *options])
            runpy.run_path(str(script), run_name="__main__")
    assert selected == [FASHION_MNIST, FASHION_MNIST, MNIST, MNIST]


def test_fashion_splits_reference_and_normalization(tmp_path, monkeypatch):
    calls = []

    def fake_split(self, *, root, train, download):
        calls.append((root, train, download))
        count = 40 if train else 12
        self.data = torch.full((count, 28, 28), 64 if train else 128, dtype=torch.uint8)
        self.targets = torch.arange(count) % 10

    monkeypatch.setattr(FashionMNIST, "__init__", fake_split)
    args = cli.parse_args(["--data-dir", str(tmp_path), "--initial-memories", "2", "--window-size", "8"],
                          dataset=FASHION_MNIST)
    ui = GASSComparisonUI.__new__(GASSComparisonUI)
    ui.args, ui.settings = args, args.gass
    cfg = ui.config_factory(quick=True, memory_overrides={})
    cfg = replace(cfg, data_dir=str(tmp_path))
    train, test, reference = ui.load_images(cfg)
    assert calls == [(str(tmp_path), True, True), (str(tmp_path), False, True)]
    assert (len(train), len(test), len(reference)) == (40, 12, 8)
    torch.testing.assert_close(reference, torch.full_like(reference, 64 / 255))
    torch.testing.assert_close(test, torch.full_like(test, 128 / 255))
    for name in ui.variant_names:
        model = ui.create_variant(name, cfg, torch.device("cpu"))
        assert model.net.dataset is FASHION_MNIST
        torch.testing.assert_close(model.encode(test[:2]), model.net.encoder((test[:2] - 0.2860) / 0.3530))
    _, arms, _ = _variants(args, cfg, seed=0, device=torch.device("cpu"))
    assert all(arm.net.dataset is FASHION_MNIST for arm in arms.values())
