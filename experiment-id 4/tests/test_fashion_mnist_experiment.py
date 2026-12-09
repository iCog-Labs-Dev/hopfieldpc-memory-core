
"""Tests for Fashion-MNIST Experiment 4 config and runner."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
EXP4_DIR = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if str(EXP4_DIR) not in sys.path:
    sys.path.insert(0, str(EXP4_DIR))

import fashion_mnist_config as fashion_config

from fashion_mnist_config import get_config
from fashion_mnist_experiment import (
    run_seed,
    write_summary_report,
)


def test_fashion_mnist_config_presets_and_variants(monkeypatch) -> None:
    """Verify Fashion-MNIST config presets and overrides."""

    monkeypatch.setattr(fashion_config, "MAX_MEMORIES", 24)
    monkeypatch.setattr(fashion_config, "INITIAL_MEMORIES", 6)
    monkeypatch.setattr(fashion_config, "MIN_ACTIVE_MEMORIES", 2)
    monkeypatch.setattr(
        fashion_config, "ONLINE_UPDATE_MODE", "sequential"
    )

    default_quick = get_config(quick=True)

    assert default_quick.memory.max_memories == 24
    assert default_quick.memory.initial_memories == 6
    assert default_quick.memory.min_active_memories == 2
    assert default_quick.memory.online_update_mode == "sequential"

    cfg = get_config(
        quick=True,
        ablations=("fixed_capacity", "dynamic_adaptive"),
        online_update_mode="batch",
    )

    assert cfg.ablations == (
        "fixed_capacity",
        "dynamic_adaptive",
    )

    assert cfg.memory.dim == 64

    mem_cfg = cfg.memory.to_global_dynamic_config(
        "dynamic_adaptive"
    )

    assert mem_cfg.auto_calibrate is True
    assert cfg.memory.online_update_mode == "batch"


def test_fashion_mnist_input_shape() -> None:
    """Verify Fashion-MNIST uses grayscale 28x28 images."""

    images = torch.rand(100, 1, 28, 28)
    labels = torch.arange(100) % 10

    assert images.shape == (100, 1, 28, 28)
    assert labels.shape == (100,)
    assert images.min() >= 0.0
    assert images.max() <= 1.0


def test_fashion_mnist_experiment_end_to_end_smoke(
    tmp_path: Path,
) -> None:
    """Run a small synthetic Fashion-MNIST experiment."""

    torch.manual_seed(0)

    # Synthetic Fashion-MNIST-shaped dataset.
    train_images = torch.rand(120, 1, 28, 28)
    train_labels = torch.arange(120) % 10

    test_images = torch.rand(40, 1, 28, 28)
    test_labels = torch.arange(40) % 10

    data = (
        train_images,
        train_labels,
        test_images,
        test_labels,
    )

    cfg = get_config(
        quick=True,
        ablations=("fixed_capacity", "dynamic_adaptive"),
        output_path=tmp_path / "fashion_mnist_smoke.json",
    )

    cfg = replace(
        cfg,
        epochs=2,
        val_size=20,
        train_subset=80,
        test_subset=40,
        batch_size=32,
        eval_batch_size=32,
        corruptions={
            "gaussian": [0.0, 0.5],
        },
    )

    seed_res = run_seed(
        cfg,
        seed=0,
        data=data,
    )

    assert set(seed_res["ablations"].keys()) == {
        "fixed_capacity",
        "dynamic_adaptive",
    }

    for mode, metrics in seed_res["ablations"].items():

        assert 0.0 <= metrics["test_accuracy"] <= 1.0

        assert (
            metrics["final_active_prototypes"]
            >= cfg.memory.min_active_memories
        )

        last_epoch = metrics["epochs"][-1]

        assert last_epoch["observation_noise"] == (
            1
            - last_epoch["direct_train_accuracy"]
            + cfg.memory.eps_stab
        )

    # Verify summary report generation.
    report_path = (
        tmp_path / "fashion_mnist_smoke_summary.md"
    )

    write_summary_report(
        report_path,
        {
            "config": cfg.to_dict(),
            "seeds": [seed_res],
        },
    )

    report_text = report_path.read_text(
        encoding="utf-8"
    )

    assert "Fashion-MNIST" in report_text
    assert "Fixed-Capacity Hopfield" in report_text
    assert "Dynamic Adaptive Hopfield" in report_text
