
"""Fashion-MNIST dataset utilities for Experiment 4."""

from pathlib import Path

import torch
import torchvision

# Reuse the existing MNIST architecture and general utilities.
from benchmarks.mnist_baseline import (
    MnistEncoder,
    MnistNet,
    ClassifierHead,
    build_baseline_net,
    configure_threads,
    encode,
    make_splits,
    make_corrupted_test_set,
    resolve_device,
)


def load_fashion_mnist_tensors(
    data_dir: str | Path,
    *,
    train: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load Fashion-MNIST as float images [N, 1, 28, 28] and integer labels."""

    dataset = torchvision.datasets.FashionMNIST(
        root=str(data_dir),
        train=train,
        download=True,
    )

    images = dataset.data.float().div(255.0).unsqueeze(1)
    labels = dataset.targets.long()

    return images, labels


def load_fashion_mnist(
    data_dir: str | Path,
) -> tuple[torch.Tensor, ...]:
    """Return train images/labels and test images/labels."""

    train_images, train_labels = load_fashion_mnist_tensors(
        data_dir, train=True
    )
    test_images, test_labels = load_fashion_mnist_tensors(
        data_dir, train=False
    )

    return train_images, train_labels, test_images, test_labels
