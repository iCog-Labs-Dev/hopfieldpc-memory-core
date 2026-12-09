
"""KMNIST dataset utilities and baseline model for Experiment 4."""

from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

# Reuse the existing MNIST architecture and general utilities.
# The original MNIST encoder and builder remain unchanged.
from benchmarks.mnist_baseline import (
    MnistEncoder,
    MnistNet,
    ClassifierHead,
    configure_threads,
    encode,
    make_splits,
    make_corrupted_test_set,
    resolve_device,
)


# KMNIST statistics calculated from the training images.
KMNIST_MEAN = 0.191762
KMNIST_STD = 0.348343


class KmnistEncoder(MnistEncoder):
    """CNN encoder using KMNIST-specific input normalization."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Normalize using KMNIST statistics, not MNIST statistics.
        x = (images - KMNIST_MEAN) / KMNIST_STD

        # Reuse the same CNN architecture as the MNIST encoder.
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.fc1(self.flatten(x)))

        return self.fc2(x)


def build_kmnist_baseline_net(
    seed: int,
    *,
    c1: int = 32,
    c2: int = 64,
    hidden: int = 128,
    embed_dim: int = 64,
) -> MnistNet:
    """Build the baseline network using the KMNIST encoder."""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)

        encoder = KmnistEncoder(
            c1=c1,
            c2=c2,
            hidden=hidden,
            embed_dim=embed_dim,
        )

        head = ClassifierHead(embed_dim=embed_dim)

    return MnistNet(
        encoder,
        torch.nn.Identity(),
        head,
    )


def load_kmnist_tensors(
    data_dir: str | Path,
    *,
    train: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load KMNIST as float images [N, 1, 28, 28] and integer labels."""

    split = "train" if train else "test"

    dataset = load_dataset(
        "tanganke/kmnist",
        split=split,
        cache_dir=str(data_dir),
    )

    images = np.stack([
        np.asarray(image.convert("L"))
        for image in dataset["image"]
    ])

    labels = np.asarray(dataset["label"])

    # Convert images to float tensors in the [0, 1] range.
    images = torch.from_numpy(images.copy()).float().div(255.0)
    images = images.unsqueeze(1)

    # Convert labels to integer tensors.
    labels = torch.from_numpy(labels.copy()).long()

    return images, labels


def load_kmnist(
    data_dir: str | Path,
) -> tuple[torch.Tensor, ...]:
    """Return train images/labels and test images/labels."""

    train_images, train_labels = load_kmnist_tensors(
        data_dir,
        train=True,
    )

    test_images, test_labels = load_kmnist_tensors(
        data_dir,
        train=False,
    )

    return train_images, train_labels, test_images, test_labels
