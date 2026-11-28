"""Datasets accepted by the shared 28×28 grayscale reconstruction comparison."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from torch import Tensor

from benchmarks.mnist_baseline import MNIST_MEAN, MNIST_STD, load_mnist


@dataclass(frozen=True)
class ReconstructionDataset:
    name: str
    load: Callable[[str | Path], tuple[Tensor, ...]]
    mean: float
    std: float
    classes: tuple[str, ...]


MNIST = ReconstructionDataset("MNIST", load_mnist, MNIST_MEAN, MNIST_STD, tuple(map(str, range(10))))
