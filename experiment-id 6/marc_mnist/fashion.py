"""Fashion-MNIST data for the Experiment 6 autoencoder and memory readouts."""
from torchvision.datasets import FashionMNIST as TorchvisionFashionMNIST

from benchmarks.mnist_baseline import load_mnist_tensors
from mnist_reconstruction.data import ReconstructionDataset


class FashionMNIST(TorchvisionFashionMNIST):
    # Use the official HTTPS mirrors and torchvision's archive checksums and cache.
    mirrors = [
        "https://fashion-mnist.s3.eu-central-1.amazonaws.com/",
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    ]


def load_fashion_mnist(data_dir):
    train = load_mnist_tensors(data_dir, train=True, dataset_type=FashionMNIST)
    test = load_mnist_tensors(data_dir, train=False, dataset_type=FashionMNIST)
    return (*train, *test)


FASHION_MNIST = ReconstructionDataset(
    "Fashion-MNIST", load_fashion_mnist, 0.2860, 0.3530, tuple(FashionMNIST.classes)
)
