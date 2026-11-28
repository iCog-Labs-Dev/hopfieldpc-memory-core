"""Launch the Experiment 6 GASS reconstruction UI or benchmark on Fashion-MNIST."""
from marc_mnist.cli import main
from marc_mnist.fashion import FASHION_MNIST


if __name__ == "__main__":
    main(dataset=FASHION_MNIST)
