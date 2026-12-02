"""Launch the Experiment 7 Fashion-MNIST autoencoder with selectable GASS retrieval."""
from matrix_ui import main
from marc_mnist.fashion import FASHION_MNIST


if __name__ == "__main__":
    main(dataset=FASHION_MNIST)
