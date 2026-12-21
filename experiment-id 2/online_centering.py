"""Train independent EMA banks for each cosine center and retrieval sharpness."""

from pathlib import Path
from typing import ClassVar

from drift_experiment import run_fashion_experiment
from online_compensation import BankSettings, OnlineComparison

BETAS = (5, 10)
CENTERS = ("fixed", "uncentered", "adaptive")


class CenteringComparison(OnlineComparison):
    """Apply each bank's center to training decisions and validation reads."""

    variants: ClassVar[dict[str, BankSettings]] = {
        f"{center}_b{beta}": BankSettings(center=center, beta=beta)
        for beta in BETAS
        for center in CENTERS
    }
    read_only: ClassVar[dict[str, str]] = {
        f"read_only_b{beta}": f"fixed_b{beta}" for beta in BETAS
    }


if __name__ == "__main__":
    run_fashion_experiment(
        CenteringComparison,
        __doc__,
        Path("runs/online_centering"),
        evaluate_corruptions=True,
        checkpoints=True,
    )
