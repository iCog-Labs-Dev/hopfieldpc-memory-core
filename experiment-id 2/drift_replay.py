"""Load drift recordings and replay Hopfield reads through the saved classifier."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hopfieldpc import centered_retrieve


def load_epoch(folder: Path, run: dict, epoch: int) -> dict:
    path = folder / f"epoch_{epoch:02d}.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    if "validation_embeddings" not in data or "head" not in data:
        raise ValueError(
            f"{path} lacks validation embeddings or classifier parameters."
        )
    if len(data["anchors"]) != len(run["anchor_ids"]) or len(data["exemplars"]) != len(
        run["exemplar_ids"]
    ):
        raise ValueError(f"Reference counts disagree with metrics.json for {path}.")
    return data


def read_bank(
    values: torch.Tensor, center: torch.Tensor, current: dict, cfg: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the same validation queries and classifier for each read."""
    h, weights = centered_retrieve(
        current["validation_embeddings"],
        values,
        center,
        beta=cfg["hopfield_beta"],
        num_updates=cfg["hopfield_num_updates"],
        normalization_epsilon=cfg["normalization_epsilon"],
    )
    head = current["head"]
    return F.linear(h, head["fc.weight"], head["fc.bias"]).argmax(1), weights
