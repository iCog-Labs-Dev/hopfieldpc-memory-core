"""The authors' trainable Hopfield lookup with native or data-based slot initialization."""
from importlib.metadata import distribution
import json

import torch
from torch import nn

from memory_rules import INITIALIZATION, PrototypeUsage, initial_prototypes

RANDOM_INITIALIZATION = "jku_native_normal_std_0.02_v1"


def official_layer():
    try:
        from hflayers import HopfieldLayer
    except ModuleNotFoundError as exc:
        if exc.name != "hflayers":
            raise
        raise ModuleNotFoundError(
            'JKU lookup requires the official hopfield-layers package. From the repository '
            'root, run: python -m pip install -r "experiment-id 8/requirements.txt"'
        ) from exc
    return HopfieldLayer


class JKULookup(nn.Module):
    """A global, single-head lookup. Every image independently queries all slots."""

    def __init__(self, layer_type, hidden, groups, partitions, capacity, seed, *, random_slots=False):
        super().__init__()
        self.layer = layer_type(input_size=hidden.shape[1], quantity=capacity).to(hidden.device, torch.float32)
        slots = self.layer.lookup_weights
        self.initialization = RANDOM_INITIALIZATION if random_slots else INITIALIZATION
        if not random_slots:
            center = hidden.mean(0)
            per_group = capacity // partitions
            prototypes = torch.cat([
                initial_prototypes(hidden[groups == group], center, per_group, seed + group)[0]
                for group in range(partitions)
            ])
            with torch.no_grad():
                slots[0].copy_(prototypes)
        self.usage = PrototypeUsage([capacity], slots.shape[-1] * slots.element_size(), slots.nbytes)

    @property
    def write_device(self):
        return self.layer.lookup_weights.device

    def forward(self, hidden):
        # One shared slot table, with softmax over slots independently for every query.
        return self.layer(hidden.unsqueeze(0)).squeeze(0)

    def description(self):
        package = distribution("hopfield-layers")
        source = json.loads(package.read_text("direct_url.json") or "{}")
        return dict(layer="hflayers.HopfieldLayer", package_version=package.version,
                    upstream_commit=source.get("vcs_info", {}).get("commit_id"),
                    training="joint_task_loss_after_direct_warmup", scaling=self.layer.scaling,
                    lookup_trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    raw_slot_parameters=self.layer.lookup_weights.numel())
