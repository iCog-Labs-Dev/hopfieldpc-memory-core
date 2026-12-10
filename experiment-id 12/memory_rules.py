"""Connect the existing experiment writers to one frozen, differentiable read."""
from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src", ROOT / "experiment-id 11"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from hopfieldpc import GlobalDynamicHopfieldBank, HybridOnlineBank
from hopfieldpc.api import CandidateProposal
from hopfieldpc.functional import read_from_logits
from hopfieldpc.gass import HopfieldGASS
from online_gass import OnlineGASS
from run_mnist import FrozenGASS, calibration_data, corrupt

gass = import_module("experiment-id 5.gass")
global_config = import_module("experiment-id 4.config").get_config

CLASSIC = {"EMA": "ema", "Hybrid": "hybrid", "Momentum": "momentum_only", "Kalman": "kalman_only"}
METHODS = (*CLASSIC, "Fixed", "Dynamic", "GASS", "Adaptive GASS", "Recall Adaptive GASS")
INITIALIZATION = "shared_full_capacity_farthest_first_v1"
GASS_CONFIG = gass.GASSConfig(read_score="cosine", write_score="cosine", retrieval_loss="squared")


def initial_prototypes(reference, center, capacity, seed):
    """Select ordered, distinct warm-up examples using the same CPU arithmetic for every writer."""
    raw = reference.detach().to("cpu", torch.float32)
    if not raw.isfinite().all():
        raise ValueError("Warm-up embeddings must be finite.")
    # All writers must be able to represent these values, including bounded GASS
    # and the banks that address their prototypes relative to a frozen center.
    points = raw.clamp(-GASS_CONFIG.logit_bound, GASS_CONFIG.logit_bound)
    valid = ((points.norm(dim=1) > 1e-8) & ((points - center.cpu()).norm(dim=1) > 1e-8)
             & ((points - raw.mean(0)).norm(dim=1) > 1e-8))
    indices = valid.nonzero().flatten()
    if len(indices) < capacity:
        raise ValueError(f"Need {capacity} distinct usable warm-up embeddings in each partition.")
    candidates = points[indices]
    rng = torch.Generator().manual_seed(seed)
    chosen = [int(torch.randint(len(candidates), (), generator=rng))]
    nearest = torch.full((len(candidates),), torch.inf)
    for _ in range(1, capacity):
        distance = (candidates - candidates[chosen[-1]]).square().sum(1)
        nearest = torch.minimum(nearest, distance)
        index = int(nearest.argmax())
        if nearest[index] == 0:
            raise ValueError(f"Need {capacity} distinct usable warm-up embeddings in each partition.")
        chosen.append(index)
    return candidates[chosen].to(reference.device), indices[chosen]


@torch.no_grad()
def make_writer(method, reference, center, capacity, seed, reference_ids=None):
    """Fill every slot with the shared prototypes, then use the writer's native updates."""
    dim = reference.shape[1]
    device = reference.device
    prototypes, indices = initial_prototypes(reference, center, capacity, seed)
    if method in CLASSIC:
        bank = HybridOnlineBank(dim, 1, capacity, method=CLASSIC[method]).to(device)
        bank.initialize_center(center)
        source_ids = indices if reference_ids is None else reference_ids.cpu()[indices]
        for slot, (row, source_id) in enumerate(zip(prototypes, source_ids.tolist())):
            proposal = CandidateProposal("seed", "shared_warmup", bank.version, slot, 0, row, row, None)
            bank.commit(proposal, example_id=source_id, step=0, epoch=1)
    elif method in ("Fixed", "Dynamic"):
        cfg = replace(global_config().memory, dim=dim, max_memories=capacity,
                      initial_memories=capacity,
                      min_active_memories=2)
        mode = "fixed_capacity" if method == "Fixed" else "dynamic_adaptive"
        bank = GlobalDynamicHopfieldBank(cfg.to_global_dynamic_config(mode), online_update_mode="batch").to(device)
        bank.initialize_from_embeddings(reference, prototypes=prototypes)
    elif method == "GASS":
        bank = gass.GASSBank(dim, capacity, 2, capacity, GASS_CONFIG).to(device)
        bank.initialize_from_prototypes(reference, prototypes)
    elif method == "Adaptive GASS":
        bank = HopfieldGASS(capacity)
        bank.write(prototypes)
    elif method == "Recall Adaptive GASS":
        bank = OnlineGASS(capacity=capacity, profile="proposal", process_noise="local")
        bank.initialize_from_prototypes(prototypes)
    else:
        raise ValueError(f"Unknown writer {method}")
    return bank


def prototype_tables(bank):
    """Persistent vector tensors. A tied key and value occupy one table."""
    if isinstance(bank, gass.GASSBank):
        return (bank.keys, bank.values)
    if isinstance(bank, (HybridOnlineBank, GlobalDynamicHopfieldBank)):
        return (bank.values,)
    return (bank.centers,)


def addresses(bank):
    tables = prototype_tables(bank)
    if isinstance(bank, HybridOnlineBank):
        tables = (tables[0][bank.active],)
    elif isinstance(bank, (GlobalDynamicHopfieldBank, gass.GASSBank)):
        mask = bank.mask
        tables = tuple(t[mask] for t in tables)
    return tables[0], tables[-1]


class PrototypeUsage:
    """Extrema for the whole bank, starting with its completed warm-up layout."""

    def __init__(self, sizes=(), bytes_per_slot=0, preallocated_bytes=None):
        self.sizes = list(sizes)
        self.bytes_per_slot = bytes_per_slot
        self.preallocated_bytes = preallocated_bytes
        self.reader_bytes = 0
        self.stats = {}
        self._record()

    def _record(self):
        count = sum(self.sizes)
        active = count * self.bytes_per_slot
        allocated = active if self.preallocated_bytes is None else self.preallocated_bytes
        for key, value in (("count", count), ("active_mb", active / 1_000_000),
                           ("allocated_mb", (allocated + self.reader_bytes) / 1_000_000)):
            bounds = self.stats.setdefault(key, {"min": value, "max": value})
            bounds.update(min=min(value, bounds["min"]), max=max(value, bounds["max"]), final=value)

    def resize(self, group, count):
        if count != self.sizes[group]:
            self.sizes[group] = count
            self._record()

    def set_reader_bytes(self, size):
        self.reader_bytes = size
        self._record()


class Memory:
    """One label partition per class, or a single unlabeled autoencoder partition."""

    def __init__(self, method, hidden, groups, partitions, capacity, seed, reference_ids=None):
        self.method = method
        self.writers = []
        self.read_device = hidden.device
        # Each classical proposal inspects and mutates the preceding proposal's
        # state in Python. Cross devices per minibatch, rather than per slot.
        self.write_device = torch.device("cpu") if hidden.is_cuda and method in CLASSIC else hidden.device
        center = hidden.mean(0).to(self.write_device)
        hidden = hidden.detach().to(self.write_device)
        groups = groups.to(self.write_device)
        if capacity < 2 * partitions or capacity % partitions:
            raise ValueError("Divide capacity evenly among partitions with at least two slots each.")
        budget = capacity // partitions
        for group in range(partitions):
            mask = groups == group
            reference = hidden[mask]
            if len(reference) < budget:
                raise ValueError(f"Warm-up group {group} needs at least {budget} training examples.")
            ids = reference_ids[mask.to(reference_ids.device)] if reference_ids is not None and method in CLASSIC else None
            self.writers.append(make_writer(method, reference, center, budget, seed + group, ids))
        self.calibrated = []
        tables = prototype_tables(self.writers[0])
        slot_bytes = sum(t.shape[1] * t.element_size() for t in tables)
        preallocated_bytes = None
        if isinstance(self.writers[0], (HybridOnlineBank, GlobalDynamicHopfieldBank, gass.GASSBank)):
            preallocated_bytes = sum(t.nbytes for writer in self.writers for t in prototype_tables(writer))
        self.usage = PrototypeUsage([budget] * partitions, slot_bytes, preallocated_bytes)

    def snapshot(self):
        pairs = [addresses(writer) for writer in self.writers]
        keys, values = zip(*pairs)
        # Concatenation owns new storage even for an unpartitioned bank.
        values_on_device = torch.cat(values).detach().to(self.read_device, torch.float32)
        keys_on_device = values_on_device
        if any(k is not v for k, v in pairs):
            keys_on_device = torch.cat(keys).detach().to(self.read_device, torch.float32)
        return F.normalize(keys_on_device, dim=1), values_on_device, [len(v) for v in values]

    @staticmethod
    def read(hidden, snapshot, beta):
        keys, values, _ = snapshot
        return read_from_logits(beta * (F.normalize(hidden, dim=1) @ keys.T), values)

    @torch.no_grad()
    def write(self, hidden, groups, ids, *, epoch, step, score, rng, drift=None):
        """The caller supplies only the original hidden states admitted by the gate."""
        if self.method in CLASSIC:
            hidden = hidden.to(self.write_device)
            groups = groups.to(self.write_device)
            ids = ids.to(self.write_device)
        for group in groups.unique().tolist():
            mask = groups == group
            rows = hidden[mask]
            bank = self.writers[group]
            if isinstance(bank, HybridOnlineBank):
                bank.current_accuracy = score
                for row, example_id in zip(rows, ids[mask].tolist()):
                    proposal = bank.plan_candidate(row, 0)
                    if proposal.is_write:
                        bank.commit(proposal, example_id=example_id, epoch=epoch, step=step)
            elif isinstance(bank, GlobalDynamicHopfieldBank):
                bank.online_update(rows, task_score=score)
            elif isinstance(bank, gass.GASSBank):
                bank.online_update(rows)
            elif isinstance(bank, HopfieldGASS):
                bank.write(rows)
            else:
                cue = corrupt(rows, rng, 0.35, 0.35)
                write = bank.observe(rows, cue)
                bank.update_process_noise(drift[mask], write)
                self.usage.resize(group, len(bank.centers))

    @torch.no_grad()
    def restructure(self, hidden, groups, epoch, score):
        for group in groups.unique().tolist():
            bank = self.writers[group]
            rows = hidden[groups == group]
            if isinstance(bank, gass.GASSBank):
                report = bank.adapt_structure(rows, epoch=epoch)
                for trial in report["trials"]:
                    if trial["accepted"]:
                        self.usage.resize(group, trial["active_total"])
            elif self.method == "Dynamic":
                report = bank.adapt_structure(rows, epoch=epoch, task_score=score)
                # Dynamic completes all pruning and coalescence before spawning.
                self.usage.resize(group, report["active_total"] - report["spawned"])
                self.usage.resize(group, report["active_total"])

    def calibrate(self, model, train_images, train_groups, seed, batch_size):
        """Fit the original recall reader on training data after all optimizer steps."""
        self.calibrated = []
        self.usage.set_reader_bytes(0)
        for group, bank in enumerate(self.writers):
            images = train_images[train_groups == group]
            calibration = calibration_data(model, images, seed + group, batch_size, include_masks=True)
            self.calibrated.append(FrozenGASS.calibrate(bank, *calibration, batch_size=batch_size, zero_fill=True))
            self.usage.set_reader_bytes(self.usage.reader_bytes + bank.centers.nbytes)

    def calibrated_read(self, hidden, weights, sizes):
        reads = torch.stack([reader.read(hidden) for reader in self.calibrated], dim=1)
        mass = torch.stack([part.sum(1) for part in weights.split(sizes, dim=1)], dim=1)
        return (mass.unsqueeze(-1) * reads).sum(1)
