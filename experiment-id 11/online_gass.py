"""Experiment 11's detached, tied-vector Gaussian associative memory."""

import argparse
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from hopfieldpc.functional import (
    hopfield_retrieve,
    kmeans_prototypes,
    read_from_logits,
    squared_distance,
)

RETRIEVAL_COMPARISON = ("gaussian", "hopfield", "hopfield-r")
RETRIEVAL_RULES = (*RETRIEVAL_COMPARISON, "hopfield-corrected")
PROFILES = {
    "proposal": {"capacity": 80, "retrieval": "hopfield-corrected", "process_noise": "local", "readout": "zero-fill", "epochs": 20},
    "legacy": {"capacity": 16, "retrieval": "gaussian", "process_noise": "fixed", "readout": "full", "epochs": 2},
}

WARMUP_MODES = ("none", "delay", "cluster")


def add_write_option(parser):
    parser.add_argument(
        "--global-soft-write", action=argparse.BooleanOptionalAction, default=None,
        help="Use soft responsibilities across all active prototypes, or disable for one winner per "
             "observation. By default Adaptive Recall GASS uses soft writes and Hopfield GASS uses hard writes.",
    )


def write_suffix(global_soft_write):
    return {None: "", True: "_soft_write", False: "_hard_write"}[global_soft_write]


def warmup_indices(count, capacity, seed):
    """Use the training reference size and seed offset of the five-memory comparison."""
    return torch.randperm(count, generator=torch.Generator().manual_seed(seed + 5))[:max(256, capacity + 1)]


@dataclass
class BatchRead:
    weights: Tensor
    errors: Tensor  # [view, example], per-coordinate MSE
    loss: float


class OnlineGASS:
    def __init__(self, capacity=80, initial_variance=1.0, variance_floor=1e-6, process_variance=0.01,
                 *, process_noise=None, drift_beta=0.1, retrieval=None, retain_slots=1,
                 shuffle_seed=None, profile="proposal", global_soft_write=True):
        if profile not in PROFILES:
            raise ValueError(f"Unknown training profile: {profile}")
        self.profile = profile
        if not isinstance(global_soft_write, bool):
            raise ValueError("global_soft_write must be a boolean")
        self.global_soft_write = global_soft_write
        if process_noise is None:
            process_noise = PROFILES[profile]["process_noise"]
        if retrieval is None:
            retrieval = PROFILES[profile]["retrieval"]
        if capacity < 1 or not all(map(math.isfinite, (initial_variance, variance_floor, process_variance))):
            raise ValueError("Capacity and variances must be finite and valid")
        if not 0 < variance_floor <= initial_variance or process_variance < 0:
            raise ValueError("Require 0 < floor <= initial variance and process variance >= 0")
        if process_noise not in ("fixed", "global", "local") or not 0 <= drift_beta <= 1:
            raise ValueError("Use fixed, global, or local process noise and 0 <= drift_beta <= 1")
        if profile == "proposal" and process_noise == "local" and drift_beta == 0:
            raise ValueError("Per-prototype adaptation in the proposal requires a positive drift weight")
        if not isinstance(retain_slots, int) or not 1 <= retain_slots <= capacity:
            raise ValueError("retain_slots must be an integer between 1 and capacity")
        if retrieval not in RETRIEVAL_RULES:
            raise ValueError(f"Unknown retrieval rule: {retrieval}")
        self.retrieval = retrieval
        self.retain_slots = retain_slots
        self.capacity = capacity
        self.R = initial_variance
        self.floor = variance_floor
        self.Q = process_variance
        self.process_noise = process_noise
        self.drift_beta = drift_beta
        self.slot_process_noise = None
        if shuffle_seed is not None and process_noise != "local":
            raise ValueError("Shuffling requires per-prototype process noise")
        self.shuffle_rng = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
        self.centers = None
        self.variances = None
        self.pending_seed = None
        self.steps = 0

    @torch.no_grad()
    def warm_start(self, reference: Tensor, seed: int):
        """Seed an empty tied-vector bank from clean, training-only reference vectors."""
        if self.centers is not None:
            raise ValueError("Warm start requires an empty bank")
        if reference.ndim != 2 or not reference.numel() or not reference.isfinite().all():
            raise ValueError("Expected a nonempty matrix of finite training vectors")
        points = reference.detach().to(device="cpu", dtype=torch.float64)
        unique = torch.unique(points, dim=0)
        count = min(20, self.capacity, len(unique))
        centers = unique if count == len(unique) else kmeans_prototypes(
            points, count, generator=torch.Generator().manual_seed(seed))
        self.initialize_from_prototypes(centers.to(reference.device))

    @torch.no_grad()
    def initialize_from_prototypes(self, prototypes: Tensor):
        """Install ordered starting vectors and initialize the native uncertainty state."""
        if self.centers is not None:
            raise ValueError("Warm start requires an empty bank")
        if (prototypes.ndim != 2 or not 1 <= len(prototypes) <= self.capacity
                or not prototypes.numel() or not prototypes.isfinite().all()):
            raise ValueError("Expected finite prototypes within capacity")
        self.centers = prototypes.detach().double().clone()
        self.variances = self.centers.new_full((len(prototypes),), self.R)
        if self.process_noise == "local":
            self.slot_process_noise = self.centers.new_full((len(prototypes),), self.Q)

    @torch.no_grad()
    def update_process_noise(self, drift: Tensor, write):
        """Consume per-image mean squared encoder displacements after the optimizer step."""
        if self.process_noise == "fixed":
            return
        if drift.ndim != 1 or not len(drift) or not torch.isfinite(drift).all() or (drift < 0).any():
            raise ValueError("Expected one finite nonnegative squared drift per image")
        drift = drift.double()
        beta = self.drift_beta
        observations = None
        if self.process_noise == "local":
            if write is None:  # Only the bootstrap slot exists.
                if self.profile == "legacy":
                    observations = drift.mean().reshape(1)
            else:
                weights = write["drift_weights"]
                # The first minibatch excludes the seed from write evidence.
                if len(drift) != len(weights) + write["seeded"]:
                    raise ValueError("Drift and write must come from the same minibatch")
                mass = weights.sum(0)
                local = (weights.T @ drift[write["seeded"]:]) / torch.where(mass > 0, mass, 1.)
                observations = torch.where(mass > 0, local, self.slot_process_noise)
        self.Q = (1 - beta) * self.Q + beta * drift.mean().item()
        if observations is not None:
            self.slot_process_noise = torch.lerp(self.slot_process_noise, observations, beta)

    @torch.no_grad()
    def read(self, cues: Tensor) -> Tensor:
        if self.centers is None:
            raise ValueError("Seed the bank before reading")
        reads, _ = self._retrieve(cues.detach().double(), self.centers)
        return reads.to(cues.dtype)

    def _gaussian_logits(self, cues, centers):
        return -squared_distance(cues, centers) / (2 * self.R)

    def _write_process_noise(self):
        if self.slot_process_noise is None:
            return self.Q
        if self.shuffle_rng is None:
            return self.slot_process_noise
        # Permute only the variance used for this write. Estimates keep their slot identities.
        indices = torch.randperm(len(self.slot_process_noise), generator=self.shuffle_rng, device="cpu")
        return self.slot_process_noise[indices.to(self.slot_process_noise.device)]

    def _retrieve(self, cues, centers, cached_logits=None):
        if self.retrieval == "gaussian":
            logits = self._gaussian_logits(cues, centers) if cached_logits is None else cached_logits
            return read_from_logits(logits, centers)
        beta = 1.0 if self.retrieval == "hopfield" else 1.0 / self.R
        if self.retrieval == "hopfield-corrected":
            prior = -centers.square().sum(dim=1) / (2 * self.R)
            return hopfield_retrieve(cues, centers, beta=beta, log_prior=prior)
        return hopfield_retrieve(cues, centers, beta=beta)

    def _score_layout(self, cues, centers, targets, cached_logits=None) -> BatchRead:
        reads, weights = self._retrieve(cues, centers, cached_logits)
        errors = (reads.reshape(-1, *targets.shape) - targets).square().mean(dim=2)
        return BatchRead(weights, errors, errors.mean().item())

    def _candidates(self):
        """Indices into [incumbent centers, seed, midpoint], in Lean nomination order."""
        n = len(self.centers)
        ids = list(range(n))
        extra = [self.pending_seed]
        candidates = []
        if n < self.capacity:
            candidates.append(("spawn", ids + [n]))
        if n > 1:
            for j in ids:
                candidates.append(("prune", ids[:j] + ids[j + 1:]))
            pairs = torch.triu_indices(n, n, offset=1, device=self.centers.device)
            distances = (self.centers[pairs[0]] - self.centers[pairs[1]]).square().sum(dim=1)
            i, j = pairs[:, distances.argmin()].tolist()
            extra.append((self.centers[i] + self.centers[j]) / 2)
            merged = [k for k in ids if k != i and k != j] + [n + 1]
            candidates.append(("merge", merged))
        if n == self.capacity:
            for j in ids:
                candidates.append(("replace", ids[:j] + [n] + ids[j + 1:]))
            if n > 1:
                candidates.append(("merge_and_add", merged + [n]))
        # Growth still needs to win. Once reached, protect this many slots from shrinking.
        floor = min(n, self.retain_slots)
        return torch.stack(extra), [(action, indices) for action, indices in candidates if len(indices) >= floor]

    @torch.no_grad()
    def observe(self, clean: Tensor, corrupted: Tensor):
        """Consume a fresh batch. A seed-only call returns None and makes no write."""
        if clean.ndim != 2 or clean.shape != corrupted.shape or min(clean.shape) == 0:
            raise ValueError("Expected matching, nonempty [batch, coordinates] tensors")
        if not torch.isfinite(clean).all() or not torch.isfinite(corrupted).all():
            raise ValueError("Memory cues must be finite")
        clean, corrupted = clean.detach().double(), corrupted.detach().double()
        seeded = int(self.centers is None)
        if seeded:
            self.centers = clean[:1].clone()
            self.variances = clean.new_tensor([self.R])
            if self.process_noise == "local":
                self.slot_process_noise = clean.new_tensor([self.Q])
            clean, corrupted = clean[1:], corrupted[1:]
            if not len(clean):
                return None

        cues = torch.cat((clean, corrupted)) if self.profile == "legacy" else corrupted
        logits = self._gaussian_logits(cues, self.centers) if self.retrieval == "gaussian" else None
        incumbent = self._score_layout(cues, self.centers, clean, logits)
        clean_error = (incumbent.errors[0].mean().item() if self.profile == "legacy" else
                       self._score_layout(clean, self.centers, clean).loss)
        selected = incumbent
        centers, variances = self.centers, self.variances
        selected_indices = None
        action = "keep"
        if self.pending_seed is not None:
            extra, candidates = self._candidates()
            pool = torch.cat((centers, extra))
            all_logits = None if logits is None else torch.cat((logits, self._gaussian_logits(cues, extra)), dim=1)
            all_variances = torch.cat((variances, variances.new_full((len(extra),), self.R)))
            for name, indices in candidates:
                trial_centers = pool[indices]
                trial = self._score_layout(cues, trial_centers, clean, None if all_logits is None else all_logits[:, indices])
                if (trial.loss, len(indices)) < (selected.loss, len(centers)):
                    centers, variances = trial_centers, all_variances[indices]
                    selected, action, selected_indices = trial, name, indices

        evidence = selected.weights.reshape(-1, len(clean), len(centers)).mean(dim=0)
        if not self.global_soft_write:
            winner = evidence.argmax(dim=1, keepdim=True)
            evidence = torch.zeros_like(evidence).scatter_(1, winner, 1.)
        mass = evidence.sum(dim=0)
        if self.process_noise == "local" and selected_indices is not None:
            pool_Q = torch.cat((self.slot_process_noise, variances.new_full((len(extra),), self.Q)))
            self.slot_process_noise = pool_Q[selected_indices]
        process = self._write_process_noise()
        prior = variances + process
        posterior = (prior.reciprocal() + mass / self.R).reciprocal()
        mean_gain = (mass * posterior / self.R).mean().item()
        innovation = evidence.T @ clean - mass[:, None] * centers
        moved = centers + (posterior / self.R)[:, None] * innovation
        moved_loss = self._score_layout(cues, moved, clean).loss
        accepted = moved_loss <= selected.loss
        observed = (evidence * squared_distance(clean, centers)).sum().item() / clean.numel()
        self.steps += 1
        self.R = max(self.floor, self.R + (observed - self.R) / (self.steps + 1))
        self.centers, self.variances = (moved, posterior) if accepted else (centers, prior)
        self.pending_seed = clean[selected.errors.mean(dim=0).argmax()].clone()
        result = {
            "examples": len(clean),
            "prewrite_clean_mse": clean_error,
            "prewrite_corrupted_mse": incumbent.errors[-1].mean().item(),
            "corrupted_bypass_mse": (corrupted - clean).square().mean().item(),
            "selected_loss": selected.loss,
            "proposed_loss": moved_loss,
            "accepted": accepted,
            "action": action,
            "slots": len(self.centers),
            "write_displacement_mse": (moved - centers).square().mean().item() if accepted else 0.,
            "mean_gain": mean_gain,
            "mean_Q_used": process.mean().item() if self.process_noise == "local" else process,
        }
        if self.process_noise == "local":
            result.update(drift_weights=evidence, seeded=seeded)
        return result
