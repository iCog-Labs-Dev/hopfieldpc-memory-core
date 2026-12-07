"""Bounded online GASS with a single static modern Hopfield update for recall."""

import math

import torch

from ..functional import auto_hopfield_betas, masked_global_responsibilities, read_from_logits, unit_rows


class HopfieldGASS:
    """Enroll numeric vectors with write(x), then recover a vector with read(cue).

    Distinct observations occupy free slots in presentation order. At capacity,
    a minibatch can replace a redundant slot, then moves prototypes with scalar
    Kalman gains using nearest-slot or global soft write responsibilities. Only
    centers, posterior variances and local process variances persist.
    """

    def __init__(self, capacity=80, *, global_soft_write=False):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if not isinstance(global_soft_write, bool):
            raise ValueError("global_soft_write must be a boolean")
        self.capacity = capacity
        self.global_soft_write = global_soft_write
        self.centers = self.variances = self.slot_process_noise = None

    def state_dict(self):
        state = {"capacity": self.capacity, "global_soft_write": self.global_soft_write}
        for name in ("centers", "variances", "slot_process_noise"):
            value = getattr(self, name)
            state[name] = value.detach().clone() if value is not None else None
        return state

    @classmethod
    def from_state_dict(cls, state):
        if state.get("variant") == "compatibility":
            from .compatibility import CompatibilityGatedHopfieldGASS

            return CompatibilityGatedHopfieldGASS.from_state_dict(state)
        bank = cls(state["capacity"], global_soft_write=state.get("global_soft_write", False))
        centers, p, q = (
            state[name] for name in ("centers", "variances", "slot_process_noise")
        )
        if centers is None and p is None and q is None:
            return bank
        if (
            centers is None
            or p is None
            or q is None
            or centers.ndim != 2
            or not centers.numel()
        ):
            raise ValueError("Incomplete prototype bank")
        if (
            len(centers) > bank.capacity
            or p.shape != (len(centers),)
            or q.shape != p.shape
        ):
            raise ValueError("Inconsistent prototype bank dimensions")
        values = [
            v.detach().to(centers.device, torch.float64).clone()
            for v in (centers, p, q)
        ]
        if (
            not all(v.isfinite().all() for v in values)
            or (p < 0).any()
            or (q < 0).any()
        ):
            raise ValueError("Expected finite centers and nonnegative variances")
        bank.centers, bank.variances, bank.slot_process_noise = values
        return bank

    def _rows(self, x):
        if x.ndim not in (1, 2) or not x.numel() or x.is_complex():
            raise ValueError("Expected a nonempty real vector or matrix of vectors")
        rows = x.detach().reshape(-1, x.shape[-1])
        device = x.device if self.centers is None else self.centers.device
        rows = rows.to(device=device, dtype=torch.float64)
        if not rows.isfinite().all() or (
            self.centers is not None and rows.size(1) != self.centers.size(1)
        ):
            raise ValueError(
                "Expected finite vectors with the bank's feature dimension"
            )
        return rows

    def _enroll(self, rows):
        start = 0
        if self.centers is None or len(self.centers) < self.capacity:
            centers = rows[:0] if self.centers is None else self.centers
            previous = len(centers)
            for start, row in enumerate(rows, 1):
                if not (centers == row).all(1).any():
                    centers = torch.cat((centers, row[None]))
                if len(centers) == self.capacity:
                    break
            self.centers = centers
            extra = rows.new_zeros(len(centers) - previous)
            self.variances = (
                extra.clone() if previous == 0 else torch.cat((self.variances, extra))
            )
            self.slot_process_noise = (
                extra.clone()
                if previous == 0
                else torch.cat((self.slot_process_noise, extra))
            )
        return start

    @torch.no_grad()
    def write(self, observations, *, freeze_layout=False, diagnostics=False):
        """A frozen-layout control updates the occupied slots of an already full bank."""
        rows = self._rows(observations)
        previous = 0 if self.centers is None else len(self.centers)
        if freeze_layout and previous != self.capacity:
            raise ValueError("Enroll a full bank before freezing its layout")
        consumed = self._enroll(rows)
        rows = rows[consumed:]
        enrolled = len(self.centers) - previous
        if not len(rows):
            return {"enrolled": enrolled, "replaced": None} if diagnostics else None
        replacement_audit = {} if diagnostics else None
        if freeze_layout:
            origin = self.centers[0]
            distances = torch.cdist(rows - origin, self.centers - origin).square()
            # Use the same tie rule as the live bank before a replacement.
            indices = distances.topk(min(2, self.capacity), largest=False).indices[:, 0]
            replaced = None
        else:
            indices, distances, replaced = self._assign_or_replace(rows, replacement_audit)
        result = self._update_prototypes(rows, indices, distances, replaced, diagnostics)
        if diagnostics:
            if replaced is not None:
                replacement_audit["candidate_row"] += consumed
            result.update(enrolled=enrolled, replaced=replaced, replacement=replacement_audit)
            return result

    def _update_prototypes(self, rows, indices, distances, replaced, diagnostics):
        if self.global_soft_write:
            center = self.centers.mean(0)
            _, beta = auto_hopfield_betas(rows.size(1), len(self.centers))
            weights, _ = masked_global_responsibilities(
                rows, self.centers, center, torch.ones_like(self.variances, dtype=torch.bool),
                beta_write=beta,
            )
            mass = weights.sum(0)
            n = torch.where(mass > 0, mass, 1)
            conditional = weights / n
            delta = conditional.T @ (rows - center) - (self.centers - center)
            noise = (conditional * distances).sum(0) / rows.size(1)
        else:
            residual = rows - self.centers[indices]
            n = torch.bincount(indices, minlength=len(self.centers)).clamp_min(1)
            delta = (
                torch.zeros_like(self.centers).index_add_(0, indices, residual) / n[:, None]
            )
            noise = (
                torch.zeros_like(self.variances).index_add_(
                    0, indices, residual.square().mean(1)
                ) / n
            )
        active = noise > 0
        prior = self.variances + self.slot_process_noise
        # The first nonzero innovation supplies the variance scale for a new slot.
        prior = torch.where(prior > 0, prior, noise)
        # For fractional mass below one, multiply both gain terms by n. Dividing
        # noise by a tiny responsibility could overflow and erase the posterior.
        prior_term = prior * n.clamp_max(1)
        noise_term = noise / n.clamp_min(1)
        denominator = torch.where(active, prior_term + noise_term, 1)
        gain = prior_term / denominator
        posterior = torch.where(n < 1, prior * (noise_term / denominator), gain * noise / n)
        move = torch.where(active[:, None], gain[:, None] * delta, 0.)
        self.centers = self.centers + move
        self.variances = torch.where(active, posterior, self.variances)
        # Squared center motion is a local tracking proxy and needs no second encoder pass.
        self.slot_process_noise = torch.where(
            active,
            torch.lerp(self.slot_process_noise, move.square().mean(1), 0.1),
            self.slot_process_noise,
        )
        if diagnostics:
            if not self.global_soft_write:
                weights = torch.zeros_like(distances).scatter_(1, indices[:, None], 1.)
            return dict(responsibility=weights, effective=weights, novelty=rows.new_zeros(len(rows)),
                        mass=weights.sum(0), R=noise, gain=torch.where(active, gain, 0.),
                        movement=move.norm(dim=1), accepted=True,
                        squared_residual=distances / rows.size(1))

    def _assign_or_replace(self, rows, audit=None):
        origin = self.centers[0]
        offsets = self.centers - origin
        distances = torch.cdist(rows - origin, offsets).square()
        if len(self.centers) == 1:
            return distances.argmin(1), distances, None
        nearest, slots = distances.topk(2, largest=False)
        best, second = nearest.unbind(1)
        indices = slots[:, 0]
        farthest = best.argmax()
        if best[farthest] <= 0:
            return indices, distances, None

        # Price deletion against this batch plus each old center once.
        separation = (
            torch.cdist(offsets, offsets).square().fill_diagonal_(torch.inf).amin(1)
        )
        deletion_cost = separation.clone().index_add_(0, indices, second - best)
        evict = deletion_cost.argmin()
        candidate = rows[farthest]
        candidate_error = (rows - candidate).square().sum(1)
        surviving = torch.where(indices == evict, second, best)
        old_cost = torch.minimum(
            separation[evict], (self.centers[evict] - candidate).square().sum()
        )
        batch_improvement = (best - torch.minimum(surviving, candidate_error)).sum()
        replaced = None
        if batch_improvement > old_cost:
            replaced = int(evict)
            if audit is not None:
                audit.update(candidate_row=int(farthest), before=float(best.sum()),
                             after=float(torch.minimum(surviving, candidate_error).sum() + old_cost))
            # Keep pre-write state available to an experimental write transaction.
            self.centers = self.centers.clone()
            self.variances = self.variances.clone()
            self.slot_process_noise = self.slot_process_noise.clone()
            self.centers[evict] = candidate
            self.variances[evict] = self.slot_process_noise[evict] = 0
            distances[:, evict] = candidate_error
            indices = distances.argmin(1)
        return indices, distances, replaced

    def _addresses(self, rows):
        # A shared extra coordinate distinguishes collinear vectors of different lengths.
        # Center and scale come exclusively from stored patterns.
        center = self.centers.mean(0)
        offsets = self.centers - center
        scale = offsets.square().sum(1).mean().sqrt()
        scale = torch.where(scale > 0, scale, 1)

        def address(values):
            return unit_rows(torch.cat((values, scale.expand(len(values), 1)), dim=1))

        keys = address(offsets)
        if len(keys) == 1:
            return address(rows - center), keys, 1.0
        # Choose beta from stored-pattern separation. With distinct keys, the total
        # competing weight at a stored key is at most 1e-4 before rounding.
        gaps = (1 - keys @ keys.T).fill_diagonal_(torch.inf)
        gap = gaps.min().clamp_min(torch.finfo(keys.dtype).eps).item()
        beta = math.log((len(keys) - 1) / 1e-4) / gap
        return address(rows - center), keys, beta

    @torch.no_grad()
    def read(self, cue):
        if self.centers is None:
            raise ValueError("Write at least one pattern before reading")
        rows = self._rows(cue)
        query, keys, beta = self._addresses(rows)
        similarity = query @ keys.T
        logits = beta * (similarity - similarity.amax(dim=1, keepdim=True))
        value, _ = read_from_logits(logits, self.centers)
        dtype = cue.dtype if cue.is_floating_point() else torch.float32
        return value.reshape(cue.shape).to(device=cue.device, dtype=dtype)
