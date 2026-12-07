"""Experimental augmented-address writes with optional absolute compatibility."""

import math
from copy import copy
from dataclasses import asdict

import torch

from .associative import HopfieldGASS
from .consensus import ConsensusSettings, estimate_shared
from .temporal import WindowEvidence, accumulate

DEFAULT_WRITE_BETA = 32.0
DEFAULT_INITIAL_SCALE = 0.25


class CompatibilityGatedHopfieldGASS(HopfieldGASS):
    """Store one retrievable pattern with posterior P, process Q and dispersion S.

    An optional vector EMA tracks directional innovation for the next write.
    Retrieval uses only the pattern vectors.

    Write diagnostics are returned to the caller on request and never stored in the bank.
    Retention tolerances are fractions of the reference bank's median squared nearest
    spacing per coordinate. Use None to disable the retention guard.
    """

    def __init__(
        self,
        capacity=80,
        *,
        write_beta=DEFAULT_WRITE_BETA,
        gated=True,
        cutoff=0.0,
        retention=None,
        dispersion_rate=0.1,
        initial_scale=DEFAULT_INITIAL_SCALE,
        min_mass=0.05,
        variance_floor=1e-12,
        uncertainty_aware=False,
        innovation_rate=None,
        q_min=0.0,
        q_max=None,
        consensus=None,
    ):
        super().__init__(capacity, global_soft_write=True)
        if not isinstance(gated, bool) or not all(
            math.isfinite(x)
            for x in (
                write_beta,
                cutoff,
                dispersion_rate,
                initial_scale,
                min_mass,
                variance_floor,
            )
        ):
            raise ValueError("Expected a boolean gate and finite write settings")
        if (
            min(write_beta, initial_scale, min_mass, variance_floor) <= 0
            or not 0 < dispersion_rate <= 1
            or not 0 <= cutoff <= 1
            or (cutoff and not gated)
        ):
            raise ValueError("Invalid compatibility write settings")
        if retention is not None:
            if len(retention) != 2 or not all(
                math.isfinite(x) and x >= 0 for x in retention
            ):
                raise ValueError("Expected nonnegative recall and coverage tolerances")
            retention = tuple(retention)
        self.write_beta, self.gated, self.cutoff = write_beta, gated, cutoff
        self.retention, self.dispersion_rate = retention, dispersion_rate
        self.initial_scale, self.min_mass, self.variance_floor = (
            initial_scale,
            min_mass,
            variance_floor,
        )
        self.dispersion = None
        if not isinstance(uncertainty_aware, bool) or (uncertainty_aware and not gated):
            raise ValueError("Uncertainty-aware compatibility requires a gate")
        if innovation_rate is not None and not 0 < innovation_rate <= 1:
            raise ValueError("Innovation EMA rate must be in (0, 1]")
        if (
            not math.isfinite(q_min)
            or q_min < 0
            or (q_max is not None and (not math.isfinite(q_max) or q_max < q_min))
            or (innovation_rate is None and (q_min or q_max is not None))
        ):
            raise ValueError("Invalid innovation variance bounds")
        self.uncertainty_aware = uncertainty_aware
        self.innovation_rate = innovation_rate
        self.q_min, self.q_max = q_min, q_max
        self.innovation = None
        self.consensus = None if consensus is None else ConsensusSettings(**consensus)
        if self.consensus and (not uncertainty_aware or innovation_rate is not None):
            raise ValueError(
                "Consensus requires an uncertainty-aware gate and movement-based Q"
            )
        self.shared_displacement = None
        self.window_evidence = None

    def state_dict(self):
        state = super().state_dict()
        state.update(
            variant="compatibility",
            dispersion=None
            if self.dispersion is None
            else self.dispersion.detach().clone(),
            settings={
                k: getattr(self, k)
                for k in (
                    "write_beta",
                    "gated",
                    "cutoff",
                    "retention",
                    "dispersion_rate",
                    "initial_scale",
                    "min_mass",
                    "variance_floor",
                    "uncertainty_aware",
                    "innovation_rate",
                    "q_min",
                    "q_max",
                )
            },
        )
        if self.innovation_rate is not None:
            state["innovation"] = (
                None if self.innovation is None else self.innovation.detach().clone()
            )
        if self.consensus:
            state["settings"]["consensus"] = asdict(self.consensus)
            shared = self.shared_displacement
            state["shared_displacement"] = (
                None if shared is None else shared.detach().clone()
            )
        if self.consensus and self.consensus.window:
            state["window_evidence"] = (
                None
                if self.window_evidence is None
                else self.window_evidence.state_dict()
            )
        return state

    @classmethod
    def from_state_dict(cls, state):
        bank = cls(state["capacity"], **state["settings"])
        base = HopfieldGASS.from_state_dict(
            {
                k: state[k]
                for k in ("capacity", "centers", "variances", "slot_process_noise")
            }
        )
        bank.centers, bank.variances, bank.slot_process_noise = (
            base.centers,
            base.variances,
            base.slot_process_noise,
        )
        s = state["dispersion"]
        if bank.centers is None:
            if s is not None:
                raise ValueError("Empty bank has dispersions")
        else:
            if (
                s is None
                or s.shape != bank.variances.shape
                or not s.isfinite().all()
                or (s < 0).any()
            ):
                raise ValueError("Invalid prototype dispersions")
            bank.dispersion = s.detach().to(bank.centers).clone()
        b = state.get("innovation")
        if bank.innovation_rate is not None and bank.centers is not None:
            if (
                b is None
                or b.shape != bank.centers.shape
                or not b.isfinite().all()
                or b.is_complex()
            ):
                raise ValueError("Invalid directional innovation state")
            bank.innovation = b.detach().to(bank.centers).clone()
        elif b is not None:
            raise ValueError("Unexpected directional innovation state")
        shared = state.get("shared_displacement")
        if bank.consensus and bank.centers is not None:
            if (
                shared is None
                or shared.shape != bank.centers.shape[1:]
                or shared.is_complex()
                or not shared.isfinite().all()
            ):
                raise ValueError("Invalid shared displacement")
            if len(bank.centers) < bank.capacity and shared.any():
                raise ValueError("Pending forecast requires a previously full bank")
            bank.shared_displacement = shared.detach().to(bank.centers).clone()
        elif shared is not None:
            raise ValueError("Unexpected shared displacement")
        if state.get("window_evidence") is not None:
            if (
                not bank.consensus
                or not bank.consensus.window
                or bank.centers is None
                or len(bank.centers) != bank.capacity
            ):
                raise ValueError("Unexpected partial temporal evidence")
            bank.window_evidence = WindowEvidence.restore(
                state["window_evidence"], bank.centers, bank.consensus
            )
        return bank

    def _spacing(self):
        offsets = self.centers - self.centers[0]
        return torch.cdist(offsets, offsets).square().fill_diagonal_(torch.inf).amin(
            1
        ) / offsets.size(1)

    def _enroll(self, rows):
        previous = 0 if self.centers is None else len(self.centers)
        start = super()._enroll(rows)
        if len(self.centers) > previous:
            initial = rows.new_zeros(1)
            if len(self.centers) > 1:
                initial = (self._spacing() * (0.25 * self.initial_scale)).clamp_min(
                    self.variance_floor
                )
            # A solitary center has no spacing until a distinct observation arrives.
            if previous and previous != 1:
                initial[:previous] = self.dispersion
            elif previous == 1 and self.dispersion[0] > 0:
                initial[0] = self.dispersion[0]
            self.dispersion = initial
            if self.consensus and self.shared_displacement is None:
                self.shared_displacement = torch.zeros_like(self.centers[0])
            if self.innovation_rate is not None:
                fresh = torch.zeros_like(self.centers[previous:])
                self.innovation = (
                    fresh if previous == 0 else torch.cat((self.innovation, fresh))
                )
                self.slot_process_noise[previous:] = self.q_min
        return start

    @torch.no_grad()
    def write(self, observations, *, freeze_layout=False, diagnostics=False):
        # Stage the batch, including any new slot. All persistent tensor updates
        # use fresh storage; a numerical failure leaves the original state intact.
        trial = copy(self)
        rows = self._rows(observations)
        limit = 0.125 * math.sqrt(
            torch.finfo(rows.dtype).max / (rows.size(1) * max(len(rows), self.capacity))
        )
        if rows.abs().amax() > limit or (
            self.centers is not None and self.centers.abs().amax() > limit
        ):
            raise FloatingPointError(
                "Squared write distances would exceed the float64 working range"
            )
        result = HopfieldGASS.write(
            trial, rows, freeze_layout=freeze_layout, diagnostics=diagnostics
        )
        tensors = (
            trial.centers,
            trial.variances,
            trial.slot_process_noise,
            trial.dispersion,
        )
        if not all(t.isfinite().all() for t in tensors):
            raise FloatingPointError("Nonfinite compatibility write")
        if trial.innovation is not None and not trial.innovation.isfinite().all():
            raise FloatingPointError("Nonfinite directional innovation")
        if (
            trial.shared_displacement is not None
            and not trial.shared_displacement.isfinite().all()
        ):
            raise FloatingPointError("Nonfinite shared displacement")
        self.centers, self.variances, self.slot_process_noise, self.dispersion = tensors
        self.innovation = trial.innovation
        self.shared_displacement = trial.shared_displacement
        self.window_evidence = trial.window_evidence
        return result

    def _retention(self, proposed, reference, dispersion):
        candidate = copy(self)
        candidate.centers = proposed
        before = (self.read(reference) - reference).square().mean()
        after = (candidate.read(reference) - reference).square().mean()
        # Direct distances avoid a spurious nonzero self-distance in the worst-case bound.
        coverage = torch.cdist(
            reference, proposed, compute_mode="donot_use_mm_for_euclid_dist"
        ).amin(1).square().max() / reference.size(1)
        scale = (
            self._spacing().median() if len(reference) > 1 else dispersion[0]
        ).clamp_min(self.variance_floor)
        accepted = bool(
            (after <= before + self.retention[0] * scale)
            & (coverage <= self.retention[1] * scale)
        )
        return accepted, dict(
            reference_before=float(before),
            reference_proposed=float(after),
            coverage_proposed=float(coverage),
            reference_scale=float(scale),
        )

    def _update_prototypes(self, rows, indices, distances, replaced, diagnostics):
        p = self.centers
        residual = distances / rows.size(1)
        if replaced is not None:
            self.dispersion = self.dispersion.clone()
            self.dispersion[replaced] = (
                self._spacing()[replaced] * (0.25 * self.initial_scale)
            ).clamp_min(self.variance_floor)
            if self.innovation_rate is not None:
                self.innovation = self.innovation.clone()
                self.innovation[replaced].zero_()
                self.slot_process_noise[replaced] = self.q_min
        s = self.dispersion
        if len(p) == 1 and s[0] == 0:
            positive = residual[residual > 0]
            if len(positive):
                s = (positive.median() * self.initial_scale).reshape(1)
        q, keys, _ = self._addresses(rows)
        scores = q @ keys.T
        r = ((scores - scores.amax(1, keepdim=True)) * self.write_beta).softmax(1)
        predicted = p
        q_used = self.slot_process_noise
        if self.consensus:
            previous = self.shared_displacement
            # No write forecast exists before first filling the bank. A slot
            # replaced during this write has a younger identity than the forecast.
            if previous.any():
                eligible = torch.ones_like(q_used, dtype=torch.bool)
                if replaced is not None:
                    eligible[replaced] = False
                if self.consensus.mode in ("variance", "both"):
                    q_used = q_used + eligible * (
                        self.consensus.strength * previous.square().mean()
                    )
                if self.consensus.mode in ("prediction", "both"):
                    predicted = p + eligible[:, None] * previous
                    residual = torch.cdist(
                        rows - p[0], predicted - p[0]
                    ).square() / rows.size(1)
        width = s.clamp_min(self.variance_floor)
        if self.uncertainty_aware:
            width = s + self.variances + q_used + self.variance_floor
            if not width.isfinite().all():
                raise FloatingPointError("Nonfinite compatibility width")
        compatibility = torch.exp(-0.5 * residual / width)
        effective = r
        if self.gated:
            effective = r * compatibility
            if self.cutoff:
                effective = effective.masked_fill(compatibility < self.cutoff, 0.0)
        mass = effective.sum(0)
        # Unrestricted soft is the comparison with no evidence rejection.
        active = mass >= self.min_mass if self.gated else mass > 0
        conditional = effective / torch.where(mass > 0, mass, 1.0)
        noise = (conditional * residual).sum(0)
        origin = p[0]
        delta = conditional.T @ (rows - origin) - (predicted - origin)
        prior = self.variances + q_used
        prior = torch.where(prior > 0, prior, noise)
        scale = torch.maximum(prior, noise)
        scale = torch.where(scale > 0, scale, 1.0)
        a, b = mass * (prior / scale), noise / scale
        denominator = torch.where(a + b > 0, a + b, 1.0)
        gain = torch.where(active, a / denominator, 0.0)
        proposed = predicted + gain[:, None] * delta
        if predicted is not p:
            proposed = torch.where(active[:, None], proposed, p)
        if not all(t.isfinite().all() for t in (prior, noise, proposed)):
            raise FloatingPointError("Nonfinite Kalman proposal")
        accepted, guard = True, {}
        if self.retention is not None and active.any():
            accepted, guard = self._retention(proposed, p, s)
        move = proposed - p if accepted else torch.zeros_like(p)
        if accepted:
            self.centers = proposed
            self.variances = torch.where(
                active, prior * (b / denominator), self.variances
            )
            if self.innovation_rate is None:
                self.slot_process_noise = torch.where(
                    active,
                    torch.lerp(self.slot_process_noise, move.square().mean(1), 0.1),
                    self.slot_process_noise,
                )
            update_s = (mass >= self.min_mass) & ((s > 0) | (noise > 0))
            self.dispersion = torch.where(
                update_s,
                torch.lerp(s, noise, self.dispersion_rate).clamp_min(
                    self.variance_floor
                ),
                self.dispersion,
            )
        if self.innovation_rate is not None and accepted:
            # Only the next write can use this observation's independent drift estimate.
            # Offsets and responsibilities refer to the pre-Kalman, post-swap bank.
            gross = r.sum(0)
            weighted = r / torch.where(gross > 0, gross, 1.0)
            delta_raw = weighted.T @ (rows - origin) - (p - origin)
            self.innovation = torch.where(
                (gross > 0)[:, None],
                torch.lerp(self.innovation, delta_raw, self.innovation_rate),
                self.innovation,
            )
            next_q = self.q_min + self.innovation.square().mean(1)
            if self.q_max is not None:
                next_q = next_q.clamp_max(self.q_max)
            self.slot_process_noise = torch.where(
                gross > 0, next_q, self.slot_process_noise
            )
        extra = {}
        if self.consensus:
            # Vote against the post-enrollment, pre-prediction centers and addresses.
            # Current observations only influence the NEXT write through this channel.
            if self.consensus.window:
                forecast, evidence, self.window_evidence = accumulate(
                    self.window_evidence,
                    rows,
                    p,
                    r,
                    s,
                    move,
                    replaced,
                    self.consensus,
                    self.variance_floor,
                )
                if not accepted:
                    self.window_evidence = None
                    evidence["reason"] = "veto"
                if diagnostics:
                    evidence["counts"] = evidence["counts"].clone()
            else:
                forecast, evidence = estimate_shared(
                    rows, p, r, s, self.consensus, self.variance_floor
                )
            self.shared_displacement = (
                forecast if accepted else torch.zeros_like(forecast)
            )
            if diagnostics:
                extra["consensus"] = dict(
                    **evidence,
                    previous=previous,
                    forecast=self.shared_displacement,
                    q_used=q_used.clone(),
                )
                # The candidate and forecast may share storage. Diagnostics belong
                # to the caller and must not expose the next write's persistent state.
                self.shared_displacement = self.shared_displacement.clone()
        if diagnostics:
            return dict(
                **extra,
                responsibility=r,
                effective=effective,
                compatibility=compatibility,
                novelty=(1 - effective.sum(1)).clamp(0, 1),
                mass=mass,
                R=noise,
                gain=gain,
                movement=move.norm(dim=1),
                accepted=accepted,
                squared_residual=residual,
                guard=guard,
            )
