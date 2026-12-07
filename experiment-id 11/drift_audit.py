"""External lineage, write telemetry and recall attribution for paired drift experiments."""

import math
from time import perf_counter

import torch

from compatibility_study import HIST_EDGES, identity_rate, spacing
from drift_validation import make_bank
from hopfield_writes import DRIFT_ARMS
from hopfieldpc.gass import HopfieldGASS


def persistent(bank):
    state = list(vars(bank).values())
    evidence = getattr(bank, "window_evidence", None)
    if evidence is not None:
        state.extend(vars(evidence).values())
    return sum(
        v.numel() * v.element_size() for v in state if isinstance(v, torch.Tensor)
    )


def weights(bank, cue):
    q, keys, beta = bank._addresses(cue.double())
    sim = q @ keys.T
    return (beta * (sim - sim.amax(1, keepdim=True))).softmax(1)


def subset_mean(values, mask):
    return float(values[mask].double().mean()) if mask.any() else None


def recall_parts(pred, targets, survivors):
    correct = torch.cdist(pred.double(), targets.double()).argmin(1) == torch.arange(
        len(targets)
    )
    return dict(
        all=float(correct.double().mean()),
        surviving=subset_mean(correct, survivors),
        evicted=subset_mean(correct, ~survivors),
        mse=float((pred - targets).square().mean()),
    )


def lineage_recall(bank, initial, births, survivors, cue):
    # E has each slot's most recently enrolled vector. The next hybrid changes
    # values only. The last change adopts the current bank's Hopfield addresses.
    reference = HopfieldGASS(len(initial))
    reference.write(initial)
    baseline = reference.read(cue)
    reference.centers = births
    w = weights(reference, cue)
    actual_w = weights(bank, cue)
    stages = (
        baseline,
        (w @ births).to(cue),
        (w @ bank.centers).to(cue),
        bank.read(cue),
    )
    result = {
        key: recall_parts(p, initial, survivors)
        for key, p in zip(
            (
                "initial",
                "birth_addresses_and_values",
                "birth_addresses_final_values",
                "actual",
            ),
            stages,
        )
    }
    result["own_slot_wins_surviving"] = subset_mean(
        actual_w.argmax(1) == torch.arange(len(initial)), survivors
    )
    return result


class Observer:
    """Holds analysis-only identities and snapshots outside the bank."""

    def __init__(
        self, arm, layout, anchors, settings, probe, consensus=None, record_votes=False
    ):
        self.bank = make_bank(arm, len(anchors), settings, consensus=consensus)
        self.bank.write(anchors)
        if len(self.bank.centers) != len(anchors):
            raise ValueError("Controlled experiments require distinct anchors")
        self.anchors, self.probe = anchors, probe
        self.layout = layout
        self.births = self.bank.centers.clone()
        self.survives = torch.ones(len(anchors), dtype=torch.bool)
        self.path = torch.zeros(len(anchors), dtype=torch.float64)
        self.events, self.trace = [], []
        self.n = self.steps = 0
        self.elapsed = self.scoring = self.effective = 0.0
        self.hist = torch.zeros(len(HIST_EDGES) + 1, dtype=torch.int64)
        self.bounds = torch.tensor(HIST_EDGES, dtype=torch.float64)
        self.last = {}
        self.vote_reasons = {}
        self.support_sum = 0.0
        self.vote_trace = [] if record_votes else None

    def snapshot(self, phase, target=None, data=None):
        b = self.bank
        result = dict(
            step=self.steps,
            phase=phase,
            count_surviving=int(self.survives.sum()),
            old_cue_id=identity_rate(b.read(self.probe), self.anchors),
            **spacing(b.centers),
            P=b.variances.tolist(),
            Q=b.slot_process_noise.tolist(),
            S=None if getattr(b, "dispersion", None) is None else b.dispersion.tolist(),
        )
        if self.anchors.size(1) <= 8:
            result["centers"] = b.centers.tolist()
        if target is not None:
            result["target"] = target.tolist()
            result["slot_tracking_mse"] = float((b.centers[0] - target).square().mean())
            result["target_read_mse"] = float((b.read(target) - target).square().mean())
            result["source_slot_displacement"] = float(
                (b.centers[0] - self.anchors[0]).square().mean().sqrt()
            )
            result["rare_anchor_read_mse"] = float(
                (b.read(self.anchors[-1]) - self.anchors[-1]).square().mean()
            )
        if data is not None:
            result.update(self.last)
        self.trace.append(result)

    def write(self, x, phase, sample=False, target=None):
        self.steps += 1
        before = self.bank.centers
        t = perf_counter()
        d = self.bank.write(x, freeze_layout=self.layout == "frozen", diagnostics=True)
        self.elapsed += perf_counter() - t
        self.n += len(x)
        self.effective += float(d["mass"].sum())
        slot = d["replaced"]
        if slot is not None:
            record = d["replacement"]
            self.events.append(
                dict(
                    step=self.steps,
                    phase=phase,
                    slot=slot,
                    original=slot if self.survives[slot] else None,
                    preceding_path_rms=float(self.path[slot]),
                    displacement_from_birth_rms=float(
                        (before[slot] - self.births[slot]).square().mean().sqrt()
                    ),
                    **record,
                )
            )
            self.survives[slot] = False
            self.births[slot] = x[record["candidate_row"]]
            self.path[slot] = 0.0
        self.path += d["movement"] / math.sqrt(x.size(1))
        c = d.get("compatibility")
        if c is not None:
            self.hist += torch.bincount(
                torch.bucketize(c.flatten(), self.bounds), minlength=len(self.hist)
            )
        vote = d.get("consensus")
        if vote is not None:
            reason = vote["reason"]
            self.vote_reasons[reason] = self.vote_reasons.get(reason, 0) + 1
            self.support_sum += vote["fraction"]
            if self.vote_trace is not None:
                row = {
                    k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                    for k, v in vote.items()
                    if k not in ("innovations", "counts", "q_used", "previous")
                }
                row.update(
                    step=self.steps,
                    used_q=float(vote["q_used"].mean()),
                    base_q=float(self.bank.slot_process_noise.mean()),
                    gain=float(d["gain"].mean()),
                    effective_mass=float(d["mass"].sum() / len(x)),
                )
                self.vote_trace.append(row)
        if sample:
            pre = before
            if slot is not None:
                pre = before.clone()
                pre[slot] = self.births[slot]
            r = d["responsibility"]
            gross = r.sum(0)
            origin = pre[0]
            delta = (r / torch.where(gross > 0, gross, 1.0)).T @ (
                x.double() - origin
            ) - (pre - origin)
            delta = torch.where((gross > 0)[:, None], delta, 0.0)
            ema = getattr(self.bank, "innovation", None)
            self.last = dict(
                R=d["R"].tolist(),
                gain=d["gain"].tolist(),
                mass=d["mass"].tolist(),
                innovation_rms=delta.square().mean(1).sqrt().tolist(),
                ema_rms=None if ema is None else ema.square().mean(1).sqrt().tolist(),
                compatibility_mean=None if c is None else c.mean(0).tolist(),
                strongest_compatibility=None
                if c is None
                else float(c.max(1).values.mean()),
            )
            if vote is not None:
                self.last["consensus"] = {
                    k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                    for k, v in vote.items()
                    if k != "innovations"
                }
                self.last["consensus"]["independent_innovation_rms"] = (
                    vote["innovations"].square().mean(1).sqrt().tolist()
                )
            self.snapshot(phase, target, d)

    def result(self, cues):
        bank = self.bank
        t = perf_counter()
        lineage = {
            key: lineage_recall(bank, self.anchors, self.births, self.survives, q)
            for key, q in cues.items()
        }
        self.scoring += perf_counter() - t
        return dict(
            **({"vote_trace": self.vote_trace} if self.vote_trace is not None else {}),
            **(
                {
                    "vote_reasons": self.vote_reasons,
                    "mean_supported_fraction": self.support_sum / self.steps,
                }
                if self.vote_reasons
                else {}
            ),
            steps=self.steps,
            observations=self.n,
            survivors=self.survives.nonzero().flatten().tolist(),
            replacements=self.events,
            trace=self.trace,
            effective_per_row=self.effective / self.n,
            compatibility_histogram=self.hist.tolist() if self.hist.sum() else None,
            histogram_edges=HIST_EDGES,
            lineage=lineage,
            write_seconds=self.elapsed,
            scoring_seconds=self.scoring,
            tensor_bytes=persistent(bank),
        )


def observers(
    initial,
    settings,
    probe,
    *,
    arms=DRIFT_ARMS,
    consensus=None,
    record_votes=False,
    live_arms=None,
):
    return {
        layout + "/" + arm: Observer(
            arm, layout, initial, settings, probe, consensus, record_votes
        )
        for layout in ("live", "frozen")
        for arm in arms
        if layout != "live" or live_arms is None or arm in live_arms
    }
