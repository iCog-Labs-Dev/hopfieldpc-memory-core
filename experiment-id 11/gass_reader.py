"""Training-only calibration and cue-only inference for a frozen Experiment 11 bank."""

import torch
from online_gass import OnlineGASS


def variance_gain(noise, signal):
    # The zero/zero case is a clean cue. Identity takes precedence.
    total = noise + signal
    return torch.where(total > 0, noise / torch.where(total > 0, total, 1.0), 0.0)


def noise_features(cue, read, power):
    z = (cue == 0).double().mean(1)
    m = cue.double().square().mean(1) / power
    v = (cue.double() - read.double()).square().mean(1) / power
    return torch.stack(
        (torch.ones_like(z), z, m, v, z * z, z * m, z * v, m * m, m * v, v * v), 1
    )


def likelihood_weights(residual, signal, obs_var, address_mask):
    variance = signal + obs_var
    terms = residual.square() / variance + variance.log()
    score = -0.5 * torch.where(address_mask[:, None], terms, 0.0).sum(2)
    return score.softmax(1)


def selective_read(q, centers, weights, gain, observed):
    residual = centers - q[:, None]
    denoised = q + (weights[:, :, None] * gain * residual).sum(1)
    return torch.where(observed, denoised, weights @ centers)


def masked_posterior(q, centers, signal, variance, observed):
    weights = likelihood_weights(centers - q[:, None], signal, variance, observed)
    return selective_read(
        q, centers, weights, variance_gain(variance, signal), observed
    )


@torch.no_grad()
def reconstruction_read(
    bank, cue, fit, *, observed=None, observed_variance=None, zero_fill=False
):
    """Frozen inference. An explicit mask or known zero-fill convention enables selective correction.

    observed is a boolean [batch, dimension] tensor. observed_variance, if supplied,
    is the additive variance on surviving coordinates (scalar or [dimension]).
    """
    q = cue.double()
    if observed is None and zero_fill:
        observed = cue != 0
    if observed is not None and (
        observed.shape != cue.shape or observed.dtype != torch.bool
    ):
        raise ValueError(
            "Expected a boolean observed-coordinate mask matching cue.shape"
        )
    if observed_variance is not None:
        if observed is None:
            raise ValueError(
                "Supply an observation mask or a zero-fill convention with observed_variance"
            )
        var = torch.as_tensor(observed_variance, dtype=q.dtype, device=q.device)
        if (
            var.shape not in ((), (q.shape[1],))
            or not torch.isfinite(var).all()
            or (var < 0).any()
        ):
            raise ValueError(
                "Expected a finite nonnegative scalar or per-coordinate observation variance"
            )
    else:
        if observed is not None and not observed.any():
            return bank.centers.mean(0).expand_as(q).to(cue.dtype)
        # The noise fit saw zero-filled cues. A supplied mask can canonicalize any other gap value.
        feature_cue = cue if observed is None else cue.masked_fill(~observed, 0)
        full, weights = bank._retrieve(feature_cue.double(), bank.centers)
        full = full.to(cue.dtype)
        features = noise_features(feature_cue, full, fit["power"])
        if observed is None:
            total = (features @ fit["coef"]).clamp_min(0) * fit["power"]
            gain = variance_gain(total, weights @ fit["slot_signal"])
            return (q + gain[:, None] * (full.double() - q)).to(cue.dtype)
        var = ((features @ fit["observed_coef"]).clamp_min(0) * fit["power"])[
            :, None, None
        ]
    return masked_posterior(q, bank.centers, fit["diagonal"], var, observed).to(
        cue.dtype
    )


def _least_squares(features, target):
    # The rank-revealing SVD driver supports tiny or rank-deficient calibration sets on CPU.
    return torch.linalg.lstsq(features.cpu(), target.cpu(), driver="gelsd").solution.to(
        features.device
    )


@torch.no_grad()
def fit_calibration(bank, reference, targets, cues, observed, batch_size):
    """Estimate S_jk and total/surviving noise predictors from training hidden states."""
    if bank.centers is None or batch_size < 1:
        raise ValueError(
            "A seeded bank and positive calibration batch size are required"
        )
    if (
        targets.shape != cues.shape
        or observed.shape != cues.shape
        or observed.dtype != torch.bool
        or reference.ndim != 2
        or cues.ndim != 2
        or reference.shape[1] != bank.centers.shape[1]
        or cues.shape[1] != reference.shape[1]
        or not len(reference)
        or not len(cues)
    ):
        raise ValueError(
            "Expected nonempty training representations, paired cues and a matching boolean mask"
        )
    centers = bank.centers
    mass = centers.new_zeros(len(centers))
    squared = torch.zeros_like(centers)
    for h in reference.double().split(batch_size):
        _, w = bank._retrieve(h, centers)
        mass += w.sum(0)
        squared += (w[:, :, None] * (h[:, None] - centers).square()).sum(0)
    power = reference.double().square().mean().clamp_min(torch.finfo(torch.float64).eps)
    pooled = squared.sum(0) / mass.sum()
    diag = torch.where(
        mass[:, None] > 0, squared / mass[:, None].clamp_min(1e-300), pooled
    )
    full = torch.cat([bank.read(q) for q in cues.split(batch_size)])
    feat = noise_features(cues, full, power)
    damage = (cues.double() - targets.double()).square()
    total_coef = _least_squares(feat, damage.mean(1) / power)
    n = observed.sum(1)
    keep = n > 0
    observed_coef = torch.zeros_like(total_coef)
    if keep.any():
        observed_target = (damage * observed).sum(1)[keep] / n[keep]
        observed_coef = _least_squares(feat[keep], observed_target / power)
    return {
        "diagonal": diag.clamp_min(1e-6 * power),
        "slot_signal": diag.mean(1),
        "power": power,
        "coef": total_coef,
        "observed_coef": observed_coef,
    }


class FrozenGASS:
    """Independent read-only snapshot. zero_fill declares a deployment convention, not a per-cue mask."""

    def __init__(self, centers, bandwidth, retrieval, fit, *, zero_fill):
        self._bank = OnlineGASS(retrieval=retrieval)
        self._bank.centers = centers.detach().clone()
        self._bank.R = bandwidth
        self._fit = {k: v.detach().clone() for k, v in fit.items()}
        self.zero_fill = zero_fill

    @classmethod
    def calibrate(
        cls,
        bank,
        reference,
        targets,
        cues,
        observed,
        *,
        batch_size=256,
        zero_fill=False,
    ):
        fit = fit_calibration(bank, reference, targets, cues, observed, batch_size)
        return cls(bank.centers, bank.R, bank.retrieval, fit, zero_fill=zero_fill)

    def read(self, cues):
        return reconstruction_read(
            self._bank, cues, self._fit, zero_fill=self.zero_fill
        )

    def state_dict(self):
        return {
            "centers": self._bank.centers,
            "bandwidth": self._bank.R,
            "retrieval": self._bank.retrieval,
            "fit": self._fit,
            "zero_fill": self.zero_fill,
        }
