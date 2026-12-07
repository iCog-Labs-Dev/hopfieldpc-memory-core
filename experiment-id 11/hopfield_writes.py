"""Experiment 11 write arms, including the pre-existing hard and soft baselines."""

from hopfieldpc.gass import CompatibilityGatedHopfieldGASS, HopfieldGASS
from hopfieldpc.gass.compatibility import DEFAULT_INITIAL_SCALE, DEFAULT_WRITE_BETA


ARMS = ("hard", "soft", "gated", "cutoff", "retained", "soft_retained", "legacy_soft")
DRIFT_ARMS = (
    "hard",
    "soft",
    "gated",
    "uncertain",
    "innovation",
    "combined",
    "bounded",
    "cutoff",
)
CONSENSUS_ARMS = (
    "hard",
    "soft",
    "gated",
    "combined",
    "bounded",
    "consensus_q",
    "consensus_predict",
)
TEMPORAL_WINDOWS = {"feasible_q": 1, **{f"temporal_q{w}": w for w in (2, 4, 8, 16)}}
TEMPORAL_ARMS = ("hard", "soft", "gated", "combined", "consensus_q", *TEMPORAL_WINDOWS)
WRITE_CHOICES = tuple(
    dict.fromkeys(
        (*ARMS, *DRIFT_ARMS, *CONSENSUS_ARMS, "consensus_both", *TEMPORAL_WINDOWS)
    )
)
TEMPORAL_SETTINGS = dict(
    confidence=0.35, min_distinct=2, min_fraction=0.125, min_power=0.15, max_rho=0.65
)
# Training calibration is reproduced by consensus_study.py --stage tune.
CONSENSUS_SETTINGS = dict(
    confidence=0.95, min_distinct=2, min_fraction=0.625, min_power=0.15, max_rho=0.65
)
# Selected on the training-only grid in drift_validation.py.
DRIFT_SETTINGS = {"rate": 0.2, "lower": 0.001, "upper": 0.1}


def bank_for(name, k, beta, initial_scale, *, drift=None, consensus=None):
    if name not in WRITE_CHOICES:
        raise ValueError(f"Unknown Hopfield write arm {name}")
    if name in ("hard", "legacy_soft"):
        return HopfieldGASS(k, global_soft_write=name == "legacy_soft")
    settings = DRIFT_SETTINGS if drift is None else drift
    independent = name in ("innovation", "combined", "bounded")
    modes = {
        "consensus_q": "variance",
        "consensus_predict": "prediction",
        "consensus_both": "both",
    }
    shared = (
        dict(
            mode=modes[name], **(CONSENSUS_SETTINGS if consensus is None else consensus)
        )
        if name in modes
        else None
    )
    if name in TEMPORAL_WINDOWS:
        shared = dict(
            mode="variance",
            window=TEMPORAL_WINDOWS[name],
            **(TEMPORAL_SETTINGS if consensus is None else consensus),
        )
    return CompatibilityGatedHopfieldGASS(
        k,
        write_beta=beta,
        initial_scale=initial_scale,
        gated=name not in ("soft", "soft_retained"),
        cutoff=0.1 if name == "cutoff" else 0.0,
        retention=(0.01, 0.04) if name in ("retained", "soft_retained") else None,
        uncertainty_aware=name in ("uncertain", "combined", "bounded")
        or shared is not None,
        consensus=shared,
        innovation_rate=settings["rate"] if independent else None,
        q_min=settings["lower"] if independent else 0.0,
        q_max=settings["upper"] if name == "bounded" else None,
    )


def add_hopfield_write(parser):
    parser.add_argument(
        "--hopfield-write",
        choices=("baseline", *WRITE_CHOICES),
        default="baseline",
        help="Write arm for the Hopfield GASS observer. Baseline follows --global-soft-write.",
    )


def selected_bank(args):
    name = args.hopfield_write
    if name == "baseline":
        name = "legacy_soft" if args.global_soft_write else "hard"
    return bank_for(name, args.capacity, DEFAULT_WRITE_BETA, DEFAULT_INITIAL_SCALE)


def arm_suffix(args):
    return "" if args.hopfield_write == "baseline" else "_write_" + args.hopfield_write
