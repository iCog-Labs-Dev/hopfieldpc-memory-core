"""Experiment 11 write arms, including the pre-existing hard and soft baselines."""

from hopfieldpc.gass import CompatibilityGatedHopfieldGASS, HopfieldGASS
from hopfieldpc.gass.compatibility import DEFAULT_INITIAL_SCALE, DEFAULT_WRITE_BETA


ARMS = ("hard", "soft", "gated", "cutoff", "retained", "soft_retained", "legacy_soft")


def bank_for(name, k, beta, initial_scale):
    if name not in ARMS:
        raise ValueError(f"Unknown Hopfield write arm {name}")
    if name in ("hard", "legacy_soft"):
        return HopfieldGASS(k, global_soft_write=name == "legacy_soft")
    return CompatibilityGatedHopfieldGASS(
        k,
        write_beta=beta,
        initial_scale=initial_scale,
        gated=name not in ("soft", "soft_retained"),
        cutoff=0.1 if name == "cutoff" else 0.0,
        retention=(0.01, 0.04) if name in ("retained", "soft_retained") else None,
    )


def add_hopfield_write(parser):
    parser.add_argument(
        "--hopfield-write",
        choices=("baseline", *ARMS),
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
