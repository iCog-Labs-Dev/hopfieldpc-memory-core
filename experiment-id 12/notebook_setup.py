"""Refresh the experiment's shared prototype initializers in a running notebook."""
from importlib import reload
import sys


def refresh_training_modules():
    # Reload defining modules before package exports, subclasses and notebook consumers.
    # A previously imported class keeps its old initializer even when its caller is reloaded.
    for name in (
        "hopfieldpc.global_dynamic",
        "hopfieldpc.gass.reference", "hopfieldpc.gass.bank", "hopfieldpc.gass", "hopfieldpc",
        "experiment-id 5.gass.reference", "experiment-id 5.gass.bank", "experiment-id 5.gass",
        "online_gass", "run_mnist",
        "memory_rules", "jku_lookup", "conditional_training", "experiment_report",
    ):
        if name in sys.modules:
            reload(sys.modules[name])
