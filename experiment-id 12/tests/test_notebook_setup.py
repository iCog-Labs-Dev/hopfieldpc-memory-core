"""Exercise a stale notebook kernel in its own interpreter so imports stay isolated."""
from pathlib import Path
import subprocess
import sys


def test_setup_restores_cached_prototype_initializers():
    subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    import memory_rules
    import hopfieldpc
    from notebook_setup import refresh_training_modules

    reference = torch.randn(128, 8, generator=torch.Generator().manual_seed(5))
    groups = torch.zeros(len(reference), dtype=torch.long)

    def bank(method):
        return memory_rules.Memory(method, reference, groups, partitions=1, capacity=80, seed=3)

    # The cached class and the package export both still have the old signature.
    def old_initialize(self, embeddings, *, seed=0):
        raise AssertionError("Expected the adapter to supply the selected prototypes")

    memory_rules.GlobalDynamicHopfieldBank.initialize_from_embeddings = old_initialize
    del hopfieldpc.gass.GASSBank.initialize_from_prototypes
    del memory_rules.OnlineGASS.initialize_from_prototypes
    try:
        bank("Fixed")
    except TypeError as exc:
        assert "unexpected keyword argument 'prototypes'" in str(exc)
    else:
        raise AssertionError("Failed to reproduce the stale initializer")

    refresh_training_modules()
    assert memory_rules.GlobalDynamicHopfieldBank is hopfieldpc.GlobalDynamicHopfieldBank
    expected = bank("EMA").snapshot()[1]
    for method in ("Fixed", "Dynamic", "GASS", "Recall Adaptive GASS"):
        restored = bank(method)
        assert restored.usage.stats["count"]["final"] == 80
        torch.testing.assert_close(restored.snapshot()[1], expected, rtol=0, atol=0)
