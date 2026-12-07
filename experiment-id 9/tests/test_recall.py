import copy
from importlib import import_module

import numpy as np
import torch

recall = import_module("experiment-id 9.recall")


def test_jku_static_read_and_fifo_swap():
    keys = torch.eye(recall.SLOTS)
    values = keys.roll(5, 0)
    memory = recall.ExternalMemory("jku", keys, values)
    assert sum(p.numel() for p in memory.reader.parameters()) == 0
    expected = (recall.BETA * recall.cosine(keys, keys)).softmax(1) @ values
    torch.testing.assert_close(memory.read(keys), expected)
    other = copy.deepcopy(memory)
    other.write(keys[0], values[1])
    torch.testing.assert_close(memory.read(keys), expected)
    assert (other.read(keys[:1]) - values[1:2]).abs().max() < 1e-5


def test_swap_requires_both_associations_and_disappears_after_fifo_eviction():
    rng = np.random.default_rng(17)
    frames = rng.integers(0, 256, (112, 64, 64), dtype=np.uint8)
    warm = recall.halves(rng.integers(0, 256, (24, 64, 64), dtype=np.uint8))
    base = {name: recall.ExternalMemory(name, *warm) for name in ("nearest", "no_write")}
    result = recall.episode(base, frames, np.arange(len(frames)), 23)["systems"]
    initial = result["nearest"]["top_0"]
    assert initial["both_cues_follow_swap"] and initial["correct"] == 48
    assert initial["bottom_mse"] == 0
    assert result["nearest"]["top_8"]["both_cues_follow_swap"]
    assert result["nearest"]["top_32"]["cues_follow_swap"] == 0
    assert all(row["cues_follow_swap"] == 0 for row in result["no_write"].values())


def test_sharper_probe_restores_the_gass_write_configuration():
    rng = np.random.default_rng(518)
    keys, values = recall.halves(rng.integers(0, 256, (48, 64, 64), dtype=np.uint8))
    memory = recall.GassMemory(keys, values)
    control = copy.deepcopy(memory)
    with recall.read_at(memory, 80.) as sharp:
        assert sharp.bank.cfg.beta_r == 80
        sharp.read(keys[:2])
    assert memory.bank.cfg == control.bank.cfg
    memory.write(keys[0], values[1])
    control.write(keys[0], values[1])
    for key, tensor in memory.bank.state_dict().items():
        assert torch.equal(tensor, control.bank.state_dict()[key])
