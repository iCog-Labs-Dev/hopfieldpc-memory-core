from importlib import import_module

import pytest
import torch
from torch import nn

experiment = import_module("experiment-id 8.experiment")


def test_split_matches_authors_indices_and_latch_rule():
    train, validation = experiment.notebook_split()
    x, y = experiment.sequences(4096, seed=43)
    for tensor, training, held_out in zip((x, y), train, validation):
        assert torch.equal(training, tensor[512:3584])
        assert torch.equal(held_out, torch.cat((tensor[:512], tensor[3584:])))
    symbols = x.argmax(-1)
    assert torch.equal(symbols[:, 0], y.long())
    assert (symbols[:, 1:] >= 2).all()
    test_x, _ = experiment.sequences(4096, seed=44)
    assert not torch.equal(test_x, x)


def test_training_window_preserves_rare_symbols_and_size(monkeypatch):
    monkeypatch.setattr(experiment, "WINDOW", 4)
    order = torch.randperm(32, generator=torch.Generator().manual_seed(7))
    ids = torch.zeros(32, dtype=torch.long)
    ids[order[-2:]] = torch.tensor([1, 2])
    tokens = nn.functional.one_hot(ids, num_classes=experiment.ALPHABET).float().unsqueeze(0)
    reference, slots = experiment.training_reference(tokens, seed=7)
    assert reference.shape == (4, experiment.ALPHABET)
    assert slots == 3
    assert reference.argmax(-1).unique().tolist() == [0, 1, 2]


@pytest.mark.parametrize("system", experiment.SYSTEMS)
def test_scoring_uses_every_sequence_position_and_freezes_memory(system):
    symbols = torch.eye(experiment.ALPHABET)
    lookup = experiment.build_lookup(system, len(symbols), symbols.repeat(3, 1), seed=42)
    head = nn.Linear(experiment.LENGTH * experiment.ALPHABET, 1)
    x, y = experiment.sequences(33, seed=91)  # Includes a one-sequence final minibatch.
    initial = {key: value.clone() for key, value in lookup.state_dict().items()}
    with torch.no_grad():
        independent = []
        for sequence in x:
            if system == "dynamic":
                features, _ = lookup.retrieve(sequence)
            elif system == "gass":
                features = lookup.read(sequence)
            else:
                features = lookup(sequence.unsqueeze(0))
            independent.append(head(features.flatten()))
        scores = torch.cat(independent)
    result = experiment.evaluate(lookup, head, (x, y))
    assert result["count"] == len(y)
    assert result["correct"] == int(((scores > 0) == y.bool()).sum())
    assert result["bce"] == pytest.approx(nn.functional.binary_cross_entropy_with_logits(scores, y).item())
    for key, value in lookup.state_dict().items():
        assert torch.equal(value, initial[key])
