import copy
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("train_recall")


def test_slot_learning_and_probe_leave_the_other_branch_independent(runner):
    keys, values = torch.eye(24), torch.eye(24).roll(1, 0)
    initial = runner.TrainableJKU(keys, keys)
    branch = copy.deepcopy(initial)
    for epoch in range(1, 21):
        runner.train_epoch(branch, keys, values, epoch)
    assert int(branch.optimizer.state[branch.keys]["step"]) == 80
    assert int(branch.optimizer.state[branch.values]["step"]) == 80
    assert not torch.equal(branch.keys, keys)
    assert not torch.equal(branch.values, keys)
    torch.testing.assert_close(initial.keys, keys)
    torch.testing.assert_close(initial.values, keys)
    assert not initial.optimizer.state
    assert (runner.probe(branch, keys, 20.) - values).square().mean() < (
        runner.probe(initial, keys, 20.) - values).square().mean()
    values_before = branch.values.detach().clone()
    expected = (80 * torch.nn.functional.normalize(keys) @
                torch.nn.functional.normalize(branch.keys.detach()).T).softmax(1) @ branch.values.detach()
    torch.testing.assert_close(runner.probe(branch, keys, 80.), expected)
    torch.testing.assert_close(branch.values, values_before)


def test_native_training_routes_repeated_evidence_and_structure(runner):
    keys = torch.eye(24)
    values = keys.roll(1, 0)
    dynamic, gass = Mock(spec=runner.DynamicMemory), Mock(spec=runner.GassMemory)
    dynamic.bank, gass.bank = Mock(), Mock()
    for epoch in range(1, 21):
        for memory in (dynamic, gass):
            runner.train_epoch(memory, keys, values, epoch)
    assert dynamic.bank.online_update.call_count == 80
    assert gass.bank.online_update.call_count == 4
    assert gass.bank.refine_window.call_count == 76
    assert dynamic.bank.adapt_structure.call_count == gass.bank.adapt_structure.call_count == 20
    for bank in (dynamic.bank, gass.bank):
        assert [call.kwargs["epoch"] for call in bank.adapt_structure.call_args_list] == list(range(1, 21))
    gass.bank.adapt_structure.assert_called_with(keys, values, epoch=20)
