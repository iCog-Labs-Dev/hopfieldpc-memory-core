import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_mnist
from gass_reader import FrozenGASS, masked_posterior, noise_features
from online_gass import OnlineGASS


def test_default_and_historical_mnist_settings():
    current = run_mnist.parse_args([])
    historical = run_mnist.parse_args(["--profile", "legacy"])
    assert (
        current.epochs,
        current.capacity,
        current.process_noise,
        current.retrieval,
        current.readout,
    ) == (20, 80, "local", "hopfield-corrected", "zero-fill")
    assert (
        historical.epochs,
        historical.capacity,
        historical.process_noise,
        historical.retrieval,
        historical.readout,
    ) == (2, 16, "fixed", "gaussian", "full")
    assert current.output != historical.output


def test_proposal_write_and_drift_use_the_same_observed_cue_responsibilities():
    bank = OnlineGASS(capacity=2, initial_variance=2.0, drift_beta=0.5)
    assert bank.retrieval == "hopfield-corrected" and bank.process_noise == "local"
    p = torch.tensor([[-1.0], [3.0]], dtype=torch.float64)
    bank.centers = p.clone()
    bank.variances = p.new_tensor([0.4, 1.2])
    bank.slot_process_noise = p.new_tensor([0.05, 0.25])
    y, q = p.new_tensor([[-2.0], [1.0]]), p.new_tensor([[2.0], [-1.0]])

    def read(centers):
        weights = (-(q - centers.T).square() / 4).softmax(1)
        return weights, ((weights @ centers - y).square()).mean()

    w, original_loss = read(p)
    m = w.sum(0)
    prior = bank.variances + bank.slot_process_noise
    posterior = 1 / (1 / prior + m / 2)
    moved = p + (posterior / 2)[:, None] * (w.T @ y - m[:, None] * p)
    _, new_loss = read(moved)
    write = bank.observe(y.requires_grad_(), q)
    assert write["selected_loss"] == pytest.approx(original_loss.item())
    assert write["proposed_loss"] == pytest.approx(new_loss.item())
    assert write["accepted"] == bool(new_loss <= original_loss)
    torch.testing.assert_close(write["drift_weights"], w)
    torch.testing.assert_close(
        bank.variances, posterior if write["accepted"] else prior
    )
    torch.testing.assert_close(bank.centers, moved if write["accepted"] else p)
    drift = p.new_tensor([0.2, 3.0])
    next_q = 0.5 * (bank.slot_process_noise + w.T @ drift / m)
    bank.update_process_noise(drift, write)
    torch.testing.assert_close(bank.slot_process_noise, next_q)
    assert not bank.centers.requires_grad


def test_seed_only_and_zero_mass_preserve_local_process_estimates():
    bank = OnlineGASS(process_variance=0.25, drift_beta=1)
    h = torch.tensor([[1.0]])
    assert bank.observe(h, h) is None
    bank.update_process_noise(torch.tensor([4.0]), None)
    assert bank.slot_process_noise.tolist() == [0.25]
    bank.slot_process_noise = torch.tensor([0.25, 0.75], dtype=torch.float64)
    bank.update_process_noise(
        torch.tensor([3.0]),
        {"seeded": 0, "drift_weights": torch.tensor([[1.0, 0.0]]).double()},
    )
    assert bank.slot_process_noise.tolist() == [3.0, 0.75]


def test_frozen_read_fits_from_training_and_tracks_its_own_snapshot():
    rng = torch.Generator().manual_seed(92)
    y = torch.randn(80, 3, generator=rng)
    q, mask = run_mnist.corrupt_with_mask(y, rng, 0.3, 0.2)
    bank = OnlineGASS()
    bank.centers = y[:4].double().clone()
    frozen = FrozenGASS.calibrate(
        bank, y[:30], y[30:], q[30:], mask[30:], zero_fill=True
    )
    state = frozen.state_dict()
    fit, centers = state["fit"], state["centers"]
    w = (-(y[:30, None].double() - centers).square().sum(2) / (2 * bank.R)).softmax(1)
    expected_s = (w[:, :, None] * (y[:30, None].double() - centers).square()).sum(
        0
    ) / w.sum(0)[:, None]
    torch.testing.assert_close(
        fit["diagonal"], expected_s.clamp_min(1e-6 * fit["power"])
    )
    cue = q[:6]
    inferred_noise = (
        (
            noise_features(cue, bank.read(cue), fit["power"]) @ fit["observed_coef"]
        ).clamp_min(0)
        * fit["power"]
    )[:, None, None]
    expected = masked_posterior(
        cue.double(), centers, expected_s, inferred_noise, cue != 0
    ).float()
    bank.centers.add_(500.0)
    torch.testing.assert_close(frozen.read(cue), expected)
    torch.testing.assert_close(
        frozen.read(torch.zeros_like(cue)), centers.mean(0).expand_as(cue).float()
    )
    torch.testing.assert_close(FrozenGASS(**state).read(cue), expected)


@pytest.mark.parametrize("readout", ["zero-fill", "unmasked"])
def test_mnist_proposal_entry_point_and_checkpoint(tmp_path, monkeypatch, readout):
    rng = torch.Generator().manual_seed(12)
    images, labels = torch.rand(43, 1, 28, 28, generator=rng), torch.arange(43) % 10
    monkeypatch.setattr(
        run_mnist,
        "load_mnist",
        lambda _: (images[:35], labels[:35], images[35:], labels[35:]),
    )
    dest = tmp_path / "run.json"
    cli = [
        "--task",
        "classification",
        "--epochs",
        "1",
        "--batch-size",
        "8",
        "--threads",
        "1",
        "--output",
        str(dest),
    ]
    if readout == "unmasked":
        cli += ["--readout", readout, "--compare-hopfield-gass", "--global-soft-write"]
    run_mnist.main(cli)
    report = json.loads(dest.read_text())
    config, row = report["config"], report["tasks"]["classification"]
    assert (
        config["profile"],
        config["process_noise"],
        config["retrieval"],
        config["capacity"],
        config["readout"],
    ) == ("proposal", "local", "hopfield-corrected", 80, readout)
    assert row["stream"]["prewrite_mse"] == row["stream"]["prewrite_corrupted_mse"]
    ckpt = torch.load(dest.parent / row["checkpoint"], weights_only=True)
    reader = FrozenGASS(**ckpt["readers"]["local"])
    assert reader.zero_fill == (readout == "zero-fill")
    assert (
        ckpt["write_variances"]["local"]["Q_j"].tolist()
        == row["history"][-1]["slot_Q_end"]
    )
    model = run_mnist.DigitModel("classification", ckpt["dim"])
    model.load_state_dict(ckpt["model"])
    held_out = run_mnist.evaluate(
        model, reader, (images[35:], labels[35:]), run_mnist.parse_args(cli)
    )
    assert held_out == row["held_out"]
    if readout == "unmasked":
        restored = run_mnist.HopfieldGASS.from_state_dict(ckpt["hopfield_gass"])
        assert config["global_soft_write"] is True and restored.global_soft_write
        measured = run_mnist.evaluate(model, restored, (images[35:], labels[35:]), run_mnist.parse_args(cli))
        assert measured == row["hopfield_gass"]["held_out"]


def test_compatibility_observer_checkpoint_from_normal_training_entry_point(tmp_path, monkeypatch):
    g = torch.Generator().manual_seed(9)
    x = torch.rand(40, 1, 28, 28, generator=g)
    y = torch.arange(40) % 10
    monkeypatch.setattr(run_mnist, "load_mnist", lambda _: (x[:32], y[:32], x[32:], y[32:]))
    output = tmp_path / "gated.json"
    run_mnist.main(["--hopfield-write", "gated", "--task", "autoencoder", "--capacity", "4",
                    "--epochs", "1", "--batch-size", "8", "--threads", "1", "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["config"]["compare_hopfield_gass"]
    row = report["tasks"]["autoencoder"]
    state = torch.load(tmp_path / row["checkpoint"], weights_only=True)["hopfield_gass"]
    restored = run_mnist.HopfieldGASS.from_state_dict(state)
    assert restored.gated and restored.dispersion.shape == (4,)
