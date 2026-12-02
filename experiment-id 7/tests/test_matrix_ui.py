"""Experiment 7 launcher dispatch, switching, fitting and epoch-snapshot boundaries."""
from pathlib import Path
import runpy
import sys

import pytest
import torch

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))
import matrix_ui
from marc_mnist.fashion import FASHION_MNIST
from matrix_ui_model import MATRIX_LABELS
from mnist_reconstruction.data import MNIST
from warmup_readers import LocalAffineReadout


def test_both_launchers_select_dataset_and_reader(monkeypatch):
    selected = []
    monkeypatch.setattr(matrix_ui, "run_comparison", lambda args, ui_type: selected.append(
        (args.dataset, args.reader, args.gass.beta_r, ui_type)))
    for prefix, reader in (("mnist", "similarity"), ("fashion", "matrix_keys_learned")):
        path = EXPERIMENT / f"{prefix}_autoencoder_ui_gass_proof.py"
        monkeypatch.setattr(sys, "argv", [str(path)] + ([] if reader == "similarity" else ["--reader", reader]))
        runpy.run_path(str(path), run_name="__main__")
    assert selected == [(MNIST, "similarity", 80, matrix_ui.MatrixComparisonUI),
                        (FASHION_MNIST, "matrix_keys_learned", 80, matrix_ui.MatrixComparisonUI)]
    with pytest.raises(SystemExit):
        matrix_ui.parse_args(["--benchmark", "--reader", "matrix_keys_learned"])


@pytest.mark.parametrize("layer,dataset", [("Decoder output", MNIST), ("Encoder bottleneck", FASHION_MNIST)])
def test_readers_use_the_selected_layer_and_training_window(layer, dataset):
    ui = matrix_ui.MatrixComparisonUI.__new__(matrix_ui.MatrixComparisonUI)
    ui.args = matrix_ui.parse_args(["--initial-memories", "3", "--window-size", "8", "--bank-init", "warm-up"],
                                   dataset=dataset)
    ui.settings = ui.args.gass
    ui.variant_class = ui.readout_variants[layer]
    ui.selected_reader = "local_affine"
    ui.reference = torch.rand(8, 1, 28, 28, generator=torch.Generator().manual_seed(715))
    cfg = ui.config_factory(quick=True, memory_overrides={})
    device = torch.device("cpu")
    arm = ui.create_variant("GASS", cfg, device)
    assert arm.net.dataset is dataset and arm.epoch_readers is None
    cues = arm.training_embeddings(ui.reference[:2], cfg, device)
    torch.testing.assert_close(arm.retrieve_logits(cues), cues)
    arm.finish_bank_epoch(ui.reference, cfg, device, 1, 0.)
    snapshot = arm.epoch_readers
    torch.testing.assert_close(snapshot.clean, arm.training_embeddings(ui.reference, cfg, device))
    assert snapshot.noisy.shape == snapshot.clean.shape and not torch.equal(snapshot.noisy, snapshot.clean)
    keys, values = arm.bank.keys.clone(), arm.bank.values.clone()
    # Exercise the same no-grad path that drives training MSE and the preview.
    with torch.no_grad():
        for reader in MATRIX_LABELS:
            arm.reader_name = reader
            result = arm.retrieve_logits(cues)
            assert result.shape == cues.shape and result.isfinite().all()
            cached = snapshot.cache[reader]
            torch.testing.assert_close(arm.retrieve_logits(cues), result)
            assert cached is snapshot.cache[reader]
        arm.reader_name = "local_affine"
        expected = LocalAffineReadout(snapshot.dice, snapshot.keys, 8, .001, snapshot.bound)(cues)
        torch.testing.assert_close(arm.retrieve_logits(cues), expected)
        outputs, _ = ui.gass_preview(arm, ui.reference[:1], ui.reference[1:2], device)
        decoded = arm.features_to_logits(expected).sigmoid().reshape(2, 1, 28, 28)
        torch.testing.assert_close(torch.cat(outputs), decoded, atol=1e-6, rtol=1e-5)
        arm.reader_name = "similarity"
        torch.testing.assert_close(arm.retrieve_logits(cues), arm.bank.read(cues))
    torch.testing.assert_close(keys, arm.bank.keys)
    torch.testing.assert_close(values, arm.bank.values)
    arm.train_batch_metrics(ui.reference[:3], device)
    arm.finish_bank_epoch(ui.reference, cfg, device, 2, 0.)
    assert arm.epoch_readers is not snapshot and arm.epoch_readers.epoch == 2 and not arm.epoch_readers.cache


def test_idle_selectors_redraw_only_the_latest_request(monkeypatch):
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    try:
        args = matrix_ui.parse_args(["--bank-init", "random", "--initial-memories", "3", "--window-size", "8"])
        ui = matrix_ui.MatrixComparisonUI(root, args)
        ui.reference = torch.rand(8, 1, 28, 28, generator=torch.Generator().manual_seed(12))
        cfg = ui.config_factory(quick=True, memory_overrides={})
        arm = ui.create_variant("GASS", cfg, torch.device("cpu"))
        ui.display_clean, ui.display_noisy = ui.reference[:2], ui.reference[2:4]
        monkeypatch.setattr(ui, "update_images", lambda: None)
        root.update_idletasks()
        ui.family_selector.set("Matrix")
        ui.matrix_selector.set(MATRIX_LABELS["local_affine"])
        ui.family_selector.event_generate("<<ComboboxSelected>>")
        assert arm.reader_name == "local_affine"
        ui.poll_queue()
        ui._idle_job[1].result(timeout=15)
        ui.family_selector.set("Similarity")
        ui.family_selector.event_generate("<<ComboboxSelected>>")
        ui.poll_queue()
        assert "GASS" not in ui.display_generations
        ui._idle_job[1].result(timeout=15)
        ui.poll_queue()
        expected, _ = ui.gass_preview(arm, ui.display_clean, ui.display_noisy, arm.bank.keys.device)
        torch.testing.assert_close(ui.display_generations["GASS"], expected)
        assert "Similarity (dice)" in ui.stability_label.cget("text")
        assert ui.matrix_selector.instate(["disabled"])
    finally:
        root.destroy()
