import json
import sys
from copy import deepcopy
from pathlib import Path
from time import monotonic, sleep

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reconstruction_comparison as comparison


@pytest.fixture
def data(monkeypatch):
    all_images = torch.rand(51, 1, 28, 28, generator=torch.Generator().manual_seed(4))
    labels = torch.arange(51) % 10
    splits = all_images[:40], labels[:40], all_images[40:], labels[40:]
    monkeypatch.setattr(comparison, "load_dataset", lambda name, directory: splits)
    return splits


@pytest.mark.parametrize("dataset", comparison.DATASETS)
def test_paired_report_and_independent_preview(dataset, data, tmp_path):
    dest = tmp_path / "report.json"
    args = comparison.settings(
        dataset,
        [
            "--epochs",
            "2",
            "--capacity",
            "4",
            "--threads",
            "1",
            "--batch-size",
            "8",
            "--noise",
            "occlusion",
            "--noise-level",
            "0.4",
            "--output",
            str(dest),
        ],
    )
    snapshots = []

    def preview(bank, test, labels, epoch):
        snapshots.append(deepcopy(bank))

    model, _, _, report = comparison.run(args, preview=preview)
    assert report == json.loads(dest.read_text())
    assert set(report["pixel_mse"]) == set(comparison.NAMES)
    assert model.adaptive.process_noise == "local"
    assert model.slots()["EMA"] == model.slots()["Fixed"] == 4
    assert not torch.equal(
        next(snapshots[0].model.parameters()), next(model.model.parameters())
    )
    _, _, images, _ = data
    rngs = model.evaluation_generators()
    errors = {name: [] for name in comparison.NAMES}
    for x in images.split(args.batch_size):
        noisy, outputs = model.outputs(x, args.noise, args.noise_level, *rngs)
        assert ((noisy == 0).flatten(1).sum(1) == 11**2).all()
        torch.testing.assert_close(
            outputs[comparison.ADAPTIVE][1],
            model.model.head(model.reader.read(model.model.encoder(noisy))),
        )
        torch.testing.assert_close(
            outputs[comparison.HOPFIELD_GASS][1],
            model.model.head(model.hopfield_gass.read(model.model.encoder(noisy))),
        )
        torch.testing.assert_close(
            outputs["Direct"][0], model.model.head(model.model.encoder(x))
        )
        for name, panels in outputs.items():
            errors[name].append(
                torch.stack([(p - x).square().flatten(1).mean(1) for p in panels], 1)
            )
    for name, batches in errors.items():
        actual = torch.cat(batches).double().mean(0)
        assert list(report["pixel_mse"][name].values()) == pytest.approx(
            actual.tolist()
        )
        if name != comparison.ADAPTIVE:
            for view in comparison.VIEWS:
                difference = report["adaptive_minus_comparator"][name][view]
                assert difference["delta"] == pytest.approx(
                    report["pixel_mse"][comparison.ADAPTIVE][view]
                    - report["pixel_mse"][name][view]
                )


@pytest.mark.parametrize("dataset", comparison.DATASETS)
def test_ui_worker_preview_and_results(dataset, data, tmp_path):
    tk = pytest.importorskip("tkinter")
    from reconstruction_ui import ComparisonUI

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    try:
        args = comparison.settings(
            dataset,
            [
                "--epochs",
                "2",
                "--capacity",
                "4",
                "--threads",
                "1",
                "--output",
                str(tmp_path / "comparison.json"),
            ],
        )
        ui = ComparisonUI(root, args)
        assert set(ui.galleries) == set(comparison.NAMES[1:])
        soft = dataset == "MNIST"
        assert ui.write_mode.get() == "Bank defaults"
        ui.write_mode.set("Global soft" if soft else "Winner only")
        if soft:
            ui.hopfield_arm.set("cutoff")
        ui.start()
        deadline = monotonic() + 60
        while ui.last_report is None and monotonic() < deadline:
            root.update()
            if not ui.worker.is_alive() and ui.queue.empty():
                break
            sleep(0.02)
        assert ui.last_report is not None, ui.status_text.get()
        assert ui.last_report["global_soft_write"] is soft
        assert ui.snapshot.hopfield_gass.global_soft_write is soft
        assert ui.snapshot.adaptive.global_soft_write is soft
        if soft:
            assert ui.snapshot.hopfield_gass.cutoff == .1
            assert ui.last_report["hopfield_write"] == "cutoff"
        assert len(ui.scores.get_children()) == len(comparison.NAMES)
        if dataset == "MNIST":
            assert ui.variant_names[:2] == ("Direct", comparison.HOPFIELD_GASS)
            assert next(iter(ui.galleries)) == comparison.HOPFIELD_GASS
            row = ui.scores.get_children()[1]
            assert ui.scores.item(row, "values")[0] == comparison.HOPFIELD_GASS
        assert ui.preview_epoch == 2 and ui.class_name.cget("text")
        ui.noise_level.set("0")
        ui.request_redraw()
        torch.testing.assert_close(ui.display_clean, ui.display_noisy)
        ui.show_stored.set(True)
        ui.update_galleries()
        assert all(
            g.stored_images and g.images and g.show_stored
            for g in ui.galleries.values()
        )
        reopened = ComparisonUI(tk.Toplevel(root), ui.run_args)
        assert reopened.last_report == ui.last_report
        assert len(reopened.scores.get_children()) == len(comparison.NAMES)
    finally:
        root.destroy()
