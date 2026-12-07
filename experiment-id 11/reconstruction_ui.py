"""The shared reconstruction UI with Experiment 11's paired memory readouts."""

import json
import math
import queue
import tkinter as tk
from argparse import Namespace
from copy import deepcopy
from importlib import import_module
from tkinter import ttk

import torch
from PIL import Image
from reconstruction_comparison import (
    ADAPTIVE,
    HOPFIELD_GASS,
    NAMES,
    VIEWS,
    dataset_spec,
    report_path,
    run,
)

# isort: split
from mnist_reconstruction.model import vector_images
from hopfield_writes import WRITE_CHOICES
from mnist_reconstruction.ui import RealtimeAutoencoderUI


class ComparisonUI(RealtimeAutoencoderUI):
    variant_names = NAMES
    write_modes = {"Bank defaults": None, "Global soft": True, "Winner only": False}
    axis_titles = (
        "Clean image",
        "Noisy image",
        "From clean image",
        "From noisy image",
        "From damaged hidden state",
    )
    prototype_description = "Stored bottleneck coordinates."
    config_factory = staticmethod(import_module("experiment-id 4.config").get_config)

    @property
    def dataset(self):
        return dataset_spec(self.args.dataset)

    def __init__(self, root, args):
        if args.dataset == "MNIST":
            self.variant_names = (
                "Direct",
                HOPFIELD_GASS,
                *(name for name in NAMES if name not in ("Direct", HOPFIELD_GASS)),
            )
        self.snapshot = None
        self.labels = []
        self.preview_epoch = 0
        self.last_report = None
        super().__init__(root, args)
        root.title(f"Experiment 11 — {args.dataset} memory comparison")
        self.class_name = ttk.Label(self.preview_controls)
        self.class_name.pack(side=tk.LEFT, padx=8)
        notebook = self.preview_controls.master.master
        write_controls = ttk.Frame(root, padding=(8, 0, 8, 4))
        write_controls.pack(before=notebook, fill=tk.X)
        ttk.Label(write_controls, text="Experiment 11 write responsibility").pack(side=tk.LEFT)
        self.write_mode = ttk.Combobox(write_controls, state="readonly", values=tuple(self.write_modes), width=14)
        self.write_mode.current(tuple(self.write_modes.values()).index(args.global_soft_write))
        self.write_mode.pack(side=tk.LEFT, padx=6)
        ttk.Label(write_controls, text="Hopfield GASS write arm").pack(side=tk.LEFT)
        self.hopfield_arm = ttk.Combobox(write_controls, state="readonly", values=("baseline", *WRITE_CHOICES), width=14)
        self.hopfield_arm.set(args.hopfield_write)
        self.hopfield_arm.pack(side=tk.LEFT, padx=6)
        self.bank_caption = self.bank_header.winfo_children()[0]
        self.show_stored = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self.bank_header,
            text="Show stored coordinates",
            variable=self.show_stored,
            command=self.update_galleries,
        ).pack(anchor=tk.W)
        self.update_galleries()
        metrics = ttk.Frame(notebook, padding=12)
        notebook.add(metrics, text="Held-out comparison")
        self.score_caption = ttk.Label(
            metrics, text="Held-out pixel MSE appears after training."
        )
        self.score_caption.pack(anchor=tk.W, pady=(0, 8))
        columns = ("bank", *VIEWS, "slots")
        self.scores = ttk.Treeview(
            metrics, columns=columns, show="headings", height=len(NAMES)
        )
        for col, title in zip(
            columns,
            (
                "Method",
                "Clean image",
                "Noisy image",
                "Damaged hidden state",
                "Active slots",
            ),
            strict=True,
        ):
            self.scores.heading(col, text=title)
            self.scores.column(
                col, width=170, anchor=tk.W if col == "bank" else tk.CENTER
            )
        self.scores.pack(fill=tk.X)
        path = report_path(args)
        if path.is_file():
            try:
                report = json.loads(path.read_text(encoding="utf8"))
                if (report["dataset"] == args.dataset and set(report["pixel_mse"]) == set(NAMES)
                        and report.get("global_soft_write") == args.global_soft_write
                        and report.get("hopfield_write", "baseline") == args.hopfield_write):
                    self.show_report(report)
                    notebook.select(metrics)
                    self.status_text.set(f"Saved comparison · {path.name}")
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                self.status_text.set(f"Could not load {path.name}: {exc}")

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            options = vars(self.args).copy()
            epochs, lr = int(self.epochs.get()), float(self.learning_rate.get())
            kind, level = self.noise_settings()
            if epochs < 1 or not 0 < lr < math.inf:
                raise ValueError(
                    "Use at least one epoch and a finite positive learning rate."
                )
        except ValueError as exc:
            self.status_text.set(str(exc))
            return
        options.update(epochs=epochs, learning_rate=lr, noise=kind, noise_level=level,
                       global_soft_write=self.write_modes[self.write_mode.get()], hopfield_write=self.hopfield_arm.get())
        self.run_args = Namespace(**options)
        self.snapshot = self.last_report = self.display_clean = self.display_noisy = (
            None
        )
        self.display_generations.clear()
        self.preview_image.configure(values=(), state="disabled")
        for ax in self.axes.flat:
            for artist in list(ax.images):
                artist.remove()
            ax.set_xlabel("")
        self.canvas.draw_idle()
        self.class_name.configure(text="")
        self.preview_controls.master.master.select(self.preview_controls.master)
        self.scores.delete(*self.scores.get_children())
        self.score_caption.configure(text="Held-out pixel MSE appears after training.")
        self.status_text.set(f"Loading {self.dataset.name}")
        super().start()

    def train_worker(self):
        def preview(comparison, test, labels, epoch):
            # Tk can redraw this snapshot while the worker updates the next epoch's banks.
            self.queue.put(
                ("snapshot", (deepcopy(comparison), test, labels.tolist(), epoch))
            )

        try:
            result = run(
                self.run_args,
                stopped=self.stop_event.is_set,
                progress=lambda message: self.queue.put(("status", message)),
                preview=preview,
            )
            self.queue.put(("finished", None if result is None else result[-1]))
        except Exception as exc:  # noqa: BLE001 - render worker failures on the Tk thread
            self.queue.put(("status", f"{type(exc).__name__}: {exc}"))

    def noise_settings(self):
        level = float(self.noise_level.get())
        if not 0 <= level <= 1:
            raise ValueError(
                "Noise level must be between 0 and 1. Occlusion uses a fraction of image width."
            )
        return self.noise_kind.get(), level

    @torch.no_grad()
    def request_redraw(self):
        if self.snapshot is None:
            return
        try:
            kind, level = self.noise_settings()
        except ValueError as exc:
            self.status_text.set(str(exc))
            return
        self.display_noisy, panels = self.snapshot.outputs(
            self.display_clean, kind, level, *self.snapshot.evaluation_generators()
        )
        self.display_generations = {
            k: tuple(image.cpu() for image in images) for k, images in panels.items()
        }
        self.update_images()

    def update_images(self):
        if not self.display_generations:
            return
        super().update_images()
        label = self.dataset.classes[self.labels[self.preview_image.current()]]
        self.class_name.configure(text=f"{label}   ·   Epoch {self.preview_epoch}")

    @torch.no_grad()
    def render_banks(self):
        comparison = self.snapshot
        active = {
            name: (b.mask.nonzero().flatten().tolist(), b.values[b.mask])
            for name, b in comparison.banks.items()
        }
        centers = comparison.adaptive.centers
        active[ADAPTIVE] = (list(range(len(centers))), centers)
        centers = comparison.hopfield_gass.centers
        active[HOPFIELD_GASS] = (list(range(len(centers))), centers)
        for name, (ids, vectors) in active.items():
            gallery = self.galleries[name]
            gallery.stored_images = vector_images(vectors, tuple(ids))
            pixels = (
                (comparison.model.head(vectors.float())[:, 0] * 255)
                .round()
                .byte()
                .cpu()
                .numpy()
            )
            gallery.images = {
                slot: Image.fromarray(image)
                for slot, image in zip(ids, pixels, strict=True)
            }
        self.update_galleries()

    def update_galleries(self):
        stored = self.show_stored.get()
        self.bank_caption.configure(
            text="Stored coordinates · negative is dark, zero is gray, positive is light"
            if stored
            else "Decoded prototype images"
        )
        for gallery in self.galleries.values():
            gallery.show_stored = stored
            gallery.render()

    def show_report(self, report):
        self.last_report = report
        self.scores.delete(*self.scores.get_children())
        for name in self.variant_names:
            scores = report["pixel_mse"][name]
            slots = report["slots_by_epoch"][-1].get(name, "—")
            self.scores.insert(
                "", tk.END, values=(name, *(f"{scores[v]:.5f}" for v in VIEWS), slots)
            )
        condition = report["image_corruption"]
        mode = next(label for label, setting in self.write_modes.items() if setting == report.get("global_soft_write"))
        self.score_caption.configure(
            text=f"Mean pixel MSE on {report['test_images']:,} held-out images · "
            f"{report['epochs']} epochs · seed {report['seed']} · capacity {report['capacity']} · "
            f"{mode} writes · Hopfield {report.get('hopfield_write', 'baseline')} · "
            f"{condition['kind']} {condition['level']:g} · lower is better"
        )

    def poll_queue(self):
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "snapshot":
                    (
                        self.snapshot,
                        self.display_clean,
                        self.labels,
                        self.preview_epoch,
                    ) = payload
                    self.request_redraw()
                    self.render_banks()
                elif kind == "finished":
                    if payload is None:
                        self.status_text.set("Stopped")
                    else:
                        self.show_report(payload)
                        self.status_text.set(
                            "Finished · scores are in Held-out comparison"
                        )
                else:
                    self.status_text.set(payload)
        except queue.Empty:
            pass
        self.root.after(50, self.poll_queue)
