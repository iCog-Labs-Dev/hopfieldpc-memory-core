"""Shared Experiment 7 MNIST and Fashion-MNIST retrieval UI."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk

# The earlier UI and dataset adapters live in sibling experiment directories.
experiment6 = str(Path(__file__).resolve().parents[1] / "experiment-id 6")
if experiment6 not in sys.path:
    sys.path.append(experiment6)

from marc_mnist.cli import reconstruction_parser
from gass_comparison_cli import parse_comparison_args, run_comparison
from marc_mnist.ui import GASSComparisonUI
from mnist_reconstruction.data import MNIST
from matrix_ui_model import BottleneckMatrixGASSVariant, MATRIX_LABELS, MatrixGASSVariant


class MatrixComparisonUI(GASSComparisonUI):
    variant_class = MatrixGASSVariant
    readout_variants = {"Decoder output": MatrixGASSVariant, "Encoder bottleneck": BottleneckMatrixGASSVariant}

    def __init__(self, root, args):
        super().__init__(root, args)
        root.title(f"Experiment 7 — GASS retrieval on {self.dataset.name}")
        self.active_gass = None
        self.selected_reader = args.reader
        self._selection_version = 0
        self._pending_idle_preview = False
        self._idle_job = None
        self._preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gass-preview")
        root.bind("<Destroy>", self._close_preview_pool, add="+")

        row = ttk.Frame(self.preview_controls.master)
        row.pack(fill=tk.X, after=self.preview_controls, pady=(2, 2))
        ttk.Label(row, text="GASS retrieval").pack(side=tk.LEFT, padx=(8, 3))
        self.reader_family = tk.StringVar(value="Similarity" if args.reader == "similarity" else "Matrix")
        self.family_selector = ttk.Combobox(row, textvariable=self.reader_family, values=("Similarity", "Matrix"),
                                            width=12, state="readonly")
        self.family_selector.pack(side=tk.LEFT)
        ttk.Label(row, text="Matrix variant").pack(side=tk.LEFT, padx=(12, 3))
        self.matrix_variant = tk.StringVar(value=MATRIX_LABELS.get(args.reader, MATRIX_LABELS["matrix_keys_learned"]))
        self.matrix_selector = ttk.Combobox(row, textvariable=self.matrix_variant, values=tuple(MATRIX_LABELS.values()),
                                            width=32, state="readonly" if self.reader_family.get() == "Matrix" else "disabled")
        self.matrix_selector.pack(side=tk.LEFT)
        self.family_selector.bind("<<ComboboxSelected>>", self.change_reader)
        self.matrix_selector.bind("<<ComboboxSelected>>", self.change_reader)
        ttk.Label(row, text="Matrix reads use epoch snapshots. Bank updates and MARC use the bank’s Read score.").pack(
            side=tk.LEFT, padx=10)

    def settings_from_controls(self):
        settings = super().settings_from_controls()
        self.active_gass = None
        self._pending_idle_preview = False
        self._selection_version += 1
        return settings

    def create_variant(self, name, cfg, device):
        variant = super().create_variant(name, cfg, device)
        if name == "GASS":
            # A random bank is already available before the first training batch.
            variant.capture_reader_bank(self.reference, cfg, device, 0)
            self.active_gass = variant
            variant.reader_name = self.selected_reader
        return variant

    def change_reader(self, _event=None):
        matrix = self.reader_family.get() == "Matrix"
        self.matrix_selector.configure(state="readonly" if matrix else "disabled")
        self.selected_reader = tuple(MATRIX_LABELS)[self.matrix_selector.current()] if matrix else "similarity"
        self._selection_version += 1
        if self.active_gass is not None:
            self.active_gass.reader_name = self.selected_reader
            self._pending_idle_preview = True

    @staticmethod
    def gass_preview(variant, clean, noisy, device):
        outputs, stability = GASSComparisonUI.gass_preview(variant, clean, noisy, device)
        if variant.bank.ready:
            name = variant.last_reader_name
            source = (f"Similarity ({variant.settings.read_score})" if name == "similarity" else
                      f"{MATRIX_LABELS[name]} (epoch {variant.epoch_readers.epoch} bank)")
            stability = f"{source} · {stability}"
        return outputs, stability

    def _close_preview_pool(self, event):
        if event.widget is self.root:
            self.stop_event.set()
            self._preview_pool.shutdown(wait=False, cancel_futures=True)

    def poll_queue(self):
        super().poll_queue()
        training = self.worker is not None and self.worker.is_alive()
        if self._idle_job is not None:
            version, future = self._idle_job
            if not future.done():
                return
            self._idle_job = None
            if version == self._selection_version and not training:
                try:
                    outputs, self.preview_stability = future.result()
                except Exception as exc:
                    self.status_text.set(f"{type(exc).__name__}: {exc}")
                else:
                    self.display_generations["GASS"] = outputs
                    self.stability_label.configure(text=self.preview_stability)
                    self.update_images()
        if self._pending_idle_preview and not training and self.active_gass is not None and self.display_clean is not None:
            self._pending_idle_preview = False
            # Live training publishes its own previews. Once it stops, reuse exactly
            # the displayed image pair and keep learned-head fitting off the Tk thread.
            future = self._preview_pool.submit(self.gass_preview, self.active_gass, self.display_clean,
                                               self.display_noisy, self.active_gass.bank.keys.device)
            self._idle_job = self._selection_version, future


def parse_args(argv=None, *, dataset=MNIST):
    parser, defaults = reconstruction_parser(dataset, 7)
    parser.add_argument("--reader", choices=("similarity", *MATRIX_LABELS), default="similarity",
                        help="Initial GASS reader in the interactive comparison.")
    args = parse_comparison_args(parser, argv, defaults)
    if args.benchmark and args.reader != "similarity":
        parser.error("--reader selects a UI readout. For the full MNIST matrix benchmark run evaluate_warmup.py.")
    return args


def main(*, dataset=MNIST, argv=None):
    args = parse_args(argv, dataset=dataset)
    return run_comparison(args, ui_type=MatrixComparisonUI)
