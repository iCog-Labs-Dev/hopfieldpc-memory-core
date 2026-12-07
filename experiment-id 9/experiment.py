"""Prepare 64 x 64 grayscale Simpsons images and fixed half-masked recall cues."""

import argparse
import shutil
import time
import zipfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageOps

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "experiment9_simpsons"
DOWNLOAD_URL = (
    "https://api.kaggle.com/v1/datasets/download/"
    "alexattia/the-simpsons-characters-dataset?datasetVersionNumber=4"
)
SIZE = 64
TRAIN = "simpsons_dataset"
TEST = "kaggle_simpson_testset"
EXTENSIONS = (".jpg", ".jpeg", ".png")


def download_archive(directory):
    archive = directory / "simpsons-v4.zip"
    if archive.is_file():
        return archive
    print(f"Downloading Kaggle v4 (1.16 GB) to {archive}", flush=True)
    with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with (
            urlopen(DOWNLOAD_URL, timeout=90) as response,
            partial.open("wb") as output,
        ):
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if not zipfile.is_zipfile(partial):
            raise ValueError(
                "Kaggle did not return a ZIP. Pass a downloaded archive with --source."
            )
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
    return archive


def image_files(directory):
    return sorted(
        (
            p
            for p in directory.iterdir()
            if p.name.lower().endswith(EXTENSIONS) and p.is_file()
        ),
        key=lambda p: p.name,
    )


def index_images(root):
    """Accept the original archive layout and the same folders after extraction."""
    train_dir, test_dir = root / TRAIN, root / TEST
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise ValueError(f"The dataset root must contain {TRAIN}/ and {TEST}/.")
    # Kaggle v4 repeats the complete training tree under simpsons_dataset/simpsons_dataset.
    if (train_dir / TRAIN).is_dir():
        train_dir = train_dir / TRAIN
    if (test_dir / TEST).is_dir():
        test_dir = test_dir / TEST

    train = []
    for folder in sorted(train_dir.iterdir(), key=lambda p: p.name):
        if folder.is_dir():
            train.extend(
                (p, folder.name, f"{folder.name}/{p.name}") for p in image_files(folder)
            )

    test = []
    for p in image_files(test_dir):
        label, _, number = Path(p.name).stem.rpartition("_")
        if not label or not number.isdecimal():
            raise ValueError(
                f"Expected a test filename like homer_simpson_0.jpg, got {p.name}"
            )
        test.append((p, label, p.name))
    if not train or not test:
        raise ValueError(
            "Expected images in both the training character folders and the test folder."
        )
    return train, test


def convert_split(records, class_ids):
    images = np.empty((len(records), SIZE, SIZE), dtype=np.uint8)
    labels = np.empty(len(records), dtype=np.int64)
    names = []
    for i, (path, label, name) in enumerate(records):
        try:
            with path.open("rb") as stream, Image.open(stream) as original:
                gray = ImageOps.exif_transpose(original).convert("L")
                images[i] = ImageOps.fit(
                    gray, (SIZE, SIZE), method=Image.Resampling.LANCZOS
                )
        except OSError as error:
            raise ValueError(f"Cannot decode {name}: {error}") from error
        labels[i] = class_ids[label]
        names.append(name)
    return images, labels, np.asarray(names)


def save_preview(path, targets, cues):
    count = min(8, len(targets))
    tile, margin, gap = 96, 50, 4
    sheet = Image.new("L", (margin + count * (tile + gap), 2 * (tile + gap) + gap), 255)
    draw = ImageDraw.Draw(sheet)
    for row, (label, images) in enumerate([("Stored", targets), ("Cue", cues)]):
        y = gap + row * (tile + gap)
        draw.text((3, y + tile // 2), label, fill=0)
        for col, pixels in enumerate(images[:count]):
            thumb = Image.fromarray(pixels).resize(
                (tile, tile), Image.Resampling.NEAREST
            )
            sheet.paste(thumb, (margin + col * (tile + gap), y))
    sheet.save(path)


def save_png_rows(directory, images, rows):
    directory.mkdir(parents=True, exist_ok=True)
    for row in rows:
        Image.fromarray(images[row]).save(directory / f"{row:05d}.png")


def rename_export(source, destination):
    # Windows image indexers can hold a newly written PNG open briefly.
    deadline = time.monotonic() + 15
    while True:
        try:
            source.rename(destination)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)


def export_pngs(dataset):
    destination = dataset.parent / "png"
    marker = ".experiment9-export"
    if destination.exists() and not (destination / marker).is_file():
        raise ValueError(f"The PNG export directory is already in use: {destination}")

    with ExitStack() as cleanup:
        # Inherit the dataset folder's permissions when the staged export is published.
        temp = dataset.parent / f".png-export-{uuid4().hex}"
        temp.mkdir()
        cleanup.callback(shutil.rmtree, temp)
        staged = temp / "png"
        with np.load(dataset, allow_pickle=False) as data:
            classes = data["classes"]
            for split in ("train", "test"):
                images = data[f"{split}_images"]
                labels = data[f"{split}_labels"]
                for label_id in np.unique(labels):
                    name = str(classes[label_id])
                    if not name or name == ".." or Path(name).name != name:
                        raise ValueError(f"Invalid character folder name: {name!r}")
                    rows = np.flatnonzero(labels == label_id)
                    save_png_rows(staged / split / name, images, rows)
                if split == "train":
                    targets = images[data["pattern_indices"]]
            cues = data["cues"]
            save_png_rows(staged / "targets", targets, range(len(targets)))
            save_png_rows(staged / "cues", cues, range(len(cues)))

        (staged / marker).touch()
        # Publish a complete tree so smaller reruns cannot leave obsolete images.
        previous = temp / "previous"
        if destination.exists():
            rename_export(destination, previous)
        try:
            rename_export(staged, destination)
        except OSError:
            if previous.exists() and not destination.exists():
                rename_export(previous, destination)
            raise
    print(f"Exported 64 x 64 grayscale PNGs to {destination}.")


def prepare(source, output_dir, patterns, seed):
    if source.is_dir():
        archive = nullcontext(None)
    else:
        archive = zipfile.ZipFile(source)
    with archive as opened:
        root = source if opened is None else zipfile.Path(opened)
        train, test = index_images(root)
        if patterns is None:
            patterns = min(24, len(train))
        if not 1 <= patterns <= len(train):
            raise ValueError(f"--patterns must be between 1 and {len(train)}")
        classes = sorted({label for _, label, _ in train + test})
        class_ids = {label: i for i, label in enumerate(classes)}
        print(
            f"Converting {len(train):,} training and {len(test):,} test images...",
            flush=True,
        )
        train_images, train_labels, train_files = convert_split(train, class_ids)
        test_images, test_labels, test_files = convert_split(test, class_ids)

    indices = np.random.default_rng(seed).choice(
        len(train), size=patterns, replace=False
    )
    targets = train_images[indices]
    cues = targets.copy()
    cues[:, SIZE // 2 :, :] = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = output_dir / "simpsons64.npz"
    with NamedTemporaryFile(dir=output_dir, suffix=".npz", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        np.savez_compressed(
            staged,
            classes=np.asarray(classes),
            train_images=train_images,
            train_labels=train_labels,
            train_files=train_files,
            test_images=test_images,
            test_labels=test_labels,
            test_files=test_files,
            pattern_indices=indices,
            cues=cues,
            seed=seed,
        )
        staged.replace(dataset)
    finally:
        staged.unlink(missing_ok=True)
    save_preview(output_dir / "preview.png", targets, cues)
    print(f"Saved {dataset} and preview.png ({patterns} recall pairs, seed {seed}).")
    export_pngs(dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Local Kaggle ZIP or extracted dataset root."
    )
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--png-from-npz",
        action="store_true",
        help="Export PNGs from the existing simpsons64.npz in --output-dir.",
    )
    parser.add_argument(
        "--patterns", type=int, help="Number of stored images (default: up to 24)."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for selecting stored images."
    )
    args = parser.parse_args()
    if args.seed < 0 or (args.patterns is not None and args.patterns < 1):
        parser.error("--seed must be nonnegative and --patterns must be positive")
    try:
        if args.png_from_npz:
            export_pngs(args.output_dir / "simpsons64.npz")
            return
        args.output_dir.mkdir(parents=True, exist_ok=True)
        source = (
            args.source
            if args.source is not None
            else download_archive(args.output_dir)
        )
        prepare(source, args.output_dir, args.patterns, args.seed)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
