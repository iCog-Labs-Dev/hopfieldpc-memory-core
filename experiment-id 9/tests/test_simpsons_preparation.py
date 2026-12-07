from importlib import import_module
from zipfile import ZipFile

import numpy as np
from PIL import Image

experiment = import_module("experiment-id 9.experiment")


def test_zip_and_extracted_data_produce_the_same_recall_task(tmp_path):
    source = tmp_path / "extracted"
    # The published archive has two copies of each training frame.
    for train in (
        source / experiment.TRAIN,
        source / experiment.TRAIN / experiment.TRAIN,
    ):
        for label, color in [("bart_simpson", "blue"), ("homer_simpson", "yellow")]:
            (train / label).mkdir(parents=True)
            Image.new("RGB", (80, 40), color).save(train / label / "pic_0000.png")
    test = source / experiment.TEST / experiment.TEST
    test.mkdir(parents=True)
    Image.new("L", (21, 30), 170).save(test / "homer_simpson_10.jpg")
    archive = tmp_path / "simpsons.zip"
    with ZipFile(archive, "w") as output:
        for path in source.rglob("*"):
            if path.is_file():
                output.write(path, path.relative_to(source))

    bundles = []
    for src, destination in [
        (source, tmp_path / "local"),
        (archive, tmp_path / "zipped"),
    ]:
        experiment.prepare(src, destination, patterns=None, seed=42)
        with np.load(destination / "simpsons64.npz") as data:
            bundles.append(dict(data))
        with Image.open(destination / "preview.png") as image:
            image.verify()
    for key in bundles[0]:
        np.testing.assert_array_equal(bundles[0][key], bundles[1][key])

    data = bundles[0]
    assert data["classes"].tolist() == ["bart_simpson", "homer_simpson"]
    assert data["train_labels"].tolist() == [0, 1]
    assert data["test_labels"].tolist() == [1]
    assert data["train_images"].shape == (2, 64, 64)
    assert data["train_images"].dtype == np.uint8
    np.testing.assert_array_equal(data["train_images"][:, 0, 0], [29, 226])
    assert data["test_images"].shape == (1, 64, 64)
    assert sorted(data["pattern_indices"]) == [0, 1]
    targets = data["train_images"][data["pattern_indices"]]
    np.testing.assert_array_equal(data["cues"][:, :32], targets[:, :32])
    assert not data["cues"][:, 32:].any()

    png = destination / "png"
    for folder, pixels in [
        ("train/bart_simpson/00000", data["train_images"][0]),
        ("train/homer_simpson/00001", data["train_images"][1]),
        ("test/homer_simpson/00000", data["test_images"][0]),
        ("targets/00000", targets[0]),
        ("targets/00001", targets[1]),
        ("cues/00000", data["cues"][0]),
        ("cues/00001", data["cues"][1]),
    ]:
        with Image.open(png / f"{folder}.png") as image:
            assert image.format == "PNG" and image.mode == "L"
            np.testing.assert_array_equal(np.asarray(image), pixels)

    experiment.prepare(source, destination, patterns=1, seed=7)
    assert [p.name for p in (png / "targets").iterdir()] == ["00000.png"]
    assert [p.name for p in (png / "cues").iterdir()] == ["00000.png"]
