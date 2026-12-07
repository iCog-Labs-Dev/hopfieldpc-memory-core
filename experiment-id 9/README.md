# Experiment 9 · Simpsons image recall

Prepare the Simpsons character images as 64 × 64 grayscale patterns. Each recall cue shows the upper half of a stored image. The task is to recover that exact image, even when the bank contains other frames of the same character. [Kaggle dataset](https://www.kaggle.com/datasets/alexattia/the-simpsons-characters-dataset) · [JKU grayscale recall example](https://ml-jku.github.io/hopfield-layers/#new-energy-function-for-continuous-valued-patterns-and-states)

The recall benchmark measures both completion of the saved images and recall of freshly assigned cue–value pairs. [Results](RESULTS.md) · [Grayscale reconstructions](results/completions.png)

## Prepare the images

From the repository root, run the script with NumPy and Pillow installed. The first run downloads the public v4 ZIP (1.16 GB) into `data/experiment9_simpsons/`. Later runs reuse it.

```powershell
python -m pip install "numpy>=1.24" "Pillow>=9.1"
python "experiment-id 9/experiment.py"
```

If you already have the Kaggle ZIP or the extracted folder containing both `simpsons_dataset/` and `kaggle_simpson_testset/`, pass its path. For example, this prepares a larger bank in a separate directory.

```powershell
python "experiment-id 9/experiment.py" --source "data/experiment9_simpsons/simpsons-v4.zip" --patterns 100 --seed 7 --output-dir "data/simpsons100"
```

The prepared v4 dataset has 20,933 training images and 990 test images across 42 characters. The script keeps the published splits and reads one copy of the duplicated training tree. It converts each frame to 8-bit grayscale, center-crops to a square and resamples to 64 × 64 with Lanczos.

The default bank contains 24 training images sampled without replacement with seed 42. For each stored image, rows 32 through 63 are set to black in its cue. Open `preview.png` to see up to eight stored images and their aligned cues.

## Browse the PNGs

Each run saves lossless 64 × 64 grayscale PNGs alongside `simpsons64.npz` in the output directory.

| Folder | What a filename means |
| --- | --- |
| `png/train/<character>/` | `00012.png` is row 12 of `train_images`. |
| `png/test/<character>/` | `00012.png` is row 12 of `test_images`. |
| `png/targets/` | `00012.png` is the clean stored image at `train_images[pattern_indices[12]]`. |
| `png/cues/` | `00012.png` is the masked cue for that same target. |

To export from an existing NPZ, run the command below. Each export replaces the generated `png/` tree with the images from that NPZ.

```powershell
python "experiment-id 9/experiment.py" --png-from-npz
```

## Use the same inputs for each method

Load `simpsons64.npz` once and give each method the same bank and cues. This example produces two PyTorch tensors of shape `[24, 4096]` with grayscale values in `[0, 1]`. Query row `i` has bank row `i` as its reconstruction target.

```python
import numpy as np
import torch

with np.load("data/experiment9_simpsons/simpsons64.npz") as data:
    indices = data["pattern_indices"]
    bank = torch.from_numpy(data["train_images"][indices]).flatten(1).float() / 255
    queries = torch.from_numpy(data["cues"]).flatten(1).float() / 255
```

For a classical bipolar Hopfield network, apply the same threshold to both tensors, for example `2 * (bank >= 0.5).float() - 1` and the corresponding expression for `queries`. To score image completion, compare each reconstruction with its target over the missing 2,048 pixels.

The archive also contains `train_images` and `test_images` in `[N, 64, 64]` order, integer `train_labels` and `test_labels` indexing the shared `classes` array, the source filenames `train_files` and `test_files`, and the sampling `seed`. The official test frames are available separately for held-out evaluations.

## Run the recall comparison

Run these commands in PowerShell from the repository root with the project environment active. Experiment 9 uses the same pinned JKU dependency as Experiment 8.

```powershell
$env:PYTHONUTF8 = "1"
python -m pip install -r "experiment-id 8/requirements.txt"
python "experiment-id 9/recall.py" --episodes 100 --workers 4 --output-dir "reports/experiment9_recall"
python "experiment-id 9/read_strength.py" --output-dir "reports/experiment9_recall"
python "experiment-id 9/recall.py" --episodes 100 --workers 4 --swap-read-beta 80 --output-dir "reports/experiment9_recall"
python -m pytest -q "experiment-id 9/tests"
```

Both runners read the prepared NPZ. The main runner produces measurements and a contact sheet showing the first six saved images in bank order. The auxiliary runner varies read sharpness on the saved bank after all writes have finished. The follow-up with `--swap-read-beta 80` repeats the held-out episodes with the same writes and changes only the probe temperature. Its output is `recall_beta80.json`.

**Saved images.** Read the masked cues from the NPZ and score the bottom 2,048 grayscale pixels against their original frames. After warming up on 48 unrelated training frames, each system gets the 24 saved frames once, in order. A second diagnostic initializes the lookups directly from the 24 saved pairs to measure reading with the patterns already present. Dynamic's k-means initializer requires more observations than slots, so this diagnostic repeats each pattern equally.

**Held-out associations.** In each of 100 episodes, sample 112 distinct official test frames without replacement. Use one pool of 56 top halves as cues and a disjoint pool of 56 bottom halves as values, paired by random order. Exclude duplicate or all-black halves and exact overlaps with the prepared patterns and warm-up. The first 24 pairs are the scored associations. Branches A and B share their first 22 writes. Swap the last two values in B, leaving the write order and cues identical. Then give both branches 0, 8 and cumulatively 32 unrelated writes. Probe with the original tops and with a central 16 × 32 rectangle blacked out in the visible top. Every probe is read-only.

**Systems.** All systems have a 24-slot limit. The external JKU memory appends each raw cue–value pair, overwrites the oldest slot when full, and calls the authors' parameter-free `Hopfield` module using normalized top halves as keys and queries and raw bottom halves as values. Nearest-cue uses the same storage with a hard cosine match. The no-write control holds its initial external JKU memory fixed. Dynamic writes the concatenated image halves with its self-calibrated online update and reads by cosine on the top coordinates only. GASS writes top → bottom with its native safeguarded cosine/squared-loss update and reads with its learned mixture weights. The primary soft read uses β = 20 throughout. Dynamic retains its automatic write temperature and GASS uses write β = 20. There is one online update per presented pair, with no replay or epoch-end structural editing. The local banks initialize from all 48 warm-up frames. FIFO retains the most recent 24. The slot limit matches the number of stored associations, while the implementations use different amounts of auxiliary state.

**Scoring.** The evaluator identifies the nearest of the original 24 bottom halves by pixel mean squared error (MSE). A strict swap success requires both exchanged cues to retrieve their assigned bottom in both branches, four correct identifications per episode. Overall top-1 accuracy averages all 24 cues in both branches. Uniform guessing has expected top-1 accuracy of 1/24. After 32 additional writes, FIFO has evicted all 24 scored associations in both branches.

## Train each memory for 20 epochs

```powershell
python "experiment-id 9/train_recall.py" --epochs 20 --episodes 100 --workers 4 --output-dir "reports/experiment9_recall"
```

Add `--trial-dir "reports/experiment9_recall/trials"` to save individual episodes as they finish.

One epoch presents all 24 cue–bottom pairs once, in the same order, in four batches of six. Each memory gets 480 pair presentations per branch. Each episode starts again from the unrelated warm-up frames. The two branches train independently on their respective assignments for all 20 epochs. This measures how well repeated practice stores the associations. The scorer probes the training cues and their additionally masked versions. The test frames supply the episode pairs, and the measured task is recall of the pairs that were presented.

| System | How it uses the 20 passes |
|---|---|
| JKU with external FIFO | Each presentation copies the raw key and value into the next slot. Its static reader has zero learned parameters. |
| JKU with gradient-trained slots | The same official cosine/softmax reader starts with the FIFO arm's warm keys and values. Adam updates only the 24 key vectors and 24 value vectors through the bottom-pixel MSE, with learning rate 0.01. There are 98,304 trainable scalars, four steps per epoch, and no classifier or trainable projection. |
| Dynamic | Each batch updates joint top-and-bottom prototypes. The native structural update receives all 24 training pairs after each epoch. Retrieval uses the top half. |
| GASS | Epoch 1 uses fresh-observation updates. Each later pass refines the same evidence. The native structural update receives all 24 training pairs after every epoch. |
| Nearest cue and no-write controls | Nearest uses the FIFO write schedule and hard cosine lookup. The no-write control holds the warm-up memory fixed through all 20 passes. |

Training uses the original read setting β = 20. Probes use β = 20 and 80 on the same learned state. After epoch 20, the 8 and 32 distractor conditions present each additional pair once using the respective online write rule. For the gradient-trained JKU this means one Adam step per distractor with the existing optimizer state. The output `recall_epochs20.json` contains every saved-frame epoch, each paired trial's immediate epoch-1 scores, and all final scores by mask, delay and temperature. The corresponding contact sheet shows the first six saved images and every method's final reconstructions at β = 80.
