# Encoder drift and memory retrieval on Fashion-MNIST

Across three seeds, re-encoding the same 80 training examples reduced mean
validation accuracy by 7.27 percentage points at epoch 3 and improved it by
2.07 points at epoch 6. The direction of the effect was consistent across
seeds at both epochs.

![Anchor displacement, EMA validation accuracy and matched exemplar accuracy over six epochs](results/encoder_drift/drift.png)

[Per-seed epoch measurements (CSV)](results/encoder_drift/epochs.csv) ·
[Training and recording](drift_experiment.py) ·
[Metric definitions](../src/hopfieldpc/drift.py)

## Validation protocol

Each seed used 4,000 training and 1,000 disjoint validation images drawn from
the Fashion-MNIST training split. The official test split was never loaded.
The three runs used seeds 0, 1 and 2. Each seed had its own split, initialization,
training order and augmentation stream. All comparisons within a seed shared
the same CNN, current classifier head, validation queries and labels.

The anchor set contained 256 fixed training images, 25 or 26 per class. Each
epoch ended with a clean evaluation-mode pass, with dropout disabled and
BatchNorm statistics held fixed. Relative displacement is the Frobenius norm
of the change in the anchor matrix divided by the reference matrix norm.
The table reports means across seeds. Accuracy columns are percentages.

| Epoch | Displacement from epoch 1 | From previous epoch | Direct CNN | Live EMA | Frozen EMA | Original exemplars | Re-encoded exemplars |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.00% | — | 76.17 | — | — | — | — |
| 2 | 49.27% | 49.27% | 79.47 | 76.33 | 76.33 | 75.07 | 75.07 |
| 3 | 67.34% | 30.89% | 82.63 | 78.03 | 76.30 | 76.50 | 69.23 |
| 4 | 65.66% | 20.73% | 84.70 | 81.57 | 76.87 | 79.07 | 78.67 |
| 5 | 68.55% | 14.42% | 85.10 | 81.43 | 75.60 | 78.10 | 79.10 |
| 6 | 71.04% | 7.44% | 85.73 | 81.83 | 76.27 | 78.73 | 80.80 |

By epoch 6, the mean cosine similarity to epoch 1 was still 0.935 while the
mean embedding norm had increased by 3.96. The 71.04% displacement includes
changes in magnitude. It does not measure how many queries switched classes
or how much a rotation alone can correct.

## Memory comparisons

### Online and frozen EMA banks

The exponential moving average (EMA) bank first covered all classes at epoch 2
for all seeds. The experiment froze a copy at that point while the live bank
continued to admit and merge embeddings. At epoch 6 the live bank led the copy by
5.57 points and trailed the direct CNN by 3.90 points. Continued writes change
slot counts and contents as well as the age of the stored embeddings. This
comparison cannot isolate drift.

### Fixed exemplars

A separate bank held eight fixed training examples per class, disjoint from
the anchors. From epoch 2 onward, the experiment compared their epoch-2
embeddings with embeddings computed by the current encoder. Both reads used
the epoch-1 training center, centered cosine scores, one retrieval step,
β = 5 and a weighted sum of raw values. The measured effect applies to
individual exemplars. A merged EMA prototype can represent multiple images.

| Seed | Refresh gain at epoch 3 (pp) | Refresh gain at epoch 6 (pp) | Epoch 6 live EMA | Frozen EMA | Active slots | Slots with zero writes in epoch 6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | −3.3 | +3.3 | 82.3% | 74.7% | 68 | 41 |
| 1 | −13.0 | +0.3 | 81.6% | 77.2% | 74 | 43 |
| 2 | −5.5 | +2.6 | 81.6% | 76.9% | 73 | 48 |

## Offline alignment of stored embeddings

Scaled Procrustes reduced mean embedding RMSE by **30.7%** on the 80 exemplars
held out of the fit. With the warm-up center, mean validation accuracy for the
frozen EMA bank fell from 76.26% to 68.79%. The drop occurred in all 12
comparisons. Updating only the retrieval center improved accuracy in all 12,
with a mean gain of **3.52 percentage points**.

For each seed, the [replay](alignment_replay.py) fits a separate map from
epoch 2 to each of epochs 3–6 using 256 paired training anchors. It applies
the map to two independent copies of stored vectors, the epoch-2 exemplars
and the epoch-2 EMA snapshot. The validation queries and classifier come
from the target epoch. Replaying the unmodified banks must reproduce the
saved predictions exactly before scoring the transformations.

The [solver](../src/hopfieldpc/alignment.py) fits
`T(x) = s (x − μ_old) R + μ_new` for row vectors. Both means come from
the paired anchors. Translation fixes the scale to one and the matrix to
identity. The scale control estimates a positive scale with the identity
matrix. Orthogonal Procrustes estimates an orthogonal matrix with unit
scale, allowing reflections. Scaled Procrustes fits both quantities jointly.

The table averages [per-seed, per-epoch measurements](results/encoder_drift/alignment.csv)
with equal weight. RMSE compares mapped exemplars with their actual target
embeddings. All accuracy columns use clean validation images. The two center
choices are the epoch-1 training mean and the current mean of the 256 anchors.

| Map | Exemplar RMSE | Exemplars, warm-up center | Exemplars, current center | Frozen EMA, warm-up center | Frozen EMA, current center |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 0.3806 | 78.10% | 79.15% | 76.26% | 79.78% |
| Translation | 0.3414 | 78.12% | 79.00% | 68.08% | 69.93% |
| Translation and scale | 0.3058 | 78.46% | 79.41% | 69.82% | 72.43% |
| Orthogonal Procrustes | 0.3078 | 77.24% | 78.18% | 67.63% | 69.08% |
| Scaled Procrustes | 0.2637 | 77.58% | 78.69% | 68.79% | 70.39% |

The center comparison was added after inspecting the warm-up results. It is
exploratory. Centering changes the cosine scores while leaving stored values
intact. A transformation changes both the scores and the values passed to the
classifier. EMA slots also mix augmented training examples from different
optimizer steps, whereas the anchors are clean evaluation-mode embeddings
from a single checkpoint. The replay measures frozen snapshots and cannot
establish how an online update changes subsequent writes.

## Scope and limitations

At epoch 6, 132 of 215 active EMA slots across the three runs received no
writes. A slot's last write identifies its most recent update, but gives no
direct measure of how much older information it retains. These results cover
three training subsets and clean validation images only.

## Reproduction

Run from the repository root using the project virtual environment and cached
Fashion-MNIST training data. The runs used PyTorch 2.15.0+cu132, Python 3.12.3
and three CPU threads. The recorder rejects existing seed directories
to prevent overwriting previous measurements.

```bash
.venv/bin/python "experiment-id 2/drift_experiment.py" \
  --seeds 0 1 2 --epochs 6 --anchors 256 --train-size 4000 --val-size 1000 \
  --threads 3 --output runs/drift_reproduction

.venv/bin/python "experiment-id 2/drift_report.py" runs/drift_reproduction \
  --output runs/drift_reproduction/summary

.venv/bin/python "experiment-id 2/alignment_replay.py" runs/drift_reproduction \
  --output runs/drift_reproduction/summary/alignment.csv

OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_drift.py \
  tests/test_alignment.py tests/test_online_and_updates.py "experiment-id 2/tests"
```

The training configuration comes from Experiment 2 with a 64-dimensional
encoder output, one warm-up epoch, an 80-slot capacity and EMA alpha 0.1.
Epoch 1 initializes the center. Blank readings indicate the memory was
unavailable. The training objective and admission decisions remain unchanged.

Repeating the experiment with the same seeds reproduced all 18 epoch records
exactly, excluding elapsed time. Replaying the saved validation embeddings and
classifier parameters reproduced every recorded validation prediction.

Each seed directory contains a cumulative `metrics.json` and one
`epoch_NN.pt` file per epoch. The JSON includes split-local reference IDs,
configuration, timing, paired prediction counts, and per-slot age, idle epochs
and write counts. Tensor files include anchor and exemplar embeddings, active
bank values and IDs, center, validation embeddings and labels, classifier
parameters and predictions. These support offline read comparisons. They do
not contain the encoder or optimizer needed to resume training.
Raw run directories are ignored by Git. The CSV stores accuracy and relative
displacement as fractions. The plot and tables use percentages.
