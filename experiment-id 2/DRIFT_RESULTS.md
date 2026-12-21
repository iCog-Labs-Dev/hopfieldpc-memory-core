# Encoder drift and memory retrieval on Fashion-MNIST

This report covers the 4,000-image pilot. The separate
[five-seed evaluation on full training splits](FASHION_MNIST_CENTERING.md)
found similar final accuracy for fixed and adaptive centering at β = 10.

With [independent banks trained at each β](#online-centering-and-retrieval-sharpness),
adaptive centering at β = 10 had the highest final validation accuracy among
memory methods in all three seeds. It averaged **84.60%** with 742 accepted
writes per run. At the same β, fixed centering reached 83.57% and uncentered
cosine reached 83.67%. The direct CNN reached 85.73%.

In the [online comparison](#online-compensation) at β = 5, updating the retrieval
center from 256 training anchors improved final EMA validation accuracy from
81.83% to 83.17%. Using that center only for validation reads reached 83.53%.
Transforming all prototypes with scaled Procrustes reached 80.97%.
The [cosine replay](#cosine-retrieval-with-and-without-centering) found that
the advantage of updating the center depended on retrieval sharpness.
At β = 10, uncentered and fixed-center reads both reached 83.67%.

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

## Online compensation

The [online experiment](online_compensation.py) trains five independent EMA
banks on identical batches from one encoder per seed. Only the direct CNN loss
updates the network. After enrollment, each bank accepts candidates when the
CNN is correct and that bank's prediction is wrong. Changing a bank at the
end of an epoch can therefore change its writes in the next epoch.

All banks covered every class by epoch 2. At the end of epochs 3–6, the
experiment fits scaled Procrustes between consecutive sets of embeddings of
the same 256 training anchors. It records accuracy before and after each
correction. Validation labels never influence the corrections or writes.

| Method | Prototype update at epoch end | Retrieval center |
| --- | --- | --- |
| EMA | None | Epoch-1 training mean |
| Adaptive center | None | Current anchor mean |
| Global | Transform every active slot | Epoch-1 training mean |
| Update-aware | Transform only the surviving share of earlier values | Epoch-1 training mean |
| Combined | Same as update-aware | Current anchor mean |

For a slot with previous value `v` and `k` EMA merges during the epoch, the
[update-aware correction](../src/hopfieldpc/compensation.py) adds
`(1 − α)^k (T(v) − v)` to its current value. This gives the same result as
transforming the previous value and replaying the same accepted merges.
It leaves newly allocated slots untouched. The approximation assumes that
embeddings written during the epoch can stay in their observed coordinates.

![Validation accuracy and accepted writes by epoch for five EMA banks, with direct CNN and read-only controls](results/encoder_drift/online.png)

The **read-only center** control uses the unchanged EMA bank and substitutes
the current anchor mean only when evaluating clean validation queries. It
shares EMA's entire write history. At epoch 6 it gained 1.6, 2.0 and 1.5
percentage points over EMA for seeds 0, 1 and 2. Adaptive centering gained
1.2, 1.4 and 1.4 points and reduced total writes by 10.1% on average.
It trailed EMA for all three seeds at epoch 4.

The table averages the [per-seed measurements](results/encoder_drift/online.csv).
Writes count accepted additions and merges over the entire run. The three
rightmost columns show final validation accuracy integrated over each
corruption grid by the trapezoidal rule and divided by the grid range.
All accuracy and area values are percentages.

| Method | Mean epochs 3–6 | Epoch 6 | Writes | Gaussian | Salt and pepper | Occlusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct CNN | 84.54 | 85.73 | — | 34.19 | 38.65 | 78.45 |
| EMA | 80.72 | 81.83 | 1,636 | 30.37 | 35.14 | 74.29 |
| Adaptive center | 81.51 | 83.17 | 1,470 | 31.99 | 37.36 | 74.86 |
| Global | 75.47 | 80.97 | 2,060 | 30.15 | 34.92 | 74.09 |
| Update-aware | 76.65 | 80.77 | 1,993 | 29.28 | 33.96 | 73.14 |
| Combined | 78.55 | 81.70 | 1,655 | 31.72 | 36.39 | 73.75 |
| Read-only center | 82.27 | 83.53 | Same as EMA | — | — | — |

Global alignment fell to 66.60% at epoch 3, compared with 78.03% for EMA.
At epoch 4 the global bank accepted 575 writes on average, compared with
307 for EMA. Discounting the transform by each slot's merge count softened
the initial drop but still finished below EMA. The direct CNN led all memory
variants at the final epoch.

Across the 12 corrections, encoding the anchors and computing their mean
took a median 207 ms on CPU. Fitting the transform took 2.38 ms and applying
each correction took 0.40–1.13 ms across method medians. These timings
exclude validation and serialization. A previous 256 × 64 float32 anchor
matrix occupies 64 KiB. Each update-aware bank additionally retains up to
20 KiB of previous values and 80 integer counts.

## Cosine retrieval with and without centering

The read-only comparison showed that changing the center could improve
accuracy without changing the stored prototypes. Ordinary cosine similarity
provides a baseline for measuring the benefit of centering. Comparing the
initial and current means of the same anchors isolates the effect of
updating the center while holding the reference images fixed.

Centering changes the cosine scores, while β controls how strongly score
differences affect retrieval weights. Comparing the same centers at each β
tests whether the observed gain depends on retrieval sharpness.

The [replay](centering_replay.py) varies the center used to score each query
against the live EMA prototypes. It uses all 15 ready snapshots from epochs
2–6 across three seeds. Within each snapshot, the queries, prototype values,
classifier and write history are identical across reads. Each read takes one
retrieval step and passes the weighted sum of raw prototypes to the classifier.

- **Uncentered** computes ordinary cosine similarity by using a zero center.
- **Fixed** uses the mean of all 4,000 training embeddings at epoch 1.
- **Fixed anchors** uses the epoch-1 mean of the 256 training anchors.
- **Current anchors** recomputes the mean of those same 256 anchors at each
  epoch. This reproduces the read-only control in the online comparison.

At the recorded β = 5, updating the anchor mean improved epoch-6 accuracy
by 1.30 percentage points over keeping the same anchors' original mean.
The gain over uncentered cosine was 4.00 points. The table shows clean
validation accuracy at epoch 6, averaged across seeds.

| β | Uncentered | Fixed | Fixed anchors | Current anchors |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 18.07% | 19.07% | 19.00% | 20.73% |
| 2 | 43.90% | 45.90% | 45.97% | 46.97% |
| **5** | **79.53%** | **81.83%** | **82.23%** | **83.53%** |
| 10 | 83.67% | 83.67% | 83.60% | 83.23% |
| 20 | 83.07% | 82.87% | 82.87% | 83.10% |
| 40 | 82.97% | 82.93% | 82.97% | 82.97% |
| 80 | 82.63% | 82.37% | 82.30% | 82.13% |

Higher β concentrates more weight on the closest prototypes. For uncentered
reads the mean largest weight rose from 15.38% at β = 5 to 32.21% at β = 10.
At β = 10, uncentered reads corrected 18 fixed-center errors and introduced
18 errors across the three final validation sets. Across all five ready
epochs the mean accuracies at β = 10 were 81.72% uncentered, 81.73% fixed
and 81.74% with current anchors.

The [per-seed results](results/encoder_drift/centering.csv) count helped and
harmed predictions relative to the fixed center at the same β. The replay
verified all 15,000 original fixed-center predictions at β = 5. The additional
β values are exploratory. The replay uses banks trained with a fixed center
at β = 5, so these results only measure changes at read time.

## Online centering and retrieval sharpness

The [online comparison](online_centering.py) tests how centering and β
affect memory formation. Six independent EMA banks share one CNN per seed.
Each bank uses its own β and center when deciding whether retrieval was
wrong and a training example is eligible for a write. The center also
affects which same-class prototype is closest and whether to merge or
allocate a slot. The merge distance threshold stays at 0.2 for all banks.

At both β = 5 and β = 10, the uncentered bank uses zero from initialization.
The fixed and adaptive banks start with the epoch-1 training mean. As in the
earlier online experiment, adaptive banks first update their center at the
end of epoch 3. That update affects validation immediately and training
writes from epoch 4. A read-only control at each β uses that β's fixed
bank with the current anchor mean during clean validation only.

![Clean validation accuracy and accepted writes by epoch at beta 5 and 10](results/encoder_drift/online_centering.png)

The table averages [per-seed results](results/encoder_drift/online_centering.csv).
Writes count additions and merges over all six epochs, rounded to the nearest
whole write. The corruption columns use normalized areas under the final
validation accuracy curves. The CSV counts helped and harmed predictions
relative to the direct CNN.

| Center | β | Mean epochs 3–6 | Epoch 6 | Writes | Gaussian | Salt and pepper | Occlusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct CNN | — | 84.54% | 85.73% | — | 34.19% | 38.65% | 78.45% |
| Fixed | 5 | 80.72% | 81.83% | 1,636 | 30.37% | 35.14% | 74.29% |
| Uncentered | 5 | 80.08% | 81.20% | 1,917 | 30.10% | 34.54% | 73.50% |
| Adaptive | 5 | 81.51% | 83.17% | 1,470 | 31.99% | 37.36% | 74.86% |
| Read-only | 5 | 82.27% | 83.53% | Same as fixed | — | — | — |
| Fixed | 10 | 82.48% | 83.57% | 826 | 31.85% | 37.24% | 76.03% |
| Uncentered | 10 | 82.05% | 83.67% | 885 | 31.14% | 37.00% | 76.17% |
| Adaptive | 10 | 83.05% | 84.60% | 742 | 33.27% | 38.41% | 76.31% |
| Read-only | 10 | 82.77% | 83.87% | Same as fixed | — | — | — |

Increasing β from 5 to 10 with a fixed center improved final accuracy by
1.73 percentage points and reduced accepted writes by 49.5%. At β = 10,
adaptive centering added 1.03 points over the fixed center and reduced
writes by a further 10.2%. Fewer writes do not directly measure training
time. Adaptive centering also requires encoding the anchors.

At β = 10, the adaptive bank reached 84.9%, 84.6% and 84.3% for seeds 0,
1 and 2. It led the matching read-only control by 0.1, 1.1 and 1.0 points.
These two reads use the same current center and classifier. Their different
predictions reflect the prototypes accumulated through different writes.
At β = 5 the read-only control led the adaptive bank in all three seeds.
The β values were selected after examining the replay on these same splits,
so the comparisons remain exploratory.

## Scope and limitations

At epoch 6, 132 of 215 active EMA slots across the three runs received no
writes. A slot's last write identifies its most recent update, but gives no
direct measure of how much older information it retains. The comparison
uses three small training subsets of one dataset. The corruption tests use
paired variants of the same validation images. The read-only control covers
clean images only. These exploratory results do not estimate test accuracy.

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

.venv/bin/python "experiment-id 2/centering_replay.py" runs/drift_reproduction \
  --betas 1 2 5 10 20 40 80 --output runs/drift_reproduction/summary/centering.csv

.venv/bin/python "experiment-id 2/online_compensation.py" \
  --seeds 0 1 2 --epochs 6 --anchors 256 --train-size 4000 --val-size 1000 \
  --threads 3 --output runs/online_reproduction

.venv/bin/python "experiment-id 2/compensation_report.py" runs/online_reproduction \
  --output runs/online_reproduction/summary

.venv/bin/python "experiment-id 2/online_centering.py" \
  --seeds 0 1 2 --epochs 6 --anchors 256 --train-size 4000 --val-size 1000 \
  --threads 3 --output runs/centering_reproduction

.venv/bin/python "experiment-id 2/compensation_report.py" runs/centering_reproduction \
  --output runs/centering_reproduction/summary

OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_drift.py \
  tests/test_alignment.py tests/test_compensation.py tests/test_online_and_updates.py \
  "experiment-id 2/tests"
```

The training configuration comes from Experiment 2 with a 64-dimensional
encoder output, one warm-up epoch, an 80-slot capacity and EMA alpha 0.1.
Epoch 1 initializes the center. Blank readings indicate the memory was
unavailable. All banks use the same training objective and admission rule.

Repeating the experiment with the same seeds reproduced all 18 epoch records
exactly, excluding elapsed time. Replaying the saved validation embeddings and
classifier parameters reproduced every recorded validation prediction.

Each seed directory contains a cumulative `metrics.json` and one
`epoch_NN.pt` file per epoch. The JSON includes split-local reference IDs,
configuration, timing, paired prediction counts, and per-slot age, idle epochs
and write counts. Drift recorder files include anchor and exemplar embeddings, active
bank values and IDs, center, validation embeddings and labels, classifier
parameters and predictions. These support offline read comparisons. They do
not contain the encoder or optimizer needed to resume training.

Online tensor files contain each bank's state, anchor embeddings, validation
labels and predictions before and after correction. The five-bank EMA baseline
matched the drift recorder's active values and predictions at every ready
epoch. Replaying the online states with the original validation embeddings
and heads reproduced all 108,000 post-epoch predictions in that comparison
and all 138,000 in the six-bank experiment. The fixed and adaptive β = 5
banks matched their earlier states at every epoch across all three seeds.
Raw run directories are ignored by Git. CSV files store
accuracy, corruption areas and relative displacement as fractions.
