# Online centering on full Fashion-MNIST training splits

Adaptive centering did not reproduce its smaller-scale gain over a fixed
center. At β = 10 the adaptive bank averaged **92.456%** clean validation
accuracy and the fixed bank **92.488%**. The adaptive bank led in one of
five seeds. Their mean write counts differed by 0.15%.

Increasing β from 5 to 10 improved the fixed bank in every seed. Mean accuracy
rose by **1.196 percentage points** and the bank accepted **39.9% fewer
writes**. For this training setup, the fixed center at β = 10 is a useful
baseline that requires no anchor refresh. The direct CNN still led on clean
images at 93.54%.

![Validation accuracy and accepted memory writes for two retrieval sharpness values over ten epochs](results/encoder_drift/full/online_centering.png)

## Final validation results

Accuracy is the mean across seeds at epoch 10. SD is the sample standard
deviation in percentage points. Writes are mean total accepted additions and
merges per run, rounded to the nearest integer. The read-only control uses
the corresponding fixed bank. Counts describe memory activity and do not
measure elapsed time.

| Method | β | Accuracy | SD | Writes |
| --- | ---: | ---: | ---: | ---: |
| Direct CNN | — | 93.540% | 0.240 | — |
| Fixed | 5 | 91.292% | 0.753 | 21,306 |
| Uncentered | 5 | 90.192% | 0.594 | 33,195 |
| Adaptive | 5 | 91.292% | 0.674 | 21,458 |
| Read-only | 5 | 91.340% | 0.618 | Same as fixed |
| Fixed | 10 | 92.488% | 0.643 | 12,807 |
| Uncentered | 10 | 92.332% | 0.399 | 14,907 |
| Adaptive | 10 | 92.456% | 0.609 | 12,827 |
| Read-only | 10 | 92.408% | 0.553 | Same as fixed |

### Paired comparisons at β = 10

| Seed | Fixed | Uncentered | Adaptive | Adaptive minus fixed (pp) | Helped | Harmed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 92.18% | 92.18% | 92.40% | +0.22 | 44 | 33 |
| 1 | 93.04% | 93.02% | 93.00% | −0.04 | 43 | 45 |
| 2 | 92.82% | 92.26% | 92.80% | −0.02 | 40 | 41 |
| 3 | 91.50% | 92.22% | 91.44% | −0.06 | 31 | 34 |
| 4 | 92.90% | 91.98% | 92.64% | −0.26 | 28 | 41 |

The mean adaptive gain over fixed centering was −0.032 percentage points
with an approximate 95% paired t interval of −0.244 to +0.180 points.
Against uncentered cosine, the gain was +0.124 points with an interval of
−0.586 to +0.834 points. Both intervals include zero. These estimates use
the five seed differences, with a margin of 2.776 times their sample SD
divided by √5. They describe variation across these runs. The results do
not establish equivalence between methods.

### Corrupted validation images

The normalized area under each accuracy curve includes the clean endpoint.
All methods received the same corrupted images within each seed. The
read-only controls were evaluated on clean images only.

| Method | β | Gaussian | Salt and pepper | Occlusion |
| --- | ---: | ---: | ---: | ---: |
| Direct CNN | — | 24.19% | 34.94% | 87.45% |
| Fixed | 5 | 22.75% | 33.59% | 84.98% |
| Uncentered | 5 | 19.02% | 28.27% | 83.06% |
| Adaptive | 5 | 23.01% | 33.86% | 85.24% |
| Fixed | 10 | 25.84% | 37.12% | 86.25% |
| Uncentered | 10 | 22.39% | 32.99% | 86.14% |
| Adaptive | 10 | 25.95% | 37.15% | 86.64% |

At β = 10 both centered banks exceeded the direct CNN on mean Gaussian and
salt-and-pepper AUC. The direct CNN led under occlusion. Uncentered retrieval
was close on clean accuracy but trailed both centered banks under noise.
These corruption comparisons are exploratory.

[Per-epoch measurements](results/encoder_drift/full/online_centering.csv) ·
[Matched final predictions by seed](results/encoder_drift/full/paired.csv)

## Evaluation protocol

The [subset experiment](DRIFT_RESULTS.md#online-centering-and-retrieval-sharpness)
identified adaptive centering at β = 10 as a candidate for a larger evaluation.
The primary comparison is final clean validation accuracy against fixed
centering at the same β. Uncentered cosine, read-only centering and β = 5
provide controls for the choice of origin, write history and retrieval
sharpness. The direct CNN uses the same encoder and classifier without
a memory read.

Each seed partitions all 60,000 Fashion-MNIST training images into 55,000
training and 5,000 validation images. Seeds 0–4 control the split, CNN
initialization, training order and augmentation. Within each seed all six
EMA banks see the same batches. Only the direct classification loss
updates the CNN. Training lasts ten epochs with no checkpoint selection.
The official test set is reserved.

The banks hold up to eight 64-dimensional prototypes per class. The EMA
rate is 0.1 and the merge distance threshold is 0.2. At each β, the fixed
and adaptive banks start with the mean of the training embeddings at the
end of epoch 1. The uncentered bank uses zero. After the first epoch of full
class coverage, the adaptive bank updates its center at each subsequent
epoch boundary using 256 fixed, class-balanced training anchors. An update
affects the validation read immediately and write decisions in the next
epoch. The read-only control applies the current anchor mean to the fixed
bank at validation time and has no independent writes.

The five splits can overlap across seeds. Accuracy differences pair methods
within a seed. Each seed contributes one final observation per method.
Seeds 0–2 reuse the permutation seeds from the smaller experiment, and the
training budget also increased from six to ten epochs. Differences from
the smaller experiment cannot be attributed to training set size alone.

## Reproduction

Run from the repository root with the Fashion-MNIST training data cached
under `data/`.

```bash
.venv/bin/python "experiment-id 2/online_centering.py" \
  --seeds 0 1 2 3 4 --epochs 10 --train-size 55000 --val-size 5000 \
  --anchors 256 --threads 3 --output runs/centering_full --resume

.venv/bin/python "experiment-id 2/compensation_report.py" runs/centering_full \
  --output runs/centering_full/summary

.venv/bin/python "experiment-id 2/centering_pairs.py" runs/centering_full \
  --output runs/centering_full/summary/paired.csv
```

The CPU runner writes `latest.pt` after each completed epoch, including
the encoder, classifier, optimizer, scheduler, bank states and random
generator states. Repeating the training command with `--resume` skips
completed seeds and continues interrupted runs at the next epoch boundary.
Without that flag, existing seed directories are protected from overwrites.

The paired comparison replays clean predictions from the saved validation
embeddings, classifier and bank contents. It checks the recorded accuracies
and cumulative writes. A helped example is one the baseline misclassified
and the adaptive bank classified correctly. A harmed example is the reverse.
