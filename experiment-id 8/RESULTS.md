# Experiment 8 results · JKU latch sequences

**The JKU Hopfield lookup classified all 4,096 held-out sequences correctly in each of three runs.** Mean final accuracy was **99.85% for Dynamic** and **99.86% for GASS**. The direct linear control matched GASS's accuracy in every run.

**JKU could use its lookup as extra classifier weights on this task.** Backpropagation trained its stored patterns and projections from the sequence labels. On seed 42, shuffling only those labels changed JKU's lookup state after every one of the 1,728 minibatches. Dynamic and GASS updated their banks from the input symbols, and each bank's state was byte-for-byte identical between the two runs at every checkpoint. [Label-shuffle measurements](results/label_writes.json)

A plain 400-weight matrix matched JKU's 100% validation accuracy after one epoch and its 100% final test accuracy on all three seeds. Freezing JKU's lookup at initialization gave 49.73% final test accuracy. A supervised symbol mapping was sufficient to solve the latch task with the first symbol still visible to the classifier. **The relative ability of JKU, Dynamic and GASS to recall a newly written association remains an open question.** [Trainable and frozen controls](results/lookup_controls.json)

| System | Mean test accuracy | Test errors by seed (42 / 43 / 44) | Mean test binary cross-entropy | Trainable parameters |
|---|---:|---:|---:|---:|
| JKU Hopfield lookup | 100.00% | 0 / 0 / 0 | 0.000013 | 2,841 |
| Dynamic | 99.85% | 5 / 6 / 7 | 0.24714 | 641 |
| GASS | 99.86% | 5 / 6 / 6 | 0.24404 | 641 |
| Direct linear control | 99.86% | 5 / 6 / 6 | 0.24404 | 641 |

All four systems trained for 18 epochs on the same 3,072 sequences. Each seed used the same 1,024 validation sequences and the same 4,096 separately generated test sequences. The three runs vary training randomness. Lower cross-entropy means the model assigned higher probability to the correct label on average in log space.

## How quickly did each system learn the latch?

| System | Mean validation accuracy after epoch 1 | First epoch at or above 99% validation accuracy (42 / 43 / 44) |
|---|---:|---:|
| JKU Hopfield lookup | 100.00% | 1 / 1 / 1 |
| Dynamic | 75.59% | 9 / 10 / 9 |
| GASS | 75.62% | 9 / 10 / 9 |
| Direct linear control | 75.62% | 9 / 10 / 9 |

The largest observed difference was how quickly the supervised JKU lookup learned. Its lookup and classifier both receive label gradients. Dynamic and GASS learn symbol representations from training tokens, and only their classifier receives label gradients. All three lookups started with one slot per symbol. Both adaptive banks retained all 20 slots, with zero accepted structural edits across the runs.

The classifier can read position one directly on this fixed-length task. The direct control shows how far that alone goes. Adding GASS yielded the same error count at every seed, and Dynamic made one additional error on seed 44. This experiment measures fixed-length sequence classification with the whole sequence available at prediction time.

The raw files include per-epoch validation accuracy, loss, active slots, structural edits for the local banks, and the final test metrics. [Seed 42](results/seed_42.json) · [Seed 43](results/seed_43.json) · [Seed 44](results/seed_44.json)

The comparison uses the authors' base lookup example and original data generator. The protocol documents model settings, the extra test split, the paired classifier initialization, and how to rerun the experiment. [Protocol and commands](README.md) · [Authors' latch notebook](https://github.com/ml-jku/hopfield-layers/blob/f56f929c95b77a070ae675ea4f56b6d54d36e730/examples/latch_sequence/latch_sequence_demo.ipynb)

## What can the task labels write into memory?

With training seed 42, shuffling the labels reassigned 1,512 of 3,072 binary targets while preserving the class counts. Input sequences, starting tensors, training reference, minibatch order, and validation and test labels were identical. The original-label reruns reproduced the recorded seed-42 test accuracy and loss for each system.

### Test performance after shuffling the training labels

After 18 epochs, each classifier was scored against the true labels of the same 4,096 held-out sequences. The table compares the paired seed-42 runs using label permutation seed 2026. [Raw test measurements](results/label_writes.json)

| System | Accuracy with original training labels | Accuracy with shuffled training labels | Binary cross-entropy with original labels | Binary cross-entropy with shuffled labels |
|---|---:|---:|---:|---:|
| JKU | 100.00% (4,096 correct) | 52.22% (2,139 correct) | 0.000013 | 0.695259 |
| Dynamic | 99.88% (4,091 correct) | 53.27% (2,182 correct) | 0.246334 | 0.714389 |
| GASS | 99.88% (4,091 correct) | 53.27% (2,182 correct) | 0.243234 | 0.714770 |

### Lookup state during training

| System | Minibatches with different lookup state, out of 1,728 | Epoch ends with different lookup state, out of 18 | Largest difference in the final output for any symbol |
|---|---:|---:|---:|
| JKU | 1,728 | 18 | 4.8622 |
| Dynamic | 0 | 0 | 0 |
| GASS | 0 | 0 | 0 |

The check compared the bytes of every registered lookup parameter and buffer using SHA-256. Both local banks changed from initialization, followed identical tensor states across label conditions, and returned identical vectors for all 20 symbols. All three classifiers changed when the labels changed. JKU's stored-pattern tensor itself differed by up to 0.2057. This separation applies to the latch runner, which writes input symbols to the local banks. For example, the repository's separate supervised GASS classification experiment explicitly supplies one-hot labels as write targets. [Paired measurements](results/label_writes.json) · [Supervised GASS classification](../experiment-id%205/gass_classification.py)

On seed 42, folding the trained JKU symbol outputs into the final linear classifier preserved all 4,096 original-label test decisions. The maximum absolute logit difference was 0.00000954. This works here because a lookup sees one of 20 symbols at a time and the classifier is linear.

### Can a plain weight matrix match the JKU result?

Yes. A trainable 20 × 20 linear layer matched JKU's first-epoch validation accuracy and final test accuracy on all three seeds. It multiplies each one-hot symbol by a matrix, with no similarity search or attention over stored patterns. The frozen control keeps the randomly initialized JKU lookup fixed and trains its classifier for the same 18 epochs.

| Lookup | Trainable lookup parameters | Validation accuracy at epoch 1, mean | Final test accuracy, mean | Final test binary cross-entropy, mean |
|---|---:|---:|---:|---:|
| JKU, trained end to end | 2,200 | 100.00% | 100.00% | 0.000013 |
| Plain matrix, trained end to end | 400 | 100.00% | 100.00% | 0.001479 |
| JKU, frozen at initialization | 0 | 50.23% | 49.73% | 0.69318 |

The three lookups produced identical outputs for all 20 symbols at initialization within each seed. Each arm trained the same 641-parameter classifier from the same initial weights and used the same minibatch order. The trainable lookups achieved the same accuracy with different confidence in their predictions. This task's accuracy and learning speed are reproducible with an ordinary supervised symbol representation. [Control measurements by seed](results/lookup_controls.json)
