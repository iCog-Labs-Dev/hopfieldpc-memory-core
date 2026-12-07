# Experiment 10 · Does the trained JKU classifier depend on its Hopfield read?

**Yes. Bypassing the trained Hopfield layer dropped mean clean MNIST accuracy from 95.66% to 11.29% and clean latch accuracy from 100% to 49.89%.** Within each run the enabled and bypassed predictions used the same checkpoint, head and test examples. The head had learned to classify the retrieved representation. On latch, the entire learned computation could also be expressed as ordinary fixed classifier weights. [Evaluation code](run_ablation.py)

| Task and training seed | Clean test size | Enabled | Bypassed | Correct only with JKU | Correct only when bypassed |
|---|---:|---:|---:|---:|---:|
| [MNIST 42](results/mnist_seed42_epochs20.json) | 10,000 | 95.30% | 14.20% | 8,156 | 46 |
| [MNIST 43](results/mnist_seed43_epochs20.json) | 10,000 | 96.22% | 9.34% | 8,730 | 42 |
| [MNIST 44](results/mnist_seed44_epochs20.json) | 10,000 | 95.46% | 10.32% | 8,551 | 37 |
| [Latch 42](results/latch_seed42_epochs20.json) | 4,096 | 100% | 50.78% | 2,016 | 0 |
| [Latch 43](results/latch_seed43_epochs20.json) | 4,096 | 100% | 47.24% | 2,161 | 0 |
| [Latch 44](results/latch_seed44_epochs20.json) | 4,096 | 100% | 51.64% | 1,981 | 0 |

## What distinguishes learned weights from associative recall here?

**On MNIST the pairing between learned keys and values mattered.** Moving each key together with its own value changed zero predictions across all six checkpoints. On the same digit checkpoints, reassigning only the values reduced mean accuracy from 95.66% to 9.33% across all 19 cyclic reassignments. Even the best reassignment reached only 31.27%. The digit classifier therefore depended on which learned value a cue retrieved. This is evidence that JKU used content-addressed retrieval over its trained parameters. [MNIST seed 42](results/mnist_seed42_epochs20.json) · [Seed 43](results/mnist_seed43_epochs20.json) · [Seed 44](results/mnist_seed44_epochs20.json)

| Clean test, mean over three fits | Learned pairs intact | Keys and values moved together | Values reassigned, mean over 19 shifts | Range over shifts and seeds |
|---|---:|---:|---:|---:|
| MNIST | 95.66% | 95.66% | 9.33% | 0.41–31.27% |
| Latch | 100% | 100% | 43.83% | 0–100% |

On latch, 15 of the 57 seed-and-shift combinations preserved all predictions and 23 reversed every binary prediction. A single permutation could therefore give either extreme. All reported comparisons used the same frozen tensors within each seed. Reloading the saved checkpoints reproduced the primary metrics. [Latch seed 42](results/latch_seed42_epochs20.json) · [Seed 43](results/latch_seed43_epochs20.json) · [Seed 44](results/latch_seed44_epochs20.json)

**The latch model admits an exact fixed-weight explanation.** Each token is one of 20 one-hot symbols. Evaluate the trained lookup once for each possible symbol to form a 20 × 20 table. For each of the 32 positions, multiply that table by the corresponding part of the trained linear head. The result is one linear classifier on the raw sequence using 640 effective weights and the original bias. It agreed with every intact prediction across all three test runs, with maximum absolute logit difference $1.05\times10^{-5}$ from floating-point arithmetic. The equivalence follows for every valid latch sequence because the same lookup acts independently at each position. This construction required zero additional training and zero test labels. [Compilation and comparison](run_ablation.py)

**The bypass measures dependence on the learned representation.** In both models the classifier was trained only on Hopfield outputs. Feeding it the original embeddings can change the feature coordinates, their scale and the decision boundary they encounter. The size of that accuracy drop cannot apportion task knowledge between encoder, projections, slots and head. A separately trained smaller model would answer a different question about training capacity. [Training and intervention](run_ablation.py)

**Recall of a newly written association needs a write probe.** Here the slots were learned by backpropagation and were fixed throughout clean testing. Learned weights can implement content-addressed retrieval. Evidence for remembering an arbitrary new binding would require giving the frozen model a new cue–target association via a specified memory-write operation and testing whether its answer for that cue follows the new assignment. Experiment 9 measures that behavior for its explicitly writable JKU variants. [Experiment 9 association swaps](../experiment-id%209/RESULTS.md#recall-of-randomly-assigned-image-halves)

## Paired clean test

Each seed trains one classifier end to end with the official JKU `HopfieldLayer` enabled for all 20 epochs. After training, the runner reloads the final checkpoint and evaluates each clean test item through the same encoder and classification head. Bypassing feeds the original query embedding directly to the head. Its dimension matches the Hopfield output. All evaluations run in inference mode. Each result file includes the test-set hash and hashes of every checkpoint tensor before and after evaluation. [Runner](run_ablation.py)

| Test condition | What reaches the trained classifier |
|---|---|
| Enabled | The usual JKU read from 20 learned slots |
| Bypassed | The embedding entering the Hopfield layer, passed straight through |
| Rotate values only | The usual cue-to-key comparisons, with every value reassigned to the next key in a fixed cyclic permutation |
| Rotate keys and values together | Exactly the same learned pairs in a different order. This checks the intervention and numerical precision |
| Compiled linear classifier (latch only) | A single linear classifier calculated from the checkpoint, run directly on the original one-hot sequence |

The value rotation changes the pairing used during inference. The code supplies the learned slot contents in a different order to the underlying JKU reader. The initial intervention rotates by one slot. A follow-up replay tests all 19 nonidentity cyclic shifts because the one-slot result varied by latch seed. Together with the intact read, these shifts pair every key with every value exactly once. Neither choosing a shift nor forming its predictions uses test labels. The original lookup uses tied raw key and value tensors with learned projections. [JKU layer source at the pinned revision](https://github.com/ml-jku/hopfield-layers/blob/f56f929c95b77a070ae675ea4f56b6d54d36e730/hflayers/__init__.py#L760-L793)

## Training and scoring

- **MNIST.** All 60,000 official training digits and all 10,000 official test digits. Grayscale intensities are scaled to [0, 1]. The classifier is a flattened 784-pixel image → 128-unit ReLU → 32-dimensional embedding → JKU lookup → linear ten-class head. It trains on clean images with cross-entropy and batch size 256. The head only sees the Hopfield output during training. [Dataset loader](../benchmarks/mnist_baseline.py#L489)
- **JKU latch.** The original Experiment 8 split has 3,072 training and 1,024 validation sequences, with 4,096 separately generated clean test sequences. The first symbol gives the binary label. The model reads each of the 32 one-hot tokens through the JKU lookup and passes the flattened sequence to a single linear head. Batch size is 32. [Experiment 8 protocol](../experiment-id%208/README.md)
- **Both tasks.** Seeds 42, 43 and 44 vary initialization and minibatch order. AdamW uses learning rate 0.001, with gradient norm clipping at 1. The final epoch is fixed in advance. All seeds for a task share the same test examples. Accuracy, cross-entropy, prediction changes and both directions of paired correctness changes are recorded for each seed. [Runner](run_ablation.py)

## Reproduce

Run from the repository root with the project environment and the pinned Experiment 8 dependency installed. The first two commands train and evaluate. Use the same commands with `--eval-only` to reload the saved checkpoints and repeat the paired tests. Checkpoints are stored in `reports/experiment10_ablation/` and the smaller JSON records in `experiment-id 10/results/`. [Pinned JKU dependency](../experiment-id%208/requirements.txt)

```powershell
python "experiment-id 10/run_ablation.py" --tasks mnist --threads 2
python "experiment-id 10/run_ablation.py" --tasks latch --threads 1
```
