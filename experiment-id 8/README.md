# Experiment 8 · JKU latch sequence classification

Can each lookup preserve the first symbol in a sequence well enough for a classifier to recover it among 31 distractors? This experiment runs the authors' base `HopfieldLayer` lookup, the repository's Global Dynamic and safeguarded GASS banks, and a direct linear control. [Measured results](RESULTS.md) · [JKU latch notebook](https://github.com/ml-jku/hopfield-layers/blob/f56f929c95b77a070ae675ea4f56b6d54d36e730/examples/latch_sequence/latch_sequence_demo.ipynb) · [Authors' explanation of Hopfield layers](https://ml-jku.github.io/hopfield-layers/)

## Task and comparison

The upstream `LatchSequenceSet` generator emits 32 one-hot symbols from an alphabet of 20. The first symbol is 0 or 1 and gives the binary label. Each remaining symbol is drawn from 2 through 19. The notebook generates 4,096 examples with data seed 43, trains on indices 512 through 3,583, and uses the first and last 512 for validation. Experiment 8 preserves those examples and adds 4,096 test sequences generated with data seed 44. Every system sees the same splits. [Dataset implementation](https://github.com/ml-jku/hopfield-layers/blob/f56f929c95b77a070ae675ea4f56b6d54d36e730/hflayers/auxiliary/data.py)

Each system returns one 20-dimensional vector per symbol. A single linear classifier sees the 32 vectors in sequence order and produces one logit. This gives the classifier direct access to position one. The direct control measures how much the lookups add on this particular task.

| System | What happens to each symbol | How the lookup learns |
|---|---|---|
| JKU lookup | Official single-head `hflayers.HopfieldLayer`, with one slot per distinct training symbol | Sequence-label gradients train the lookup and classifier together, as in the base lookup notebook example |
| Dynamic | `GlobalDynamicHopfieldBank` retrieves from centered-cosine prototypes | Self-calibrating configuration, minibatch Kalman-momentum writes and epoch-end structural adaptation |
| GASS | `GASSBank` reads a weighted mixture using cosine scores | Safeguarded writes fit each input symbol to itself using squared retrieval loss. Later passes refine the same observations. Epoch-end proposals can change the layout |
| Direct | Passes the original one-hot vector to the classifier | Only the classifier learns |

All three lookups start with 20 slots. The local banks can adapt between 2 and 20 slots. They initialize from the same sample of 1,024 training tokens and use that fixed sample for structural decisions. Only the classifier receives sequence labels in these two arms. Slot counts, parameter counts and epoch-level validation metrics are recorded in each result file.

The 18-epoch schedule follows the authors' base lookup example. Each run uses batch size 32, AdamW at 0.001, binary cross-entropy with logits, and gradient norm clipping at 1. Within each training seed, the four arms share initial classifier weights and minibatch order. The final epoch is fixed in advance. The three seeds measure variation in fitting on one shared test set. The tables report final accuracy and binary cross-entropy, for which lower is better.

## Reproduce

From the repository root, with the project's Python environment active, install the experiment-specific dependency and run the benchmark. Windows PowerShell needs UTF-8 mode because the upstream setup script reads its README using the platform encoding.

```powershell
$env:PYTHONUTF8 = "1"
python -m pip install -r "experiment-id 8/requirements.txt"
python "experiment-id 8/experiment.py"
python -m pytest -q "experiment-id 8/tests"
```

The runner uses one CPU thread and writes one JSON file per seed to `reports/experiment8_latch/`. Use `--seeds 42 --epochs 1` for a shorter check or `--output-dir` to select the destination.

### Check how labels affect each lookup

The first command repeats seed 42 with the original and shuffled training labels. It compares all registered lookup tensors after every minibatch and epoch, then queries each fitted lookup with all 20 symbols. The second command compares the supervised JKU lookup with a frozen copy and a trainable 20 × 20 matrix on seeds 42, 43 and 44. The matrix starts with JKU's output for each symbol, and all three classifiers share initial weights within each seed.

```powershell
python "experiment-id 8/check_label_writes.py"
python "experiment-id 8/check_label_writes.py" --controls
```

Both checks write JSON under `reports/experiment8_latch/`. [Findings](RESULTS.md#what-can-the-task-labels-write-into-memory)
