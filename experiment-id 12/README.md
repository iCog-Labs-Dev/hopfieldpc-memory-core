# Experiment 12 · Conditional memory updates

[How prototype memory learns](prototype_memory_methods.ipynb) explains the shared read and training gate, then derives each writer's update with worked examples using the experiment code.

| Dataset | Classification | Autoencoder |
|---|---|---|
| MNIST | [mnist_classification.ipynb](mnist_classification.ipynb) | [mnist_autoencoder.ipynb](mnist_autoencoder.ipynb) |
| Fashion-MNIST | [fashion_classification.ipynb](fashion_classification.ipynb) | [fashion_autoencoder.ipynb](fashion_autoencoder.ipynb) |

Open a notebook in a Python 3 Jupyter kernel with the repository's dependencies and torchvision installed. Its twelve training cells cover **No memory**, nine conditional memory writers, **JKU (random)** and **JKU (warm-up)**. Each trains a fresh model. The default uses five seeds, five epochs, Adam at 0.001, batches of 128 and up to 80 memory slots. The official split provides 55,000 training, 5,000 validation and 10,000 test images. The two classifiers share an architecture, as do the two autoencoders.

Each completed seed saves its validation and test performance in its own method JSON. The run settings print the results directory, which is stable across restarts for the same notebook, model and configuration. Rerunning a training cell retrains that method and replaces its scores for the selected seeds. To compare previous runs, execute the imports, model definition and settings, then the final comparison cell. It reads the saved files and lists pending methods and seeds.

All four notebooks use `device="auto"`, which selects CUDA when available and otherwise uses the CPU. On CUDA, the network, conditional comparison, and differentiable memory read run on the GPU. EMA, Hybrid, Momentum, and Kalman transfer admitted embeddings to the CPU by minibatch. Each writer processes its examples in order so the next example sees the preceding update. The next read transfers the active prototypes back to the GPU. Result files record the model device in `device` and the writer device in `memory_write_device`.

## Conditional update

| Per-image comparison before writes | Path for model gradients | Memory proposal |
|---|---|---|
| Memory wins | Pass the retrieved embedding through the head. Differentiate through the query into the encoder with prototype keys and values detached. | None |
| Direct wins | Pass the original embedding through the head. | Detached original embedding |
| Tie | Pass the original embedding through the head. | Detached original embedding |

Classification compares top-1 correctness against the training label. Ties include both predictions correct and both wrong. Each writer receives the ground-truth class through a label-specific bank partition. At inference, all occupied slots compete across classes and the read uses only the query. The autoencoder has one unlabeled bank, compares mean squared pixel error per image, and treats an absolute difference of at most `mse_tie` as a tie. Both reconstructions target the original clean image.

Each method and seed gets a newly initialized model and Adam optimizer. Matching seeds give all twelve models the same starting encoder and head weights, training split, minibatch order and direct first epoch. After warm-up, the nine writers and JKU (warm-up) start at full capacity with the same ordered prototype values for that seed. This shared initialization selects eight prototypes per class for classification and 80 in one unlabeled bank for reconstruction. JKU (random) starts with a global table of 80 random patterns for either task. Within each partition, a seeded generator selects the first usable training embedding. Each successive embedding maximizes its Euclidean distance to the closest selected vector. All writers use the GASS value bound of ±16 for these initial coordinates so each can store the same values. Method-specific uncertainty and other update state use their native initial values.

From epoch two, direct wins and ties supply write candidates. Each writer applies its existing admission and resizing rules. Dynamic, GASS, and Recall Adaptive GASS can shrink and grow within the capacity limit. Epoch output and JSON history show the active slot count. The shared initialization has its own results directory and a `memory_initialization` field in new memory results. To inspect an earlier run, point the comparison cell at its saved directory with the original settings.

## Official JKU lookup

Both JKU cells use the authors' `hflayers.HopfieldLayer`, the trainable lookup used in Experiments 8 and 10. In a fresh environment, run `python -m pip install -r "experiment-id 8/requirements.txt"` from the repository root to install the same pinned revision. [Authors' lookup description](https://ml-jku.github.io/hopfield-layers/#hopfield-lookup-via-hopfieldlayer) · [Experiment 10 MNIST comparison](<../experiment-id 10/RESULTS.md>) · [Experiment 12 implementation](jku_lookup.py)

Both JKU runs use the same direct first epoch. **JKU (random)** keeps the official layer’s independent normal slot initialization (mean 0, standard deviation 0.02). **JKU (warm-up)** copies the shared farthest-first training embeddings into the 80 slots. Their projection initialization is identical for each paired seed. From epoch two, every example passes through the lookup. Adam jointly trains the encoder, stored patterns, projections and head from cross-entropy or reconstruction MSE. All 80 slots compete for every query, including in classification. The layer uses its native single-head dot-product scaling of `1/sqrt(32)` (about 0.177) after learned projections. The nine conditional writers use the shared cosine read at β = 12. This comparison therefore measures the complete learning approaches, including the choice of read and training policy.

**Retrieval** is JKU's trained prediction. **Direct** measures the same encoder and head with the lookup bypassed. Its 80 tied 32-dimensional float32 patterns occupy 0.010240 MB throughout training. Each variant saves a separate per-seed JSON with its slot initialization, installed package version, scaling and trainable lookup parameter count, including the projections. Previous `seed*_jku_lookup.json` files appear as JKU (warm-up) in the comparison if the corresponding new warm-up result is absent.

## Earlier experiments and writer definitions

| Experiment 12 name | Imported implementation and role |
|---|---|
| EMA, Hybrid, Momentum, Kalman | Experiment 2's online bank. Accepted merges apply an exponential average, Kalman-scaled momentum, momentum alone or a Kalman gain alone. [Experiment 2](<../experiment-id 2/RESULTS.md>) · [Bank implementation](../src/hopfieldpc/kalman.py) |
| Fixed, Dynamic | Experiment 4's global responsibility-weighted writer. Fixed updates the contents of a fixed-capacity bank. Dynamic can prune, coalesce and spawn prototypes. Experiment 3 is its earlier class-local predecessor. [Experiment 3](<../experiment-id 3/RESULTS.md>) · [Experiment 4](<../experiment-id 4/RESULTS.md>) |
| GASS | Experiment 5's safeguarded bank with cosine addressing and squared retrieval loss for signed bottleneck embeddings. Experiment 6 explored optional protection of retrieval during writes. [Experiment 5](<../experiment-id 5/README.md>) · [Experiment 6](<../experiment-id 6/README.md>) |
| Adaptive GASS | Experiment 11's Hopfield GASS with hard assignments and adaptive per-slot process variance based on prototype motion. [Writer](../src/hopfieldpc/gass/associative.py) |
| Recall Adaptive GASS | Experiment 11's Adaptive Recall GASS proposal with soft writes from corrupted hidden cues toward clean targets. Per-slot process variance tracks the encoder's change on the admitted observations. [Writer](<../experiment-id 11/online_gass.py>) · [Calibrated reader](<../experiment-id 11/gass_reader.py>) |

Experiment 1 introduced online admission and Experiment 2 supplies the directed routing with writes on ties. Experiments 7–10 studied alternative readers, sequence classification, image recall and dependence on retrieval. Their task-specific readers and architectures would change the comparison. [Experiment 1](<../experiment-id 1/RESULTS.md>) · [Experiment 7](<../experiment-id 7/README.md>) · [Experiment 8](<../experiment-id 8/README.md>) · [Experiment 9](<../experiment-id 9/README.md>) · [Experiment 10](<../experiment-id 10/RESULTS.md>)

## Reading the results

Each training cell prints clean training and validation accuracy and loss at the end of each epoch using the frozen epoch-end model and bank. After warm-up the initial bank is available for the first epoch's retrieval measurement. The official test set is scored after the last epoch. Classification uses top-1 accuracy and cross-entropy. Autoencoder pixel accuracy is the fraction of pixels whose reconstruction differs from the original clean pixel by at most 0.10 on the 0–1 intensity scale. Its loss and training gate use pixel MSE.

The last cell shows clean training, validation and test results for each method and readout, plus the seed-paired test differences from the baseline. Each corruption table shows test accuracy at every severity, averaged across seeds with sample SD. All methods in a seed see identical corrupted inputs, and autoencoder targets remain clean.

The prototype tables show minimum, maximum and final prototype counts and storage in decimal MB (1 MB = 1,000,000 bytes). Each seed JSON stores these measurements in `prototype_usage`. Tracking starts at the completed warm-up bank and includes accepted changes within minibatches and structural updates. Counts sum the partitions at each instant. The method tables show the lowest minimum and highest maximum across saved seeds, plus the mean and sample SD of the final values.

Active MB measures the occupied key and value vectors in their native dtypes. Tied keys and values count once. Allocated MB includes unused rows in preallocated prototype tables and the independent centers kept by the calibrated recall reader. These figures exclude the network, optimizer, writer statistics, temporary read snapshots and allocator overhead. The no-memory baseline contributes zero to every prototype measure. Earlier runs appear under **Saved epoch ends**, with MB estimated using the original notebook embedding width and historical writer dtypes.

| Corruption | Nonzero test levels |
|---|---|
| Additive Gaussian noise, standard deviation | 0.1, 0.2, 0.3, 0.5, 0.7, 1.0 |
| Salt-and-pepper noise, replacement probability | 0.05, 0.1, 0.2, 0.3, 0.4 |
| Square occlusion, side length in pixels | 7, 10, 14 |

Two figures, `accuracy.png` and `loss.png`, appear in the notebook and its results directory. Each plots the direct baseline, the nine writers' retrieval paths and both JKU retrieval curves for the completed methods. Training and validation panels show mean epoch-end scores. Clean test points show the final mean and sample SD. The JSON retains both readouts for each memory model, slot occupancy and branch counts for the nine conditional writers.

Wall-clock seconds are saved per epoch and summed per seed. The timer covers minibatch training, bank bootstrap, structural updates and final recall calibration. CUDA is synchronized at interval boundaries. Data loading, metric evaluation, plotting and file output are outside these intervals. The final time table shows seconds per seed and the sum across measured seeds. Older JSON files contribute their recorded scores and show missing entries for unsaved measurements.

Recall Adaptive GASS also reports its original calibrated reader as a secondary measure. Calibration uses only training examples after training finishes. In classification each class partition fits its own reader, and the query's total attention to that partition weights its output. In reconstruction the single bank uses the Experiment 11 reader directly. This score answers how the calibrated reader performs on the same writer trained under the common policy.
