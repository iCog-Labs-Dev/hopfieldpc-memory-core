# Experiment 7 — Frozen GASS-Matrix retrieval on MNIST

The [full 20-epoch warm-up comparison](FULL_WARMUP_RESULTS.md) evaluates additional matrix readers, learned keys, and matched residual controls on 55,000 training images per seed. The results below describe the original 4,096-image pilot.

The proposed raw-logit matrix reader had higher held-out retrieval KL and pixel MSE than tuned Dice in **all three seeds**. At 256 iterations it raised mean noisy-image MSE by 25.0% and retrieval KL by 83.2%. The direct decoder achieved the lowest error in each seed. All measurements used an NVIDIA GeForce RTX 3070 Ti Laptop GPU and PyTorch 2.7.1+cu118. [Primary per-seed results](results/frozen_mnist.json)

## Noisy recall

The table gives unweighted means across seeds 0, 1 and 2. Lower values are better. The final column averages the three within-seed median batch latencies. Inputs to the memory reader are already on the GPU.

| Method | Retrieval KL | Pixel MSE | Digit 2 MSE | Digit 4 MSE | Read time, 128 images |
|---|---:|---:|---:|---:|---:|
| Direct decoder | 0.03690 | 0.04297 | 0.04951 | 0.04569 | — |
| Tuned Dice | 0.07266 | 0.05370 | 0.06744 | 0.05261 | 0.68 ms |
| Matrix, 8 iterations | 0.13713 | 0.06838 | 0.08201 | 0.06493 | 7.53 ms |
| Matrix, 256 iterations | 0.13307 | 0.06711 | 0.08115 | 0.06160 | 267.56 ms |
| Target-aware blend, diagnostic | 0.05396 | 0.05002 | 0.06317 | 0.04961 | — |

| Seed | Active slots | Selected Dice β | Selected τ, 8 / 256 | Dice KL | Matrix KL, 8 / 256 | Target-aware KL |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 18 | 80 | 0.0001 / 0.1 | 0.06220 | 0.13949 / 0.13799 | 0.04261 |
| 1 | 14 | 80 | 0.0001 / 0.01 | 0.07882 | 0.12427 / 0.12180 | 0.06311 |
| 2 | 16 | 160 | 1 / 0.01 | 0.07696 | 0.14762 / 0.13943 | 0.05617 |

The 256-iteration reader beat Dice on 10.4% of individual noisy queries, averaged over seeds. It also had higher mean retrieval KL on clean cues (0.21576 versus 0.08356). The average matrix objective gap was 0.6291 at 8 iterations and 0.000433 at 256, each at its own selected τ. The gap measures the error in fitting the query, in objective units. Even the more accurately solved fit gave poor target retrieval. The per-seed mean gaps at 256 iterations were 0.000009, 0.000094 and 0.001195.

The target-aware diagnostic locates two sources of error. The same values can achieve a mean KL of 0.05396, which improves on Dice by 25.7%. The mean optimality gap was 0.00018, placing the best achievable average KL for these value banks at approximately **0.05379–0.05396**. The direct decoder reached 0.03690, below the value-hull lower bound in each seed. Better weighting can close the first gap. Reaching the direct decoder on this metric also requires changing the stored values or allowing a different output, such as a direct decoder contribution.

The original unclipped Dice read at β = 80 reproduced Experiment 6 noisy pixel MSE to within 0.000001 in each seed. This anchors the comparison to the banks for which the original retrieval observations were made. [Experiment 6 results](<../experiment-id 6/RESULTS.md>)

## Follow-up using sigmoid coordinates

After seeing the first raw-logit result, we tested whether matching the geometry used to train the Dice keys would improve the matrix reader. We applied sigmoid to keys and queries before fitting, retained the original logit values for retrieval, and selected τ on the same validation set from 0.000001, 0.00001, 0.0001, 0.001, 0.01 and 0.1. This exploratory comparison reuses the same test set. [Follow-up per-seed results](results/sigmoid_keys_mnist.json)

| Method | Noisy retrieval KL | Pixel MSE | Digit 2 MSE | Digit 4 MSE | Read time, 128 images |
|---|---:|---:|---:|---:|---:|
| Tuned Dice | 0.07266 | 0.05370 | 0.06744 | 0.05261 | 0.81 ms |
| Sigmoid matrix, 8 iterations | 0.08462 | 0.05682 | 0.07003 | 0.05596 | 6.91 ms |
| Sigmoid matrix, 256 iterations | 0.07853 | 0.05504 | 0.06929 | 0.05378 | 246.88 ms |

Changing coordinates lowered the 256-step matrix reader's average KL from 0.13307 to 0.07853. It beat Dice on seed 2 (0.07386 versus 0.07696), with higher loss on seeds 0 and 1. Average pixel MSE remained 2.5% above Dice. The 8-step setting selected the smallest tested τ in every seed, so the sweep gives limited evidence about its optimum near zero. For these frozen banks, Dice offers the best measured combination of accuracy and latency among the memory readers tested.

## Protocol

Each seed reproduced the ordinary paired, random-initialization arm of Experiment 6. One autoencoder and one GASS bank trained together for 12 epochs on 4,096 MNIST training images with a 256-image structural window, 20 starting memories and capacity limits of 2–80. The bank learned to associate noisy decoder logits with the clean decoder logits of the same image. After training, the decoder, active keys, values and slot priors were frozen for all reader comparisons. The oracle and each practical reader used exactly the same stored values.

The validation set consisted of the other 768 examples from the start of the same seeded training-split permutation. Each reader selected its setting by minimum average Bernoulli KL to the clean decoder output on noisy validation queries. Each seed then evaluated all 10,000 official test images with Gaussian pixel noise of standard deviation 0.3 and the Experiment 6 test corruption seed. Each comparison within a seed used the same noise realization. Pixel MSE measures error against the original clean image. Retrieval KL measures error against the clean decoder probabilities.

- **Direct** decodes the noisy image without a memory read.
- **Dice** uses the Experiment 6 prior-weighted sigmoid-Dice softmax. Its validation grid for inverse temperature was 10, 20, 40, 80, 160 and 320.
- **GASS-Matrix** uses the prior-weighted convex fit from Eq. 8 with query scale 784. Keys and queries use raw bounded logits and the output is a convex blend of stored logit values. The validation grid for τ was 0.0001, 0.001, 0.01, 0.1, 1 and 10. The 8- and 256-iteration readers were tuned independently. Both practical readers received the same noisy query logits clipped to the bank's existing bounds of ±16.
- **Target-aware blend** minimizes Bernoulli KL over the same value hull with access to the clean decoder target. We ran 256 accelerated projected-gradient iterations per example and evaluated the remaining Frank–Wolfe objective gap in double precision. Each feasible blend supplies an upper bound on the optimal KL and subtracting its gap supplies a lower bound. Its pixel MSE is a descriptive secondary outcome.

The matrix implementation starts at the slot priors and uses accelerated projected gradient in the diagonal prior metric with a cached small Gram matrix. It subtracts the same key-space center from queries and keys, which leaves the residual unchanged because the coefficients sum to one. The audit computes the simplex objective gap on the deployed coefficients in double precision. GPU timings include read computation and host dispatch on resident, prepared queries, with five warm-ups, 30 individually synchronized replicates and cached bank-dependent quantities. They exclude network inference, bank construction and the optional gap audit.

These timings describe this eager PyTorch solver at 14–18 active slots. The fixed-bank experiment measures a reader swap on keys learned using Dice. Training the keys with a matrix reader, applying MARC to its updates, and scaling capacity or image resolution are separate experiments.

## Reproduction

Run from the repository root on a CUDA device. The preparation command caches the three frozen banks and model weights under the ignored data directory. The two evaluations reuse those checkpoints.

```powershell
.\.venv\Scripts\python.exe "experiment-id 7/prepare_mnist.py"
.\.venv\Scripts\python.exe "experiment-id 7/experiment.py"
.\.venv\Scripts\python.exe "experiment-id 7/experiment.py" --key-space sigmoid
.\.venv\Scripts\python.exe -m pytest -q "experiment-id 7/tests"
```
