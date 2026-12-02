# Full warm-up MNIST matrix retrieval results

Learning the keys through the matrix reader reached mean noisy retrieval KL **0.18574**. The identical frozen-key reader reached 0.22994, the user's Dice β = 80 reader reached 0.23406, and the direct decoder reached 0.09261. The learned-key reader beat Dice on KL in all three seeds.

Three independent CUDA runs each trained for 20 epochs on 55,000 MNIST images. Epoch 1 trained the autoencoder and initialized 20 slots from the 256-image window. Each bank received 8,170 minibatch write calls over the following 19 epochs. Reader selection used 5,000 separate validation images. Each test condition used all 10,000 official test images. The earlier pilot used random initialization, 4,096 training images, 12 epochs and paired noisy-to-clean bank writes. The within-run comparisons here isolate reader changes on the full clean-trained banks. [Training flags, method definitions and evaluation protocol](FULL_PROTOCOL.md)

## Primary test with Gaussian noise σ = 0.30

Lower values are better. KL measures agreement with clean decoder probabilities. Pixel MSE uses the original clean images. Times are the means of the three per-seed median synchronized reads for a batch of 128 pre-encoded GPU queries. The JSON also contains single-query and p95 timings.

| Reader | KL | Pixel MSE | Digit 2 MSE | Digit 4 MSE | Read time |
|---|---:|---:|---:|---:|---:|
| Direct decoder | 0.09261 | 0.03346 | 0.03396 | 0.03278 | — |
| Dice β = 80 | 0.23406 | 0.05796 | 0.07317 | 0.05634 | 0.89 ms |
| Validation-tuned Dice | 0.22923 | 0.05792 | 0.07267 | 0.05615 | 0.77 ms |
| Nearest Dice key | 0.24803 | 0.05965 | 0.07526 | 0.05800 | 1.13 ms |
| Raw-logit matrix simplex | 0.33039 | 0.08175 | 0.09171 | 0.07735 | 28.08 ms |
| Sigmoid matrix simplex | 0.23657 | 0.06269 | 0.07974 | 0.05989 | 47.70 ms |
| Dice-kernel matrix simplex | 0.24839 | 0.06658 | 0.08391 | 0.06358 | 51.14 ms |
| Dice-anchored matrix simplex | 0.22881 | 0.05855 | 0.07313 | 0.05653 | 53.38 ms |
| Matrix key-learning control | 0.22994 | 0.05802 | 0.07262 | 0.05619 | 6.34 ms |
| Matrix with learned keys | 0.18574 | 0.05252 | 0.06690 | 0.05254 | 6.79 ms |
| Local affine matrix | 0.23459 | 0.06198 | 0.07904 | 0.05832 | 1.88 ms |
| Learned convex routing matrix | 0.19891 | 0.05382 | 0.06815 | 0.05346 | 0.99 ms |
| Residual ridge, GASS keys | 0.04883 | 0.01877 | 0.02139 | 0.01871 | 0.82 ms |
| Residual ridge, random landmarks | 0.04923 | 0.01903 | 0.02157 | 0.01886 | 0.82 ms |

The target-aware oracle places the attainable mean KL for convex blends of the frozen values at approximately **0.17449–0.17452**. Its achieved pixel MSE was 0.05049. The oracle sees clean test targets. The interval uses the numerical Frank–Wolfe gap and applies only to convex reads of these values.

## Paired comparisons

Each difference is candidate minus baseline on the same seed, images and corruption draws. Negative favors the candidate. Intervals are descriptive two-sided 95% Student intervals over three model seeds on this fixed benchmark, with two degrees of freedom and no multiplicity adjustment.

| Reader | Δ KL vs Dice β = 80 [95% interval] | Δ MSE vs Dice β = 80 [95% interval] | Wins on KL |
|---|---:|---:|---:|
| Direct decoder | -0.14145 [-0.15564, -0.12727] | -0.02451 [-0.02631, -0.02270] | 3/3 |
| Validation-tuned Dice | -0.00483 [-0.01138, +0.00172] | -0.00004 [-0.00110, +0.00102] | 3/3 |
| Nearest Dice key | +0.01397 [+0.00655, +0.02140] | +0.00169 [+0.00067, +0.00271] | 0/3 |
| Raw-logit matrix simplex | +0.09633 [+0.06917, +0.12349] | +0.02378 [+0.01656, +0.03101] | 0/3 |
| Sigmoid matrix simplex | +0.00251 [-0.01156, +0.01658] | +0.00473 [+0.00306, +0.00639] | 1/3 |
| Dice-kernel matrix simplex | +0.01433 [+0.00458, +0.02409] | +0.00862 [+0.00823, +0.00901] | 0/3 |
| Dice-anchored matrix simplex | -0.00525 [-0.01258, +0.00208] | +0.00059 [-0.00025, +0.00143] | 3/3 |
| Matrix key-learning control | -0.00412 [-0.00905, +0.00082] | +0.00006 [-0.00077, +0.00088] | 3/3 |
| Matrix with learned keys | -0.04832 [-0.10429, +0.00764] | -0.00544 [-0.01467, +0.00378] | 3/3 |
| Local affine matrix | +0.00053 [-0.00319, +0.00425] | +0.00402 [+0.00012, +0.00792] | 1/3 |
| Learned convex routing matrix | -0.03515 [-0.07054, +0.00024] | -0.00415 [-0.00931, +0.00101] | 3/3 |
| Residual ridge, GASS keys | -0.18523 [-0.21531, -0.15514] | -0.03919 [-0.04363, -0.03475] | 3/3 |
| Residual ridge, random landmarks | -0.18483 [-0.21466, -0.15499] | -0.03893 [-0.04342, -0.03445] | 3/3 |

The validation-selected memory-only policy had a paired Δ KL against Dice β = 80 of -0.04832 [-0.10429, +0.00764]. The GASS-landmark residual head had Δ KL -0.04378 [-0.05979, -0.02776] against the direct decoder and -0.00040 [-0.00081, +0.00001] against the matched random-landmark head. Learning keys through the matrix solve gave a paired Δ KL of -0.04420 [-0.09525, +0.00685] against its identical frozen-key control. Both residual heads have access to the direct prediction and fit noisy/clean training pairs. The learned routing matrix uses the same pairs but can only change the weights on frozen values.

## Transfer to other corruptions

Mean retrieval KL across seeds. Each reader uses the settings selected on validation Gaussian σ = 0.30 for every column.

| Reader | Clean | Gaussian .15 | Gaussian .30 | Gaussian .50 | Salt/pepper .15 | 9×9 occlusion |
|---|---:|---:|---:|---:|---:|---:|
| Direct decoder | 0.00000 | 0.04561 | 0.09261 | 0.15487 | 0.07699 | 0.14647 |
| Dice β = 80 | 0.23421 | 0.23137 | 0.23406 | 0.24891 | 0.23975 | 0.25206 |
| Validation-tuned Dice | 0.22860 | 0.22597 | 0.22923 | 0.24548 | 0.23506 | 0.24551 |
| Nearest Dice key | 0.24445 | 0.24319 | 0.24803 | 0.26924 | 0.25123 | 0.26503 |
| Raw-logit matrix simplex | 0.31655 | 0.29747 | 0.33039 | 0.35688 | 0.31716 | 0.35097 |
| Sigmoid matrix simplex | 0.24934 | 0.23039 | 0.23657 | 0.26521 | 0.25638 | 0.30043 |
| Dice-kernel matrix simplex | 0.24319 | 0.23938 | 0.24839 | 0.27621 | 0.25619 | 0.27602 |
| Dice-anchored matrix simplex | 0.22750 | 0.22436 | 0.22881 | 0.24725 | 0.23492 | 0.24824 |
| Matrix key-learning control | 0.22925 | 0.22624 | 0.22994 | 0.24675 | 0.23588 | 0.24851 |
| Matrix with learned keys | 0.19586 | 0.18674 | 0.18574 | 0.20057 | 0.19250 | 0.21652 |
| Local affine matrix | 0.22737 | 0.22604 | 0.23459 | 0.26005 | 0.23944 | 0.25885 |
| Learned convex routing matrix | 0.20869 | 0.20005 | 0.19891 | 0.21215 | 0.20578 | 0.23600 |
| Residual ridge, GASS keys | 0.06588 | 0.03098 | 0.04883 | 0.10438 | 0.09519 | 0.31457 |
| Residual ridge, random landmarks | 0.06488 | 0.03004 | 0.04923 | 0.10460 | 0.09526 | 0.32352 |

The residual correction fitted to Gaussian noise reached KL 0.04883 at its training noise level. With 9×9 occlusion it reached 0.31457, while the direct decoder reached 0.14647. The learned-key memory reader reached 0.21652 on occlusion.

## Numerical audit

The same selected penalties were used for both solves on the first 1,024 primary test queries per seed. The simplex objective gap measures the remaining query-fit error in each objective's own units. Retrieval KL measures the readout against the clean targets on those same queries.

| Matrix family | Deployed mean gap | 512-step mean gap | Deployed KL | 512-step KL |
|---|---:|---:|---:|---:|
| Raw-logit matrix simplex | 0.849 | 0.0254 | 0.31132 | 0.31244 |
| Sigmoid matrix simplex | 0.00331 | 4.02e-06 | 0.22463 | 0.22504 |
| Dice-kernel matrix simplex | 0.0264 | 1.73e-05 | 0.23265 | 0.23385 |
| Dice-anchored matrix simplex | 5.02e-05 | 2.19e-07 | 0.21786 | 0.21786 |
| Matrix key-learning control | 0.0959 | 2.83e-07 | 0.21994 | 0.21786 |
| Matrix with learned keys | 0.0858 | 3.27e-07 | 0.17441 | 0.17426 |

## Per-seed audit

| Seed | Final slots | Accepted edits | Learned-key RMS change | Validation-selected memory reader | Its test KL | Dice β = 80 KL |
|---:|---:|---:|---:|---|---:|---:|
| 0 | 25 | 7 | 1.8342 | Matrix with learned keys | 0.18492 | 0.22262 |
| 1 | 25 | 7 | 2.0485 | Matrix with learned keys | 0.17611 | 0.25031 |
| 2 | 21 | 1 | 1.6606 | Matrix with learned keys | 0.19618 | 0.22925 |

The result files record all validation candidates, class-wise test metrics, per-example paired standard errors, warm-up and write counts, and synchronized read latencies. [Seed 0](results/full_warmup20/seed_0.json) [Seed 1](results/full_warmup20/seed_1.json) [Seed 2](results/full_warmup20/seed_2.json)

## Reproduction

Hardware was NVIDIA GeForce RTX 3070 Ti Laptop GPU with PyTorch 2.7.1+cu118. Run from the repository root.

```powershell
.\.venv\Scripts\python.exe "experiment-id 7/train_warmup.py"
.\.venv\Scripts\python.exe "experiment-id 7/evaluate_warmup.py"
.\.venv\Scripts\python.exe "experiment-id 7/report_warmup.py"
```
