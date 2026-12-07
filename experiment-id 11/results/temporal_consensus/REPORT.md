# Spatiotemporal consensus measurements

Arithmetic means across seeds 42, 43 and 44. Errors are per coordinate unless stated. Missing directions and empty denominators are shown as dashes. [Design and interpretation](../../TEMPORAL_CONSENSUS.md) · [Per-seed geometry](geometry_per_seed.csv) · [Synthetic results](synthetic_per_seed.csv)

## Paired encoder geometry

### optimizer batch

| Task | Epoch | Weighting | Mean C | Mean U | Energy | Energy-weighted C | Zero-energy steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| classification | 1 | samples | 0.69386 | 0.30614 | 0.010864 | 0.68846 | 0 |
| classification | 1 | equal_regions | 0.69055 | 0.30945 | 0.011027 | 0.68754 | 0 |
| classification | 2 | samples | 0.86083 | 0.13917 | 0.046651 | 0.86987 | 0 |
| classification | 2 | equal_regions | 0.86047 | 0.13953 | 0.047059 | 0.86959 | 0 |
| classification | 3 | samples | 0.90141 | 0.098593 | 0.037896 | 0.90656 | 0 |
| classification | 3 | equal_regions | 0.90114 | 0.098859 | 0.038003 | 0.90604 | 0 |
| autoencoder | 1 | samples | 0.96506 | 0.034938 | 0.13203 | 0.97159 | 0 |
| autoencoder | 1 | equal_regions | 0.96552 | 0.034477 | 0.13207 | 0.97232 | 0 |
| autoencoder | 2 | samples | 0.95145 | 0.04855 | 0.016831 | 0.95338 | 0 |
| autoencoder | 2 | equal_regions | 0.95329 | 0.046709 | 0.01696 | 0.95513 | 0 |
| autoencoder | 3 | samples | 0.77582 | 0.22418 | 0.0037677 | 0.83698 | 0 |
| autoencoder | 3 | equal_regions | 0.7759 | 0.2241 | 0.0037871 | 0.83683 | 0 |

### fixed panel

| Task | Epoch | Weighting | Mean C | Mean U | Energy | Energy-weighted C | Zero-energy steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| classification | 1 | samples | 0.69225 | 0.30775 | 0.011141 | 0.68601 | 0 |
| classification | 1 | equal_regions | 0.69073 | 0.30927 | 0.011007 | 0.67893 | 0 |
| classification | 2 | samples | 0.85873 | 0.14127 | 0.047658 | 0.86744 | 0 |
| classification | 2 | equal_regions | 0.85797 | 0.14203 | 0.04757 | 0.86622 | 0 |
| classification | 3 | samples | 0.90425 | 0.095749 | 0.038847 | 0.90996 | 0 |
| classification | 3 | equal_regions | 0.90396 | 0.096041 | 0.038511 | 0.9096 | 0 |
| autoencoder | 1 | samples | 0.96543 | 0.034571 | 0.13564 | 0.97075 | 0 |
| autoencoder | 1 | equal_regions | 0.96745 | 0.032547 | 0.13334 | 0.97269 | 0 |
| autoencoder | 2 | samples | 0.95221 | 0.04779 | 0.017279 | 0.95377 | 0 |
| autoencoder | 2 | equal_regions | 0.95468 | 0.045319 | 0.016822 | 0.95617 | 0 |
| autoencoder | 3 | samples | 0.77733 | 0.22267 | 0.0037626 | 0.83823 | 0 |
| autoencoder | 3 | equal_regions | 0.77435 | 0.22565 | 0.0038048 | 0.83428 | 0 |

## Feasible-quorum calibration

Separate training-only trials. FP is acceptance on negative cases including coordinated interference. FN is rejection on true translations. [Observations and per-setting outcomes](validation.json)

| Confidence | Fraction | FP | FN | Balanced error |
|---|---:|---:|---:|---:|
| 0.35 | 0.125 | 0.14286 | 0.5 | 0.32143 |
| 0.35 | 0.25 | 0 | 0.66667 | 0.33333 |
| 0.35 | 0.5 | 0 | 0.83333 | 0.41667 |
| 0.35 | 0.625 | 0 | 1 | 0.5 |
| 0.55 | 0.125 | 0.14286 | 0.58333 | 0.3631 |
| 0.55 | 0.25 | 0 | 0.75 | 0.375 |
| 0.55 | 0.5 | 0 | 0.91667 | 0.45833 |
| 0.55 | 0.625 | 0 | 1 | 0.5 |
| 0.8 | 0.125 | 0.095238 | 0.58333 | 0.33929 |
| 0.8 | 0.25 | 0.047619 | 0.75 | 0.39881 |
| 0.8 | 0.5 | 0 | 1 | 0.5 |
| 0.8 | 0.625 | 0 | 1 | 0.5 |
| 0.95 | 0.125 | 0.095238 | 0.58333 | 0.33929 |
| 0.95 | 0.25 | 0.047619 | 0.91667 | 0.48214 |
| 0.95 | 0.5 | 0 | 1 | 0.5 |
| 0.95 | 0.625 | 0 | 1 | 0.5 |

## Frozen synthetic tracking

Mean post-warm-up MSE to the stipulated targets. Independent motions and coordinated distractors use their own external targets.

| Stream | hard | soft | gated | combined | consensus_q | feasible_q | temporal_q2 | temporal_q4 | temporal_q8 | temporal_q16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse | 3.0373 | 2.181 | 3.0637 | 0.01029 | 3.0637 | 3.0637 | 0.5776 | 0.83605 | 1.3588 | 2.3691 |
| sparse_coordinated | 0.00028527 | 0.72966 | 0.0001336 | 2.9539 | 0.00013366 | 0.00013366 | 2.1566 | 1.9864 | 1.6577 | 0.7583 |
| sparse_far | 0.00037028 | 0.69371 | 2.3732e-06 | 0.18664 | 2.3732e-06 | 2.3732e-06 | 2.3732e-06 | 2.3732e-06 | 2.3732e-06 | 2.3732e-06 |
| repeat_blocks | 0.10559 | 0.10563 | 0.10552 | 0.10557 | 0.10552 | 0.10552 | 0.10552 | 0.10552 | 0.10552 | 0.10552 |
| independent | 3.0499 | 2.2085 | 3.0704 | 0.3012 | 3.0704 | 3.1147 | 1.8653 | 3.0704 | 3.0704 | 3.0704 |
| translation | 2.4686 | 2.2149 | 2.5402 | 0.014565 | 0.0019171 | 0.0019171 | 0.013301 | 0.057442 | 0.3333 | 0.50625 |
| abrupt | 0.76383 | 0.63884 | 0.81073 | 0.097659 | 0.034288 | 0.034288 | 0.058369 | 0.103 | 0.15822 | 0.36465 |
| local | 0.3057 | 0.2724 | 0.31776 | 0.0021583 | 0.31775 | 0.31775 | 0.31775 | 0.31775 | 0.31775 | 0.31775 |
| rotation | 0.76537 | 0.7335 | 0.77068 | 0.0014437 | 0.77065 | 0.77065 | 0.77065 | 0.77065 | 0.77065 | 0.77065 |
| scaling | 0.31406 | 0.21368 | 0.37421 | 0.0005732 | 0.37405 | 0.37405 | 0.37405 | 0.37405 | 0.37405 | 0.37405 |
| opposing | 2.47 | 2.2187 | 2.5417 | 0.014571 | 0.56224 | 2.5417 | 2.5417 | 2.5417 | 2.5417 | 2.5417 |
| far | 0.07933 | 0.15465 | 6.5559e-05 | 0.18544 | 6.556e-05 | 6.556e-05 | 6.556e-05 | 6.556e-05 | 6.556e-05 | 6.556e-05 |
| coordinated | 0.001338 | 0.013598 | 0.00016215 | 2.5109 | 2.5429 | 2.5429 | 2.5187 | 2.4422 | 2.1268 | 1.7893 |
| old_shift | 0.31556 | 0.26653 | 0.51478 | 0.075431 | 0.51477 | 0.51477 | 0.51477 | 0.51477 | 0.51477 | 0.51477 |
| old_unrelated | 0.094289 | 0.14285 | 0.00041724 | 0.42217 | 0.00041739 | 0.00041739 | 0.00041739 | 0.00041739 | 0.00041739 | 0.00041739 |

## Live synthetic tracking

Mean post-warm-up MSE to the stipulated targets. Independent motions and coordinated distractors use their own external targets.

| Stream | hard | soft | gated | combined | consensus_q | feasible_q | temporal_q2 | temporal_q4 | temporal_q8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse | 3.9809 | 3.7604 | 3.7746 | 0.01029 | 3.7745 | 3.7745 | 3.178 | 3.5262 | 3.3844 |
| sparse_coordinated | 4.9659 | 5.397 | 4.6871 | 2.9539 | 4.6871 | 4.6871 | 4.5252 | 5.1472 | 4.3267 |
| sparse_far | 0.35984 | 0.71496 | 0.35986 | 0.39754 | 0.35986 | 0.35986 | 0.35986 | 0.35986 | 0.35986 |
| repeat_blocks | 0.10559 | 0.10563 | 0.10552 | 0.10557 | 0.10552 | 0.10552 | 0.10552 | 0.10552 | 0.10552 |
| independent | 9.4322 | 9.4725 | 9.9523 | 7.3258 | 9.9525 | 9.9525 | 11.954 | 9.9525 | 9.9525 |
| translation | 2.8753 | 2.5376 | 2.5766 | 0.014637 | 0.0018775 | 0.0018775 | 0.013065 | 0.055785 | 2.6022 |
| abrupt | 3.5501 | 3.6929 | 2.4655 | 0.63118 | 0.7433 | 0.7433 | 0.76247 | 1.993 | 2.024 |
| local | 0.6419 | 0.8752 | 0.63967 | 0.0021583 | 0.63967 | 0.63967 | 0.63967 | 0.63967 | 0.63967 |
| rotation | 1.774 | 1.3681 | 1.8544 | 0.0015522 | 1.8551 | 1.8551 | 1.8551 | 1.8551 | 1.8551 |
| scaling | 0.19224 | 0.12353 | 0.26421 | 0.00057533 | 0.26406 | 0.26406 | 0.26406 | 0.26406 | 0.26406 |
| opposing | 7.0331 | 7.076 | 8.6071 | 0.015456 | 5.5105 | 8.6063 | 7.2154 | 7.2106 | 8.6063 |
| far | 0.37612 | 0.64138 | 0.37613 | 1.2344 | 0.37613 | 0.37613 | 0.37613 | 0.37613 | 0.37613 |
| coordinated | 4.3665 | 3.687 | 4.171 | 2.503 | 2.5427 | 2.5427 | 2.5148 | 2.4367 | 4.2351 |
| old_shift | 2.9807 | 2.9806 | 2.981 | 2.704 | 2.981 | 2.981 | 2.981 | 2.981 | 2.981 |
| old_unrelated | 2.4665 | 2.4668 | 2.4666 | 2.7337 | 2.4666 | 2.4666 | 2.4666 | 2.4666 | 2.4666 |

## Compact synthetic tracking

Mean post-warm-up MSE to the stipulated targets. Independent motions and coordinated distractors use their own external targets.

| Stream | temporal_q2 | temporal_q4 | temporal_q8 |
|---|---:|---:|---:|
| sparse | 0.5776 | 0.83605 | 1.3588 |
| sparse_coordinated | 2.1566 | 1.9864 | 1.6577 |
| sparse_far | 2.3732e-06 | 2.3732e-06 | 2.3732e-06 |
| repeat_blocks | 0.10552 | 0.10552 | 0.10552 |
| independent | 1.8653 | 3.0704 | 3.0704 |
| translation | 0.013301 | 0.057442 | 0.3333 |
| abrupt | 0.05837 | 0.103 | 0.15822 |
| local | 0.31775 | 0.31775 | 0.31775 |
| rotation | 0.77065 | 0.77065 | 0.77065 |
| scaling | 0.37405 | 0.37405 | 0.37405 |
| opposing | 2.5417 | 2.5417 | 2.5417 |
| far | 6.556e-05 | 6.556e-05 | 6.556e-05 |
| coordinated | 2.5187 | 2.4422 | 2.1268 |
| old_shift | 0.51477 | 0.51477 | 0.51477 |
| old_unrelated | 0.00041739 | 0.00041739 | 0.00041739 |

### Effect of float32 accumulation

Paired against the full-precision run of every frozen scenario and seed. A decision change counts a difference in the total number of accepted blocks for a case and seed.

| Window | Runs | Max absolute change in tracking MSE | Max absolute change in original ID | Runs with acceptance count change |
|---|---:|---:|---:|---:|
| temporal_q2 | 45 | 1.9277e-07 | 0 | 0 |
| temporal_q4 | 45 | 3.9268e-08 | 0 | 0 |
| temporal_q8 | 45 | 2.2371e-08 | 0 | 0 |

## Sparse qualification

| Window | Seed | Tracking improvement | Extra distant disturbance / spacing² | Accepted | Duplicate accepts | Passed |
|---|---:|---:|---:|---:|---:|---:|
| temporal_q2 | 42 | 0.80245 | 0 | 13 | 0 | True |
| temporal_q2 | 43 | 0.86162 | 0 | 15 | 0 | True |
| temporal_q2 | 44 | 0.77019 | 0 | 15 | 0 | True |
| temporal_q4 | 42 | 0.76584 | 0 | 10 | 0 | True |
| temporal_q4 | 43 | 0.62096 | 0 | 8 | 0 | True |
| temporal_q4 | 44 | 0.79489 | 0 | 7 | 0 | True |
| temporal_q8 | 42 | 0.53849 | 0 | 4 | 0 | True |
| temporal_q8 | 43 | 0.59117 | 0 | 5 | 0 | True |
| temporal_q8 | 44 | 0.53972 | 0 | 3 | 0 | True |
| temporal_q16 | 42 | 0.18598 | 0 | 3 | 0 | False |
| temporal_q16 | 43 | 0.22716 | 0 | 3 | 0 | True |
| temporal_q16 | 44 | 0.26703 | 0 | 3 | 0 | True |

## Learning encoders

Cosine and norm ratios average defined accepted directions. Forecast NMSE compares against sample-weighted true window translations. Abstention is a zero forecast. [Per-seed encoder scores and agreement for both weightings](encoder_per_seed.csv)

### classification, frozen

| Arm | Original ID | Current anchor MSE | Clean task | Damaged task | Bypass damaged | Accepted | Decisions | Accepted cosine | Norm ratio | Forecast NMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | 0.80833 | 3.6236 | 0.54948 | 0.5127 | 0.77962 | 0 | 0 | — | — | — |
| soft | 0.90833 | 5.3614 | 0.31706 | 0.31283 | 0.77962 | 0 | 0 | — | — | — |
| gated | 1 | 12.921 | 0.14421 | 0.139 | 0.77962 | 0 | 0 | — | — | — |
| combined | 0.85833 | 3.8596 | 0.54427 | 0.52702 | 0.77962 | 0 | 0 | — | — | — |
| consensus_q | 1 | 12.921 | 0.14421 | 0.139 | 0.77962 | 0 | 96 | — | — | 1 |
| feasible_q | 0.93333 | 4.5113 | 0.45768 | 0.44694 | 0.77962 | 22.333 | 96 | 0.47908 | 2.2963 | 1.983 |
| temporal_q2 | 0.90417 | 4.5246 | 0.42513 | 0.41439 | 0.77962 | 10.333 | 48 | 0.55622 | 1.2729 | 1.1578 |
| temporal_q4 | 0.82083 | 4.1683 | 0.55566 | 0.53906 | 0.77962 | 2.6667 | 24 | 0.41752 | 1.1939 | 1.0446 |
| temporal_q8 | 0.83333 | 4.1372 | 0.55046 | 0.53158 | 0.77962 | 1 | 12 | 0.54719 | 1.0384 | 0.99832 |
| temporal_q16 | 1 | 12.921 | 0.14421 | 0.139 | 0.77962 | 0 | 6 | — | — | 1 |

### classification, live

| Arm | Original ID | Current anchor MSE | Clean task | Damaged task | Bypass damaged | Accepted | Decisions | Accepted cosine | Norm ratio | Forecast NMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | 0.0125 | 1.3675 | 0.80501 | 0.66764 | 0.77962 | 0 | 0 | — | — | — |
| soft | 0.0125 | 1.541 | 0.78092 | 0.65072 | 0.77962 | 0 | 0 | — | — | — |
| gated | 0.0125 | 1.927 | 0.75944 | 0.64128 | 0.77962 | 0 | 0 | — | — | — |
| combined | 0.0125 | 1.4247 | 0.81055 | 0.69564 | 0.77962 | 0 | 0 | — | — | — |
| consensus_q | 0.0125 | 1.9869 | 0.75814 | 0.66569 | 0.77962 | 0 | 96 | — | — | 1 |
| feasible_q | 0.0125 | 1.9398 | 0.74284 | 0.63379 | 0.77962 | 1.3333 | 96 | 0.54124 | 1.5564 | 1.0014 |
| temporal_q2 | 0.0125 | 1.9474 | 0.74805 | 0.63574 | 0.77962 | 0.66667 | 48 | 0.68973 | 0.73411 | 0.99905 |
| temporal_q4 | 0.0125 | 1.9869 | 0.75814 | 0.66569 | 0.77962 | 0 | 24 | — | — | 1 |
| temporal_q8 | 0.0125 | 1.9869 | 0.75814 | 0.66569 | 0.77962 | 0 | 12 | — | — | 1 |

### autoencoder, frozen

| Arm | Original ID | Current anchor MSE | Clean task | Damaged task | Bypass damaged | Accepted | Decisions | Accepted cosine | Norm ratio | Forecast NMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | 0.91667 | 0.5287 | 0.065172 | 0.065172 | 0.071309 | 0 | 0 | — | — | — |
| soft | 0.95417 | 0.52826 | 0.065167 | 0.065167 | 0.071309 | 0 | 0 | — | — | — |
| gated | 1 | 13.918 | 0.20452 | 0.20471 | 0.071309 | 0 | 0 | — | — | — |
| combined | 0.9625 | 0.5461 | 0.065189 | 0.065189 | 0.071309 | 0 | 0 | — | — | — |
| consensus_q | 1 | 13.918 | 0.20452 | 0.20471 | 0.071309 | 0 | 96 | — | — | 1 |
| feasible_q | 0.9875 | 12.574 | 0.17832 | 0.17843 | 0.071309 | 1 | 96 | 0.85218 | 0.96617 | 0.99892 |
| temporal_q2 | 0.975 | 12.414 | 0.17746 | 0.17759 | 0.071309 | 0.33333 | 48 | 0.95821 | 0.85108 | 0.99845 |
| temporal_q4 | 0.93333 | 7.9077 | 0.15685 | 0.15778 | 0.071309 | 0.33333 | 24 | 0.89228 | 16.611 | 1.1834 |
| temporal_q8 | 1 | 13.918 | 0.20452 | 0.20471 | 0.071309 | 0.33333 | 12 | 0.88408 | 9.0158 | 1.0924 |
| temporal_q16 | 1 | 13.918 | 0.20452 | 0.20471 | 0.071309 | 0.33333 | 6 | 0.7186 | 8.9504 | 1.0675 |

### autoencoder, live

| Arm | Original ID | Current anchor MSE | Clean task | Damaged task | Bypass damaged | Accepted | Decisions | Accepted cosine | Norm ratio | Forecast NMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | 0.0125 | 0.058523 | 0.062874 | 0.068336 | 0.071309 | 0 | 0 | — | — | — |
| soft | 0.6875 | 0.13023 | 0.063448 | 0.067034 | 0.071309 | 0 | 0 | — | — | — |
| gated | 0.0125 | 0.098811 | 0.062979 | 0.068702 | 0.071309 | 0 | 0 | — | — | — |
| combined | 0.57083 | 0.084431 | 0.062958 | 0.06753 | 0.071309 | 0 | 0 | — | — | — |
| consensus_q | 0.0125 | 0.09115 | 0.062849 | 0.068774 | 0.071309 | 0 | 96 | — | — | 1 |
| feasible_q | 0.0125 | 0.09115 | 0.062849 | 0.068774 | 0.071309 | 0 | 96 | — | — | 1 |
| temporal_q2 | 0.0125 | 0.090951 | 0.062845 | 0.06875 | 0.071309 | 0.66667 | 48 | 0.047358 | 0.1781 | 1.0003 |
| temporal_q4 | 0.0125 | 0.09115 | 0.062849 | 0.068774 | 0.071309 | 0 | 24 | — | — | 1 |
| temporal_q8 | 0.0125 | 0.09115 | 0.062849 | 0.068774 | 0.071309 | 0 | 12 | — | — | 1 |

## Pixel benchmark decision

No writer met the encoder improvement and retention criterion on all three seeds. The full raw-image benchmarks were not run.

[Per-seed promotion components](pixel_decision.json)

## CPU storage and timing

80 slots, 784 coordinates, batches of 64. Persistent bytes include cross-batch fingerprints. Transient bytes are the largest of the sampled CPU allocator peaks above the larger endpoint. [Per-step bytes and timing samples](cost.json)

| Arm | Peak persistent tensor bytes | Sampled transient tensor bytes | Sampled Python transient bytes | Mean median write ms |
|---|---:|---:|---:|---:|
| hard | 503040 | 1953888 | 1656 | 3.4204 |
| soft | 503680 | 2661600 | 3144 | 8.9091 |
| gated | 503680 | 2702560 | 3224 | 8.024 |
| combined | 1005440 | 3247280 | 3456 | 9.923 |
| consensus_q | 509952 | 3905632 | 4192 | 12.894 |
| feasible_q | 509952 | 4410256 | 6544 | 14.58 |
| temporal_q2 | 1014656 | 4147656 | 26585 | 13.652 |
| temporal_q4 | 1016704 | 5154024 | 32857 | 14.798 |
| temporal_q8 | 1020800 | 5659000 | 69977 | 12.668 |
| temporal_q16 | 1028992 | 5165272 | 95065 | 12.307 |
| temporal_q2_fp32 | 763776 | 3896776 | 26585 | 14.743 |
| temporal_q4_fp32 | 765824 | 5154024 | 32857 | 14.315 |
| temporal_q8_fp32 | 769920 | 5408120 | 69857 | 12.609 |

![Paired encoder drift geometry](encoder_geometry.png)

![Sparse evidence accumulation and Q](sparse_windows.png)

![Forecast frequency and interval-matched agreement](encoder_votes.png)
