# KMNIST Experiment 4: Global Responsibility-Weighted Dynamic Prototypes Summary

Seeds: 0, 1, 2

## Clean Accuracy & Structural Adaptation

| Variant | Train | Val | Test | Δ vs Direct | Active | Pruned | Coalesced | Spawned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct CNN | 99.70% | 98.03% | 94.94% | - | - | - | - | - |
| Fixed-Capacity Hopfield | 99.40% | 97.79% | 93.87% | -1.06 pp | 10.0 | 0.0 | 0.0 | 0.0 |
| Dynamic Adaptive Hopfield | 99.43% | 97.81% | 93.94% | -1.00 pp | 26.7 | 0.0 | 26.3 | 43.0 |

## Corruption Robustness (Means Across Seeds)

| Corruption | Level | Direct CNN | Fixed-Capacity Hopfield | Dynamic Adaptive Hopfield |
|---|---:|---:|---:|---:|
| gaussian | 0.0 | 94.94% | 93.87% | 93.94% |
| gaussian | 0.1 | 93.82% | 92.47% | 92.88% |
| gaussian | 0.2 | 86.91% | 85.18% | 85.91% |
| gaussian | 0.3 | 67.15% | 66.23% | 67.12% |
| gaussian | 0.5 | 32.85% | 34.12% | 34.50% |
| gaussian | 0.7 | 20.90% | 21.69% | 21.52% |
| gaussian | 1.0 | 15.24% | 15.51% | 15.33% |
| salt_pepper | 0.0 | 94.94% | 93.87% | 93.94% |
| salt_pepper | 0.05 | 84.29% | 82.36% | 83.36% |
| salt_pepper | 0.1 | 68.21% | 67.09% | 68.04% |
| salt_pepper | 0.2 | 44.07% | 44.26% | 45.17% |
| salt_pepper | 0.3 | 30.46% | 31.63% | 31.83% |
| salt_pepper | 0.4 | 22.80% | 23.84% | 23.68% |
| occlusion | 0 | 94.94% | 93.87% | 93.94% |
| occlusion | 7 | 92.01% | 90.60% | 90.79% |
| occlusion | 10 | 86.53% | 84.89% | 84.86% |
| occlusion | 14 | 71.80% | 70.75% | 70.12% |

Raw JSON metrics: [kmnist_global_dynamic.json](kmnist_global_dynamic.json).
