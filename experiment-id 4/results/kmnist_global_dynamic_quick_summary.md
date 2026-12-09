# KMNIST Experiment 4: Global Responsibility-Weighted Dynamic Prototypes Summary

Seeds: 0, 1, 2

## Clean Accuracy & Structural Adaptation

| Variant | Train | Val | Test | Δ vs Direct | Active | Pruned | Coalesced | Spawned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct CNN | 82.93% | 79.47% | 62.83% | - | - | - | - | - |
| Fixed-Capacity Hopfield | 64.23% | 60.87% | 46.83% | -16.00 pp | 10.0 | 0.0 | 0.0 | 0.0 |
| Dynamic Adaptive Hopfield | 72.40% | 68.60% | 53.57% | -9.27 pp | 20.0 | 0.0 | 0.0 | 10.0 |

## Corruption Robustness (Means Across Seeds)

| Corruption | Level | Direct CNN | Fixed-Capacity Hopfield | Dynamic Adaptive Hopfield |
|---|---:|---:|---:|---:|
| gaussian | 0.0 | 62.83% | 46.83% | 53.57% |
| gaussian | 0.5 | 31.63% | 29.90% | 29.23% |
| gaussian | 1.0 | 16.57% | 15.07% | 14.77% |
| salt_pepper | 0.0 | 62.83% | 46.83% | 53.57% |
| salt_pepper | 0.2 | 39.20% | 35.33% | 36.97% |
| occlusion | 0 | 62.83% | 46.83% | 53.57% |
| occlusion | 7 | 60.93% | 43.93% | 50.83% |

Raw JSON metrics: [kmnist_global_dynamic_quick.json](kmnist_global_dynamic_quick.json).
