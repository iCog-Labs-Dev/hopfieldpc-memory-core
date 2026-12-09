# Fashion-MNIST Experiment 4: Global Responsibility-Weighted Dynamic Prototypes Summary

Seeds: 0, 1, 2

## Clean Accuracy & Structural Adaptation

| Variant | Train | Val | Test | Δ vs Direct | Active | Pruned | Coalesced | Spawned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct CNN | 97.25% | 92.08% | 91.67% | - | - | - | - | - |
| Fixed-Capacity Hopfield | 88.14% | 84.93% | 84.23% | -7.44 pp | 10.0 | 0.0 | 0.0 | 0.0 |
| Dynamic Adaptive Hopfield | 93.76% | 90.05% | 89.60% | -2.08 pp | 17.3 | 0.0 | 12.7 | 20.0 |

## Corruption Robustness (Means Across Seeds)

| Corruption | Level | Direct CNN | Fixed-Capacity Hopfield | Dynamic Adaptive Hopfield |
|---|---:|---:|---:|---:|
| gaussian | 0.0 | 91.67% | 84.23% | 89.60% |
| gaussian | 0.1 | 84.25% | 78.90% | 84.58% |
| gaussian | 0.2 | 56.44% | 59.94% | 61.53% |
| gaussian | 0.3 | 32.27% | 38.04% | 36.56% |
| gaussian | 0.5 | 16.06% | 18.75% | 17.98% |
| gaussian | 0.7 | 12.80% | 13.71% | 13.59% |
| gaussian | 1.0 | 11.40% | 11.69% | 11.93% |
| salt_pepper | 0.0 | 91.67% | 84.23% | 89.60% |
| salt_pepper | 0.05 | 64.21% | 64.26% | 66.72% |
| salt_pepper | 0.1 | 43.35% | 46.85% | 46.79% |
| salt_pepper | 0.2 | 25.14% | 29.17% | 28.48% |
| salt_pepper | 0.3 | 18.27% | 20.62% | 20.27% |
| salt_pepper | 0.4 | 14.59% | 16.30% | 16.07% |
| occlusion | 0 | 91.67% | 84.23% | 89.60% |
| occlusion | 7 | 86.50% | 80.14% | 85.11% |
| occlusion | 10 | 82.19% | 76.31% | 80.97% |
| occlusion | 14 | 72.05% | 67.65% | 72.05% |

Raw JSON metrics: [fashion_mnist_global_dynamic.json](fashion_mnist_global_dynamic.json).
