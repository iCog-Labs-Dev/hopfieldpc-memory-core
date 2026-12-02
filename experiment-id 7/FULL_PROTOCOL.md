# Full warm-up matrix retrieval comparison

The primary outcome is mean Bernoulli KL from the clean decoder probabilities to the retrieved probabilities on MNIST with Gaussian input noise σ = 0.30. The primary reference reader is the user's Dice configuration at β = 80. Pixel MSE uses the original clean images as targets. Lower values are better for both metrics.

## Bank training

Use seeds 0, 1 and 2 and the full preset. A fixed seed-917 permutation assigns the official training split to 55,000 training and 5,000 validation images. Each seed trains for 20 epochs at batch size 128 and learning rate 0.001 with the same GASS training and end-of-epoch functions used by the UI. Train the autoencoder on clean images. Initialize the bank from the 256-image training reference after epoch 1, then write clean decoder logits to the bank as in the UI. Use 20 initial slots, 2–80 active slots, patience 2, merge threshold 0.90, support fraction 0.10, minimum child mass 1, edit budget 5 and read β = 80. Save each epoch for restart and audit. Freeze the final decoder and bank before comparing readers.

## Readers and selection

Use the same bank, noisy queries and clean targets for every within-seed comparison. Select settings separately for each seed by average KL on the 5,000 validation images with σ = 0.30. Lock those settings across all test conditions. Report the validation-selected winner among memory-only readers separately from the best test-set score.

| Reader | Tuning or fitting |
|---|---|
| Direct decoder, Dice at β = 80, nearest Dice key | Fixed controls |
| Tuned Dice | β in 10, 20, 40, 80, 160, 320 |
| Raw-logit matrix simplex | 8 or 64 iterations, τ in 0.001, 0.05, 0.5 |
| Sigmoid matrix simplex | 8 or 64 iterations, τ in 0.000001, 0.0001, 0.01 |
| Dice-kernel matrix simplex | Fit a convex combination under the pairwise Dice kernel, 8 or 64 iterations, τ in 0.00001, 0.001, 0.05 |
| Dice-anchored matrix simplex | Fit in the Dice kernel with a squared penalty around each query's β = 80 Dice weights. Use 8 or 64 iterations and penalty 0.01, 1 or 100 |
| Matrix with learned keys and matched frozen-key control | Start at the warm-up bank's keys. Train only the key logits through eight unrolled Dice-kernel simplex steps, anchored at β = 80 with penalty 1. Use a fixed trace bound for the gradient step, Adam with learning rate 0.01, batch size 512 and 20 epochs. Compare with the same eight steps and trace bound at the initial keys. Both arms retain the original slot priors and values |
| Local affine matrix | Fit signed coefficients summing to one on the 2, 4 or 8 closest Dice keys, regularization 0.001 or 0.05 |
| Learned convex routing matrix | Initialize with Dice β = 80, train a matrix that corrects the slot logits for 20 epochs with clean-target KL. Values and keys stay fixed |
| Residual ridge matrices | Add a learned probability correction to the direct decoder. Match GASS keys with an equal-size control using random training landmarks. Select ridge penalty in 0.0001, 0.001, 0.01, 0.1, 1, 10 for each |

Only the learned-key reader, fitted routing matrix and residual heads receive additional noisy/clean training pairs. Generate these pairs from the 55,000 training images with σ = 0.30. The learned-key phase keeps the post-warm-up bank's slot layout and values fixed. For the offline diagnostic, let the target-aware oracle find a convex blend of the frozen values for each clean target and report its Frank–Wolfe gap.

## Test outcomes

Use all 10,000 official test images for clean input, Gaussian σ = 0.15, 0.30 and 0.50, salt-and-pepper probability 0.15 and 9×9 occlusion. Report per-seed results, per-digit errors, paired differences to Dice and the direct decoder, and synchronized GPU read latency after warm-up. Use the three paired seed differences for a descriptive 95% Student interval on the primary task. These intervals have two degrees of freedom. Secondary corruptions and families are exploratory. Keep supervised correction results separate from autonomous retrieval via stored values.

For each iterative simplex reader, audit the first 1,024 Gaussian σ = 0.30 test examples with the selected penalty and a 512-iteration comparison solve. Record feasibility error, objective gaps and retrieval KL without using the audit to select or change the reader.
