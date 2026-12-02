# Experiment 7 GASS retrieval UI

Run either launcher from the repository root.

```powershell
.\.venv\Scripts\python.exe "experiment-id 7/mnist_autoencoder_ui_gass_proof.py" --device cuda
.\.venv\Scripts\python.exe "experiment-id 7/fashion_autoencoder_ui_gass_proof.py" --device cuda --reader matrix_keys_learned
```

On **Reconstructions**, choose **GASS retrieval → Similarity** to use the bank's configured Read score and Read β. Choose **Matrix**, then select raw-logit, sigmoid, Dice-kernel, Dice-anchored, local affine, learned routing, learned keys, or residual ridge with GASS or random landmarks. Switch readers during training or on the last displayed image pair after training stops. The preview identifies the displayed reader and its bank epoch for matrix retrieval. The Direct, EMA and Dynamic rows provide comparison outputs. The default is Dice similarity at β = 80, with 20 training epochs and one warm-up epoch.

Matrix readers use the bank snapshot taken after each epoch's structural update. Random initialization also supplies an initial snapshot before the first batch. Before a warm-up bank initializes, the GASS row shows the direct reconstruction. The selected reader drives GASS reconstructions and minibatch reconstruction MSE. An epoch's training MSE can include multiple readers if you switch mid-epoch. The image captions give the MSE for the displayed readout.

Each snapshot fits a learned reader on first use and caches it for that epoch. It uses the selected dataset's **training reference window** and Gaussian corruption (σ = 0.30) paired with clean features from the same network. The matrix hyperparameters use the seed-0 MNIST validation presets on both datasets. With encoder-bottleneck placement, the reader operates on latent features and the decoder renders its output. The bank's write objective, structural acceptance and MARC checks use the configured similarity reader. The trained matrix keys belong to the readout snapshot.

The full offline benchmark fits learned readers on all 55,000 fitting images. The report includes the matched controls, per-seed measurements and reproduction commands. [Full warm-up benchmark](FULL_WARMUP_RESULTS.md)
