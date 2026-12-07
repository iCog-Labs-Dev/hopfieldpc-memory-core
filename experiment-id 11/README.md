# Experiment 11 — Online GASS with one vector per prototype

## Hopfield GASS for associative recall

[Mathematical reference and worked examples](HOPFIELD_GASS_MATH.md)

The spatiotemporal drift study compares a feasible single-batch quorum with windows of 2, 4, 8 and 16 writes. Use `--hopfield-write feasible_q` or, for example, `--hopfield-write temporal_q4`. Several windows tracked sparse synthetic translation. None qualified for a change to the hard-assignment default in the learning-encoder benchmark. [Mathematics and interpretation](TEMPORAL_CONSENSUS.md) · [Per-seed measurements and figures](results/temporal_consensus/REPORT.md)

The cross-prototype consensus study tests whether several independently supported slots can forecast a shared displacement. Select `--hopfield-write consensus_q` or `--hopfield-write consensus_predict` in the existing launchers or either reconstruction UI. [Equations, limits and reproduction](CONSENSUS.md) · [Results and figures](results/consensus/REPORT.md)

The adaptive drift study compares an uncertainty-aware gate and an independent, delayed innovation estimate with hard and soft writes. Use `--hopfield-write uncertain`, `innovation`, `combined` or `bounded` to select an experimental arm. Hard assignment is the default. [Mathematics and interpretation](ADAPTIVE_DRIFT.md) · [Eight-arm benchmarks](results/adaptive_drift/REPORT.md)

The experimental compatibility-gated writer can withhold evidence from distant prototypes. Select the **Hopfield GASS write arm** in either reconstruction UI or use `--hopfield-write gated` in the standalone, classification or autoencoder runner. [Maths, seven comparison arms and reproduction](COMPATIBILITY_WRITES.md) · [Three-seed benchmarks and figures](results/compatibility/REPORT.md)

The standalone experiment defaults to `HopfieldGASS`. Give it a vector or a batch of numeric vectors. Each distinct observation occupies one slot until capacity. At capacity, a novel observation can replace a prototype when it reduces nearest-prototype squared error over the incoming batch and the old centers. Assigned observations then move the centers by per-slot scalar Kalman gains. The local process variance tracks squared center motion with an exponential average of weight 0.1.

### Toggle global soft writes

In either autoencoder UI, set **Experiment 11 write responsibility** before selecting **Start Training**. The classifier, autoencoder benchmark and standalone pixel runner accept the same choices on the command line.

| UI setting | CLI option | Hopfield GASS | Adaptive Recall GASS |
|---|---|---|---|
| Bank defaults | Omit the flag | Nearest prototype | Global soft |
| Global soft | `--global-soft-write` | Global soft | Global soft |
| Winner only | `--no-global-soft-write` | Nearest prototype | Highest write evidence |

Hopfield GASS applies soft writes during the Kalman update. Each observation distributes one unit of evidence over all occupied slots using centered cosine similarity. The fractional totals determine the slot means, residual variances and gains. Enrollment still stores each distinct observation exactly until capacity. To exercise the toggle, present additional observations after filling the bank. Adaptive Recall GASS uses its existing cue responsibilities. In its two-view legacy profile it averages the two views before selecting a winner. The switch controls the two Experiment 11 banks; the historical comparison arms use their original write rules. [Write equations and worked example](HOPFIELD_GASS_MATH.md)

```powershell
python "experiment-id 11/run_mnist.py" --task classification --compare-hopfield-gass --global-soft-write
python "experiment-id 11/standalone_pixel_recall.py" --capacity 80 --train-limit 320 --epochs 1 --global-soft-write
```

```python
from hopfieldpc.gass import HopfieldGASS

memory = HopfieldGASS(capacity=80, global_soft_write=True)
memory.write(patterns)
recalled = memory.read(cues)
```

The read is one modern Hopfield update. Let $P$ contain the stored rows, $c$ be their mean, and $s$ their RMS distance from $c$ (use one for a constant bank). Each address is the unit vector $a(x)=[x-c,s]/\|[x-c,s]\|$. The extra coordinate preserves length information, including for scalar inputs. The output is $\operatorname{softmax}(\beta a(q)a(P)^\top)P$. For two or more distinct slots, the smallest pairwise cosine gap sets the inverse temperature so competing slots have at most $10^{-4}$ combined weight at an exact stored address in exact arithmetic. The implementation floors the gap at machine precision. The reader receives only the cue and treats every zero as an ordinary coordinate value.

Run `standalone_pixel_recall.py --train-limit 80 --batch-size 8` for enrolled-pattern recall or omit the limits for 60,000 training images compressed to 80 prototypes. Both runs also evaluate unseen images. Use `--memory proposal` to reproduce the historical scalar-residual reader. The autoencoder UIs include a **Hopfield GASS** row. The classifier and autoencoder command `run_mnist.py --compare-hopfield-gass` measures it alongside the earlier reader on the same trained model and test cues.

With the official `hflayers` package installed, `compare_jku_recall.py` checks three seeds against both a static cosine JKU read at scaling 20 and a JKU read using identical addresses and scaling to GASS. [JKU benchmark and metrics](results/jku_associative_recall.json) · [Standalone implementation](../src/hopfieldpc/gass/associative.py) · [JKU Hopfield layers](https://github.com/ml-jku/hopfield-layers)

## Current implementation

The default MNIST run trains a classifier and an autoencoder for 20 epochs. Each model has its own memory, which starts on the first minibatch, addresses up to 80 prototypes with norm-corrected Hopfield scores, and estimates a separate process variance for each prototype. The earlier two-view experiments below use `--profile legacy`. [Online writes](online_gass.py) · [Frozen reader](gass_reader.py)

### MNIST and Fashion-MNIST comparison UIs

**Adaptive Recall GASS** is the Experiment 11 proposal with per-prototype process noise and calibrated recall. Launch either autoencoder UI from the repository root. Each uses the shared reconstruction controls and prototype galleries from the earlier experiments.

```powershell
.\.venv\Scripts\python.exe "experiment-id 11/mnist_autoencoder_ui_gass_proof.py"
.\.venv\Scripts\python.exe "experiment-id 11/fashion_autoencoder_ui_gass_proof.py"
```

Each launcher opens its saved comparison when the report exists. Select **Start Training** to train one autoencoder and its six memory banks. **Reconstructions** shows the same test image across all methods. Each epoch publishes a frozen preview. **Apply** updates pixel noise on that preview, including after training. The hidden-damage column independently corrupts the clean embedding with 35% zero erasure and Gaussian noise at 0.35 times its RMS. Pixel corruption supports Gaussian noise, salt and pepper, and square occlusion, with occlusion level expressed as a fraction of image width. **Memory banks** switches between decoded prototypes and their stored coordinates. **Held-out comparison** shows final pixel MSE against clean target images under the conditions selected at Start.

| Method | How the comparison trains and reads the bank |
|---|---|
| Direct | Sends the cue straight to the shared decoder. |
| EMA | Assigns each clean embedding to its nearest prototype and moves that prototype toward its minibatch mean with weight 0.1. |
| Fixed | Uses the earlier fixed-capacity Kalman–momentum bank. Its prototype count stays fixed while its values learn. |
| Dynamic | Uses the earlier Kalman–momentum bank with epoch-level structural updates. EMA, Fixed, and Dynamic use the earlier reconstruction UI's dot-product Hopfield read. |
| GASS | Uses the earlier safeguarded key/value bank with the encoder-bottleneck cosine profile, squared retrieval loss, and guarded writes. |
| Adaptive Recall GASS | Uses detached clean targets, corrupted hidden cues, minibatch resizing, local adaptive $Q_j$, and the training-calibrated cue-only posterior. |
| Hopfield GASS | Enrolls detached vectors, adapts bounded prototypes, and returns a single Hopfield update over the stored values. |

The default is one 20-epoch run with seed 42 per dataset. All methods share one 32-coordinate encoder, decoder, training order and held-out corruption draws. EMA and Fixed use all 80 slots. Dynamic and GASS start with 20 and can grow to 80. The four earlier methods initialize from the same training reference after epoch one. Adaptive Recall GASS starts with one prototype on the first minibatch. It alone uses the proposal's paired hidden corruption during writing and reader calibration. These are comparisons of the complete methods. The JSON includes final and historical slot counts and paired, per-image 95% intervals for Adaptive Recall GASS versus every other method.

Append `--benchmark` to either launch command to run the same comparison without Tk. The default writes a dataset-specific JSON under `experiment-id 11/results`. Append `--quick --epochs 2` for a run with 2,000 training and 1,000 test images. [Comparison code](reconstruction_comparison.py) · [Shared UI](reconstruction_ui.py)

#### Five-memory results

Each dataset used a fresh autoencoder, 60,000 training images, 20 epochs and 10,000 test images with seed 42. Values are mean squared pixel errors against the original clean image. The noisy-image condition used Gaussian pixel noise with standard deviation 0.30. The hidden-damage condition used a clean image with corruption applied after encoding.

| Method | MNIST clean | MNIST noisy image | MNIST damaged hidden | Fashion clean | Fashion noisy image | Fashion damaged hidden |
|---|---:|---:|---:|---:|---:|---:|
| Direct | **0.00773** | 0.03313 | 0.08098 | **0.01083** | **0.02820** | 0.06598 |
| EMA | 0.05245 | 0.05778 | 0.06887 | 0.05625 | 0.06151 | 0.06461 |
| Fixed | 0.06728 | 0.06570 | 0.07497 | 0.05869 | 0.05722 | 0.06406 |
| Dynamic | 0.06774 | 0.06641 | 0.07503 | 0.05769 | 0.05596 | 0.06305 |
| GASS | 0.04383 | 0.04924 | 0.05875 | 0.02836 | 0.04179 | 0.04003 |
| Adaptive Recall GASS | 0.00959 | **0.03305** | **0.05026** | 0.01305 | 0.02840 | **0.03619** |

Under hidden damage, Adaptive Recall GASS reduced pixel MSE relative to the earlier GASS by 0.00849 on MNIST (paired 95% interval for the reduction 0.00814 to 0.00885) and 0.00384 on Fashion-MNIST (0.00340 to 0.00427). Adaptive Recall GASS ended with 17 and 30 slots respectively. The earlier GASS ended with 79 and 61. On clean images, Direct had the lowest error on both datasets. These intervals measure variation across test images for one training seed. [MNIST report](results/mnist_five_memories_seed42.json) · [Fashion-MNIST report](results/fashion-mnist_five_memories_seed42.json)

### Proposal training and inference

```sh
python "experiment-id 11/run_mnist.py" --epochs 20 --output "experiment-id 11/results/mnist_proposal_local_q_seed42.json"
```

1. **Write before backpropagation.** Let $q_i$ be the observed training cue and $y_i$ the detached clean target. Resizing and the Kalman write guard use $\sum_i\|r(q_i)-y_i\|^2/(Bd)$. Responsibilities $a_{ij}$ computed from the current cue and selected layout supply the write mass $n_j=\sum_i a_{ij}$. A rejected write keeps the predicted uncertainty $P_j+Q_j$. The shared $R$ uses the smoothed weighted squared residual with the existing variance floor. The write guarantee compares layouts at the same $R$. Clean recall is logged separately as a diagnostic.
2. **Update local plasticity after backpropagation.** Re-encode the same training inputs once after the direct model optimizer step. With $u_i=\|E_{\theta_{t+1}}(x_i)-E_{\theta_t}(x_i)\|^2/d$, set $Q_{j,t+1}=(1-\beta)Q_{j,t}+\beta\sum_i a_{ij}u_i/n_j$ for positive mass. A slot with zero mass retains its estimate. The next write uses the updated $Q_j$ in $P_j^-=P_j+Q_j$. The initial process variance is 0.01 and $\beta=0.1$. Surviving slots retain their own $Q_j$ through resizing. Newly created or merged slots start at the current global drift estimate.
3. **Calibrate and freeze.** Estimate positive coordinate dispersions around the final centers from clean training representations. Fit cue-based estimates of additive noise on surviving coordinates and total corruption on paired training representations. With full MNIST the runner uses two disjoint subsets of 12,000 training images. The frozen reader takes only a batch of cues. MNIST uses signed embeddings and a zero-fill convention, so the default `--readout zero-fill` excludes zeros from addressing and completes those coordinates from the posterior mixture. For deployments with legitimate zeros, `--readout unmasked` selects the calibrated scalar residual fallback.

The runner saves paired held-out results and a self-contained inference checkpoint for each task next to the JSON report. The example below loads the classifier and applies the saved reader to a batch of hidden states `q` from the Experiment 11 directory.

```python
import torch
from run_mnist import DigitModel, FrozenGASS

ckpt = torch.load("results/mnist_proposal_local_q_seed42_classification.pt",
                  map_location="cpu", weights_only=True)
model = DigitModel(ckpt["task"], ckpt["dim"]).eval()
model.load_state_dict(ckpt["model"])
memory = FrozenGASS(**ckpt["readers"]["local"])
with torch.inference_mode():
    prediction = model.head(memory.read(q))
```

### Held-out results for the proposal with local process noise

Seed 42 used the full MNIST training set and evaluated 10,000 test images. Bypass and GASS shared the trained model and the same test cues. The corrupted condition erased 35% of hidden coordinates in expectation and added Gaussian noise with standard deviation 0.35 times the clean vector's RMS on surviving coordinates.

| Held-out metric | Clean bypass | Clean GASS | Corrupted bypass | Corrupted GASS |
|---|---:|---:|---:|---:|
| Classifier accuracy | 98.82% | 98.69% | 95.97% | 97.26% |
| Classifier cross-entropy | 0.04078 | 0.07623 | 0.12885 | 0.24681 |
| Autoencoder pixel MSE | 0.00779 | 0.00968 | 0.08110 | 0.04976 |

On corrupted cues, classifier accuracy improved by 1.29 percentage points (paired 95% interval 0.91 to 1.67), while classifier cross-entropy increased. Autoencoder pixel MSE fell by 0.03134 (paired 95% interval for the reduction 0.03093 to 0.03175). On clean cues the autoencoder met the configured absolute MSE equivalence tolerance of 0.002. The classifier exceeded its clean cross-entropy tolerance of 0.02. The intervals describe test-image variation for this seed. This comparison measures the whole memory against bypass. The contribution of local process noise alone would require a matched fixed-process-noise run with the same reader.

The final autoencoder bank had 21 prototypes with $Q_j$ from 0.03622 to 0.05118. The classifier had 23 with $Q_j$ from 0.02262 to 0.04386. [Full report and training history](results/mnist_proposal_local_q_seed42.json) · [Autoencoder checkpoint](results/mnist_proposal_local_q_seed42_autoencoder.pt) · [Classifier checkpoint](results/mnist_proposal_local_q_seed42_classification.pt)

## Earlier two-view baseline and comparisons

**Research question.** Can a memory learn alongside a changing encoder, preserve the model's clean performance, and improve recall from corrupted hidden states? Each prototype has one vector that serves as both its key and its value. All active prototypes compete for each cue. Kalman updates move the vectors, and the bank can spawn, prune, merge, or replace a prototype at any training step.

The optimization target is **average future associative recall under a slot budget**. Clean task parity and improvement under corruption are hypotheses to test. The MNIST implementation trains an autoencoder and a digit classifier, then compares memory and bypass on paired held-out examples. [MNIST runner and results](#7-mnist-autoencoder-and-classification)

## 1. Model, memory, and training examples

At the beginning of training step $t$, let $\theta_t$ be the model parameters, $E_\theta$ the network up to the memory location, and $F_\theta$ the remainder of the network. For input $x_{ti}$ and task target $z_{ti}$ in the current minibatch of size $B_t$,

$$
h_{ti}=E_{\theta_t}(x_{ti}),\qquad
o_{ti}^{\rm direct}=F_{\theta_t}(h_{ti}),\qquad
\mathcal L_t^{\rm model}=\frac{1}{B_t}\sum_i
\ell_{\rm task}(o_{ti}^{\rm direct},z_{ti}).
$$

Use the current forward pass to obtain the memory target $y_{ti}=\operatorname{stopgrad}(h_{ti})\in\mathbb R^d$. The clean cue is $q_{ti}^{0}=y_{ti}$ and a corrupted cue is $q_{ti}^{1}=\mathcal C_t(y_{ti})$. The baseline gives these two views equal weight, $w_0=w_1=1/2$. This makes a clean state its own desired recall, and a corrupted state has the same clean target. Both views together supply **one observation's worth of write evidence**. $B_t=1$ gives the single-hidden-state algorithm.

The model update is $\theta_{t+1}=\operatorname{OptimizerStep}(\theta_t,\nabla_\theta\mathcal L_t^{\rm model})$. All model gradients come from the direct path. The memory reads detached features and performs its own update before model backpropagation. Reuse the same forward pass and give memory corruption its own random stream so enabling memory writes preserves the model's training inputs and randomness.

| Memory quantity | Meaning |
|---|---|
| $p_j\in\mathbb R^d$ | The sole persistent vector of active prototype $j$. It is both the address and the recalled value. |
| $P_j>0$ | One scalar per prototype, the uncertainty about its position. |
| $R_t>0$ | One adaptive global scalar, the effective per-coordinate observation variance. It also sets the read bandwidth. |
| $Q\geq0$ | Fixed process variance added once per fresh model step to account for prototype drift. |
| $K_t,\ K_{\max}$ | The current number of active prototypes and the maximum allowed by the memory budget, with $1\le K_t\le K_{\max}$. |

Choose $R_0>0$, a numerical floor $0<R_{\min}\le R_0$, $Q$, and $K_{\max}\ge1$ in advance. $P$, $Q$, and $R$ are in squared hidden-coordinate units. Seed the empty bank with the first available clean training state, $p_1=y_{\rm seed}$ and $P_1=R_0$. Start scoring and writing with subsequent observations so the seed contributes once. The seeded bank is $M_0$.

## 2. Global read and the single memory loss

For a layout with slot vectors $p_1,\ldots,p_K$, cue $q$, and shared read variance $R$, the score and responsibility are

$$
s_j(q;M,R)=\exp\!\left(-\frac{\lVert q-p_j\rVert^2}{2R}\right),\qquad
a_j(q;M,R)=\frac{s_j(q;M,R)}{\sum_{l=1}^{K}s_l(q;M,R)}.
$$

$$
\boxed{f(q;M,R)=\sum_{j=1}^{K}a_j(q;M,R)\,p_j.}
$$

The responsibilities sum to one over **all active slots** for each cue. The same vector appears inside the distance and in the output sum. Compute the softmax from the log scores for numerical stability.

The squared recall error per coordinate gives both the loss of one cue and the mean loss of a layout on the current minibatch.

$$
e(q,y;M,R)=\frac{1}{d}\lVert f(q;M,R)-y\rVert^2,
\qquad
L_t(M,R)=\frac{1}{B_t}\sum_{i=1}^{B_t}\sum_{v=0}^{1}
w_v\,e(q_{ti}^{v},y_{ti};M,R).
$$

Weighting each batch by its size gives the single **pre-write** objective over the training stream.

$$
\boxed{
\mathcal L_{\rm memory}(T)=
\frac{\sum_{t=1}^{T} B_t L_t(M_{t-1},R_{t-1})}
     {\sum_{t=1}^{T} B_t},
\qquad 1\leq |M_{t-1}|\leq K_{\max}.
}
$$

$M_{t-1}$ is the deployed bank before seeing the targets at step $t$. This distinction prevents a newly stored example from receiving credit for recalling itself. A fixed hardware budget allows recall to select the layout. A smaller layout wins an exact tie. Individual associations may worsen as the average improves.

## 3. One online step

1. Obtain the detached target and both cues. Record the incumbent's pre-write loss from §2.
2. Score any structural candidates nominated on the preceding step, using the same cues, targets, and $R_{t-1}$. Choose the layout as in §4.
3. On the selected layout, compute the Kalman write proposal, score its actual read, and choose whether to take the write.
4. Update the single global variance using **pre-write** residuals. Nominate edits for the next step from the resulting bank.
5. Backpropagate the direct model loss and advance the model optimizer. The next batch supplies fresh features under the updated encoder.

No epoch boundary has special meaning for the memory. The only historical vector needed for prospective growth is one temporary candidate seed. An ordinary minibatch can be discarded after its write.

### 3.1 Fractional evidence and Kalman proposal

Call the layout selected in step 2 $M^\circ$, with vectors $p_j$ and uncertainties $P_j$. The reported pre-write score is the incumbent's score from step 1. The write uses the routing of $M^\circ$ at $R=R_{t-1}$.

$$
a_{ivj}=a_j(q_{ti}^v;M^\circ,R),\qquad
r_{ij}=\sum_v w_v a_{ivj},\qquad n_j=\sum_i r_{ij}.
$$

Here $n_j$ is the fractional mass assigned to slot $j$ on this step. Summing over slots gives $\sum_j n_j=B_t$, or one unit of evidence per source example. The sufficient statistics $n_j$ and $\sum_i r_{ij}y_{ti}$ are transient.

Adding process variance predicts the prior uncertainty for this step. Conditioning on the fractional evidence gives the proposed position and uncertainty.

$$
P_j^-=P_j+Q,\qquad
\widetilde P_j=\left(\frac{1}{P_j^-}+\frac{n_j}{R}\right)^{-1},\qquad
\boxed{\widetilde p_j=p_j+\frac{\widetilde P_j}{R}
\sum_i r_{ij}(y_{ti}-p_j).}
$$

Equivalently, for $n_j>0$ the gain toward the assigned mean target is $g_j=n_jP_j^-/(R+n_jP_j^-)$. For a **single hidden state** with fractional assignment $r_j$, this reduces to

$$
g_j=\frac{r_jP_j^-}{R+r_jP_j^-},\qquad
\widetilde p_j=p_j+g_j(y_t-p_j),\qquad
\widetilde P_j=(1-g_j)P_j^-.
$$

Zero evidence leaves the vector at $p_j$ and the uncertainty at $P_j^-$. A large $R$ weakens each observation. A large $P_j^-$ allows the prototype to move farther. Since the prototype is tied, moving it changes both where the bank looks and what it returns.

### 3.2 Why score the proposed write?

For fixed responsibilities, the Kalman proposal exactly minimizes the following local quadratic over one proposed center $z$.

$$
\frac{\lVert z-p_j\rVert^2}{2P_j^-}
+\frac{1}{2R}\sum_i r_{ij}\lVert y_{ti}-z\rVert^2.
$$

Moving a center changes both the routing and the output. Recompute the responsibilities for the moved bank $\widetilde M$ and use the **global recall loss** in §2 to choose the write, holding $R$ fixed across both reads.

$$
(p_j^{\rm next},P_j^{\rm next})=
\begin{cases}
(\widetilde p_j,\widetilde P_j), & L_t(\widetilde M,R)\le L_t(M^\circ,R),\\
(p_j,P_j^-), & \text{otherwise}.
\end{cases}
$$

Take a tied write so even a zero innovation can register evidence. A rejected write retains predicted uncertainty because its measurement correction was rejected. This is a training decision on a fresh batch. Its post-write score is excluded from the reported online loss.

### 3.3 Adaptive observation variance

Using the responsibilities and centers of $M^\circ$ **before** the Kalman write, compute

$$
s_t^{\rm obs}=\frac1{B_t d}\sum_i\sum_j r_{ij}\lVert y_{ti}-p_j\rVert^2,
\qquad
\boxed{R_t=\max\!\left(R_{\min},R_{t-1}+\alpha_t(s_t^{\rm obs}-R_{t-1})\right).}
$$

Use $\alpha_t=1/(t+1)$ for the baseline, with $t=1$ on the first fresh write after seeding. While the floor is inactive, starting from $R_0$ this gives the arithmetic mean of the minibatch estimates and $R_0$. If the floor raises an estimate, subsequent steps carry that correction forward. A fixed $\alpha$ is a distinct tracking variant for an encoder that continues to drift. $R_t$ estimates residual variance under the current assignments. It can include variation within a prototype, incorrect routing, and a lagging prototype.

## 4. Online growth, pruning, merging, and replacement

At the end of step $t$, nominate candidates relative to the newly written bank $M_t$. For a single observation the prospective seed is $c=y_t$. For a minibatch, use the clean target of the example with the largest view-averaged recall error on $M^\circ$ before writing. Retain just that candidate vector. Score it on subsequent examples.

| Action | Candidate vectors | Feasibility |
|---|---|---|
| Keep | Use $M_t$. | Always. |
| Spawn | Add $c$ to $M_t$. | $K<K_{\max}$. |
| Prune | Try deleting each $p_j$. | $K>1$. |
| Merge | Nominate the closest distinct pair in squared Euclidean distance. Replace $p_i,p_j$ by $m=(p_i+p_j)/2$. | $K>1$. |
| Replace | Try replacing a slot by $c$. Also try merging the nominated pair and adding $c$ in the freed slot. | At $K=K_{\max}$, with two slots required for merge-and-add. |

The midpoint is an explicit equal-weight convention. On commitment, each new or merged slot gets $P_{\rm new}=R_t$. Surviving slots keep their uncertainties. Candidate layouts can be represented by edit indices and the temporary seed. A candidate read that removes slots $D$ and adds vectors $A$ can reuse the incumbent's sums. For a fixed cue and $R$, let $s(p)=\exp(-\lVert q-p\rVert^2/(2R))$, $Z=\sum_j s(p_j)$ and $V=\sum_j s(p_j)p_j$. Then

$$
f_{\rm candidate}(q)=
\frac{V-\sum_{p\in D}s(p)p+\sum_{p\in A}s(p)p}
     {Z-\sum_{p\in D}s(p)+\sum_{p\in A}s(p)}.
$$

Recomputing the candidate softmax directly avoids numerical cancellation if a removed slot dominates the sums.

**Decision timing.** The baseline nominates candidates on step $t$ and evaluates them on the next fresh minibatch, before writing its targets. Both views of each source observation belong to the same step. The difference in the recall loss from §2 determines the score for each candidate $C$.

$$
\Delta_{t+1}(C)=L_{t+1}(C,R_t)-L_{t+1}(M_t,R_t).
$$

Keep is a candidate with $\Delta=0$. Choose the lowest score, break exact ties by smaller capacity, then favor the incumbent and use stable slot order for any remaining tie. Commit at most one structural transaction per step. The next Kalman write operates on the selected layout. Rebuild proposals from the new bank after that write. For $B_t=1$, a layout decision uses one subsequent example and can be noisy. The full pre-write stream metric measures the consequences of those decisions.

## 5. Clean parity and corruption recovery

At evaluation, freeze **one** model checkpoint and **one** memory snapshot. Evaluate the same examples and corruption realizations in both readout modes, using $v=0$ for clean cues and $v=1$ for corrupted cues.

$$
o_{iv}^{\rm bypass}=F_\theta(q_i^v),\qquad
o_{iv}^{\rm memory}=F_\theta(f(q_i^v;M,R)).
$$

For a lower-is-better task loss define the paired difference

$$
D_v=\frac1{N_{\rm test}}\sum_i\left[
\ell_{\rm task}(o_{iv}^{\rm memory},z_i)
-\ell_{\rm task}(o_{iv}^{\rm bypass},z_i)
\right].
$$

- For **clean parity**, define a task-appropriate equivalence tolerance $\epsilon_{\rm clean}$ before evaluation. The desired effect is $|D_0|\le\epsilon_{\rm clean}$. Report the paired difference and its uncertainty. A parity claim requires the uncertainty interval to lie inside the equivalence bounds.
- For **corruption recovery**, the desired task effect is $D_1<0$. Also report the paired hidden-state MSE difference $\frac{1}{N_{\rm test}d}\sum_i(\lVert f(q_i^1;M,R)-y_i\rVert^2-\lVert q_i^1-y_i\rVert^2)$. This distinguishes a more accurate hidden state from an improvement in the downstream task.
- To measure **memory usage and learning**, report pre-write recall error separately on clean and corrupted cues, $K_t$ over training, and committed spawns, prunes, merges, and replacements. Classification can additionally report paired accuracy differences. Regression can report target-space MSE.

If the erasure mask is genuinely available, a separate known-mask diagnostic may score only trusted coordinates in the distance and copy those coordinates to the output. For trusted-coordinate mask $b\in\{0,1\}^d$,

$$
a_j^b\ \propto\ \exp\!\left(-\frac{\lVert b\odot(q-p_j)\rVert^2}{2R}\right),
\qquad
f_b(q)=b\odot q+(1-b)\odot\sum_j a_j^b p_j .
$$

The primary parity test uses the ordinary memory read on clean inputs. Detaching memory keeps the model's training pathway identical. Equality of its **predictions** with the read enabled is an empirical outcome.

For the repository context, the earlier safeguarded bank maintained separate keys and values, and the paired comparison in Experiment 10 illustrates why the same checkpoint matters when bypassing a trained representation. [Earlier GASS implementation](../src/hopfieldpc/gass/bank.py) · [Experiment 10 paired evaluation](<../experiment-id 10/RESULTS.md>)

## 6. Lean verification

**Step guarantee.** For each valid incumbent, the selected layout stays within the slot budget. For every proposed layout within budget, the selected layout has equal or lower two-view recall MSE on the decision batch. The write then takes the lower of the selected layout's MSE and the moved layout's MSE after routing is recomputed. Consequently the combined step satisfies

$$
L_t(M_{\mathrm{after\ write}},R_{t-1}) \leq L_t(M_{t-1},R_{t-1}).
$$

Both sides use exactly the same cues, targets, and bandwidth. The pre-write objective in §2 records the right-hand side. The next observation can reveal a cost that was invisible to this decision. [Structure and write proofs](lean/Experiment11/Structure.lean) · [Pre-write stream proof](lean/Experiment11/Recall.lean)

| Question | Machine-checked result |
|---|---|
| How much evidence arrives? | Every slot has positive responsibility in a nonempty bank. Responsibilities sum to one for each cue. The total fractional write mass of the paired views is exactly the number of source examples. [Read proofs](lean/Experiment11/Read.lean) |
| What does the Kalman write optimize? | Its innovation-form vector is the unique minimizer of the fixed-responsibility quadratic for positive prior and observation variances and nonnegative evidence. The posterior stays positive and is at most the predicted variance. The variance after either write decision is positive. The adaptive bandwidth stays between the floor and the larger of the previous bandwidth and current residual estimate when the previous bandwidth satisfies the floor. [Write proofs](lean/Experiment11/Write.lean) |
| What do the resize rules preserve? | Subtracting removed score sums and adding new ones gives exactly the full recomputed read for a nonempty candidate, including repeated vector values. Selection minimizes loss over the supplied feasible candidates, then slot count. Stable order resolves remaining ties. The seed maximizes paired recall error, and the nominated distinct pair minimizes squared separation. Concrete one- and two-slot cases check candidate contents below and at capacity. [Selection proofs](lean/Experiment11/Structure.lean) · [Nomination proofs](lean/Experiment11/Nominations.lean) |
| When does a corrupted cue improve? | If the responsibility-weighted squared distances from the slots to the clean target average less than the bypass squared error, the memory strictly improves hidden-state MSE on that cue. If two equally likely targets produce the same corrupted cue, any common read incurs average per-coordinate MSE of at least $\lVert y_1-y_2\rVert^2/(4d)$. [Recall proofs](lean/Experiment11/Recall.lean) |

### Counterexamples

- **A raw Kalman write can damage recall on its own batch.** Put the two scalar slots at $-1$ and $1$, with $P=(2,1/2)$, $R=1$, and $Q=0$. Both cues and the target are zero. Initial responsibilities are equal, so the read is exactly zero. The raw write moves the slots to $-1/2$ and $4/5$. Recomputed Gaussian routing produces a strictly positive read. Lean proves the guard rejects this proposal. [Proof](lean/Experiment11/Examples.lean)
- **An accepted write can increase average future error.** Seed one slot at $0$ with $P=R=1$ and $Q=0$. On target $1$, the guard accepts a move to $1/2$, reducing that batch's MSE from $1$ to $1/4$. The next target is $0$. The two-step mean measured before each write is $(1+1/4)/2=5/8$. Freezing the original bank gives $(1+0)/2=1/2$. The seed observation is excluded from both means. [Proof](lean/Experiment11/Examples.lean)
- **Detachment alone gives no universal clean parity.** For an identity regression head, clean cue and target $1$, and a single slot at $0$, bypass has squared error $0$ and the memory path has squared error $1$. [Proof](lean/Experiment11/Examples.lean)

Run the default target from the repository root with Lean 4.19.0 and the pinned dependencies. The build audits the transitive axioms of the Experiment 11 theorems and fails on a proof placeholder or a dependency outside Lean's standard classical foundations. [Build and audit](lean/Experiment11.lean)

~~~sh
cd "experiment-id 11/lean"
lake build
~~~

The verified build, including the adaptive-process-noise results in §8 and Hopfield identities in §9, contains 43 explicitly stated public theorems. The audit covered 82 theorem declarations including helpers and generated equations, and found only `propext`, `Quot.sound`, and `Classical.choice`. Two temporary fault injections exercised the original checks. Forcing unconditional Kalman acceptance broke `write_loss_eq_min`, and inserting an unfinished private proof caused the axiom audit to fail.

The proofs use exact real arithmetic on finite hidden vectors. Selection compares the nominated candidates. The combined step theorem accepts any per-slot prior supplied for the selected layout. A training implementation must carry surviving slots' uncertainties, initialize new ones, and pass nominations to the next batch as specified in §4. Floating-point behavior, optimizer and random-stream isolation, and held-out task performance require separate tests.

## 7. MNIST autoencoder and classification

Run from the repository root with the project environment and torchvision installed. The default command trains both tasks on the 60,000 official training images for two epochs and evaluates each final model and bank on the 10,000 official test images.

~~~sh
python "experiment-id 11/run_mnist.py" --profile legacy
python -m pytest -q "experiment-id 11/tests/test_online_gass.py"
~~~

Use `--task autoencoder` or `--task classification` for one task. Use `--output PATH` to save another run, and `--train-limit` and `--test-limit` for a smaller run. Set `--erase-prob 0` for Gaussian noise alone or `--noise-std 0` for erasure alone. Run with `--help` for all settings. [Training and evaluation code](run_mnist.py) · [Memory implementation](online_gass.py)

Each task trains its own convolutional encoder with 32 signed hidden coordinates. The autoencoder's decoder minimizes mean squared pixel error on clean images in $[0,1]$. The classifier's linear head minimizes digit cross-entropy. The memory observes each detached clean hidden state before backpropagation. It fits at most 16 slots with $R_0=1$, $R_{\min}=10^{-6}$, and $Q=0.01$. All slot comparisons and writes use double precision. The first training image seeds the bank, leaving 119,999 scored presentations per task over both epochs.

For each corrupted cue, each hidden coordinate is independently erased with probability 0.35. Retained coordinates receive independent Gaussian noise with standard deviation 0.35 times that image's clean hidden-state RMS. The model, data shuffle, training corruption, and test corruption use separately seeded streams. The memory receives the corrupted values without an erasure mask. Test evaluation performs no writes and gives both readout modes the same cue.

### Held-out results

One CPU run used seed 42, Adam at 0.001, and batches of 256. Task losses and hidden MSE are lower-is-better. Accuracy is higher-is-better. The intervals below are approximate paired 95% intervals for memory minus bypass, calculated from per-image differences. They describe variation across test images for this trained model and corruption draw. [Full metrics and training history](results/mnist.json)

| Held-out metric | Cue | Bypass | GASS | Paired difference [95% interval] |
|---|---|---:|---:|---:|
| Autoencoder pixel MSE | Clean | 0.02045 | 0.05766 | +0.03722 [+0.03670, +0.03773] |
| Autoencoder pixel MSE | Corrupted | 0.08030 | 0.06833 | −0.01197 [−0.01248, −0.01146] |
| Autoencoder hidden MSE | Corrupted | 68.503 | 24.455 | −44.048 [−44.514, −43.582] |
| Classifier accuracy | Clean | 97.68% | 95.01% | −2.67 pp [−3.05, −2.29] |
| Classifier accuracy | Corrupted | 91.66% | 80.81% | −10.85 pp [−11.60, −10.10] |
| Classifier cross-entropy | Clean | 0.06806 | 0.37285 | +0.30479 [+0.27696, +0.33263] |
| Classifier cross-entropy | Corrupted | 0.26457 | 0.99455 | +0.72998 [+0.69060, +0.76935] |
| Classifier hidden MSE | Corrupted | 8.775 | 5.425 | −3.350 [−3.459, −3.240] |

GASS improved image reconstruction from corrupted hidden states in this run. For classification, a more accurate corrupted hidden vector still gave worse digit predictions. Both tasks missed the clean-equivalence bounds specified before evaluation (±0.002 pixel MSE and ±0.02 cross-entropy). These bounds are experiment settings.

Across training, corrupted hidden-state MSE measured **before each write** was 12.546 with memory versus 39.765 with bypass for the autoencoder, and 5.012 versus 7.490 for the classifier. The report records clean and corrupted pre-write losses by epoch, structural decisions, accepted writes, and the slot count after every fresh batch. [Machine-readable report](results/mnist.json)

### Extending training to 20 epochs

Both tasks ran from the same initialization with seed 42 and the original settings, including memory writes from the first minibatch. Their histories for epochs 1 and 2 matched the earlier run exactly. Each bank scored 1,199,999 training presentations before writing and finished with 16 slots. The table compares frozen models on the same 10,000 official test images. The final column gives the approximate paired 95% interval for the 20-epoch GASS-minus-bypass difference. [20-epoch metrics and histories](results/mnist_20epochs.json)

| Held-out metric | Cue | 2 epochs, bypass | 2 epochs, GASS | 20 epochs, bypass | 20 epochs, GASS | 20-epoch difference [95% interval] |
|---|---|---:|---:|---:|---:|---:|
| Autoencoder pixel MSE | Clean | 0.02045 | 0.05766 | 0.00779 | 0.05966 | +0.05186 [+0.05137, +0.05235] |
| Autoencoder pixel MSE | Corrupted | 0.08030 | 0.06833 | 0.08110 | 0.06786 | −0.01323 [−0.01373, −0.01273] |
| Classifier accuracy | Clean | 97.68% | 95.01% | 98.82% | 98.23% | −0.59 pp [−0.82, −0.36] |
| Classifier accuracy | Corrupted | 91.66% | 80.81% | 95.97% | 92.75% | −3.22 pp [−3.72, −2.72] |

Longer training narrowed the classifier's corrupted accuracy gap from 10.85 to 3.22 percentage points. The corrupted cross-entropy gap grew from 0.730 to 1.208. The autoencoder retained its corrupted reconstruction benefit, while its clean pixel MSE gap grew from 0.03722 to 0.05186. Both tasks again missed their prespecified clean-equivalence margins. These comparisons use one training seed.

~~~sh
python "experiment-id 11/run_mnist.py" --profile legacy --epochs 20 --output "experiment-id 11/results/mnist_20epochs.json"
~~~

## 8. Adaptive Kalman process noise

Can measuring encoder drift improve associative recall while preserving earlier associations? The comparison runs three memories with the **same training encoder** for each task. A uses fixed $Q=0.01$, B uses a shared adaptive $Q$, and C estimates a separate scalar for each prototype. All start at $0.01$. The original two-view recall objective, adaptive observation variance $R$, structural decisions, and acceptance rule apply in every arm.

At step $t$, all banks write using the latest available process variance. After the model optimizer updates $\theta_t$ to $\theta_{t+1}$, one additional detached encoder pass measures the squared displacement per coordinate for each **same training image**:

$$
u_{ti}=\frac{\|E_{\theta_{t+1}}(x_{ti})-E_{\theta_t}(x_{ti})\|^2}{d},
\qquad \delta_t=\frac{1}{B_t}\sum_i u_{ti},
\qquad Q_{t+1}=(1-\beta)Q_t+\beta\delta_t .
$$

Arm B uses $Q_{t+1}$ in the **next** write. Arm C also maintains that global estimate to initialize new slots. Using the two-view pre-write responsibilities $r_{tij}$ of the selected layout and $n_{tj}=\sum_i r_{tij}$, C updates each slot with positive evidence:

$$
Q_{j,t+1}=(1-\beta)Q_{j,t}
 +\beta\,\frac{\sum_i r_{tij}u_{ti}}{n_{tj}} .
$$

A zero-mass slot keeps its estimate. Surviving slots carry their estimates across edits. Spawned, replaced, and merged slots start at the latest global $Q$. The bootstrap image contributes to the global drift measurement and is excluded from the first batch's fractional write evidence. Each prototype still stores one vector. The local variant adds one persistent scalar per slot and uses transient per-batch weights.

For $0\le\beta\le1$, all updated process variances are nonnegative. At fixed positive mass $n$, positive observation variance $R$, and posterior uncertainty $P$, the write gain increases with process variance:

$$
g(Q)=\frac{n(P+Q)}{R+n(P+Q)},\qquad
\frac{\partial g}{\partial Q}=\frac{nR}{(R+n(P+Q))^2}>0 .
$$

Lean verified nonnegativity of both adaptive estimates and strict gain monotonicity at positive mass. The read-loss guard still checks the actual proposal. The drift statistic measures encoder displacement on the current optimization batch. It includes movements in opposite directions that may average out in a prototype's center. Its value therefore serves as a proxy for the process variance of the center. [Kalman proofs](lean/Experiment11/Write.lean)

### Measurement and reproduction

The comparison uses the previous 20-epoch run's 16 slots, seed 42, and hidden-state corruption. Both adaptive arms use $\beta=0.1$, chosen before the run. The test report includes per-image paired differences between each adaptive arm and fixed $Q$, plus comparisons with bypass on the same frozen checkpoint.

- **Prototype movement.** At each epoch, sum the squared coordinate displacement from each selected center to its committed position and divide by the number of slot coordinates scored. A rejected write contributes zero movement. Structural changes are counted separately.
- **Retention.** Save the last 512 scored clean targets and their exact corrupted cues from epoch 1. At each epoch end, score these fixed vectors against the current bank with writes disabled. Compare each bank's epoch-20 error to its own epoch-1 error. The probe measures retention in the original hidden coordinates. The source images recur during ordinary MNIST training, and the diagnostic vectors never enter the optimizer or the bank's writes.
- **Online recall.** Report clean and corrupted hidden-state MSE before each write. Each epoch also records measured encoder drift, the mean $Q$ used across slot updates, the ending noise estimates, and the accepted prototype movements.

~~~sh
python "experiment-id 11/run_mnist.py" --profile legacy --epochs 20 --process-noise compare --drift-beta 0.1 --capacity 16 --output "experiment-id 11/results/mnist_20epochs_adaptive_q.json"
~~~

The single-arm settings are `--process-noise fixed`, `--process-noise global`, and `--process-noise local`. [Online memory](online_gass.py) · [Paired training and evaluation](run_mnist.py)

### Results after 20 epochs

The fixed arm reproduced every epoch of the previous fixed-$Q$ training history and all its held-out metrics. Each arm scored 1,199,999 training presentations per task, finished with 16 slots, and used the same 10,000 test images. Lower MSE is better, and higher accuracy is better. [Complete three-arm report and paired intervals](results/mnist_20epochs_adaptive_q.json)

| Held-out metric | Bypass | Fixed $Q$ | Global adaptive $Q$ | Per-prototype adaptive $Q$ |
|---|---:|---:|---:|---:|
| Autoencoder clean pixel MSE | 0.00779 | 0.05966 | 0.06036 | 0.05953 |
| Autoencoder corrupted pixel MSE | 0.08110 | 0.06786 | 0.06842 | 0.06752 |
| Autoencoder corrupted hidden MSE | 58.024 | 28.841 | 28.933 | 28.594 |
| Classifier clean accuracy | 98.82% | 98.23% | 98.21% | 98.15% |
| Classifier corrupted accuracy | 95.97% | 92.75% | 92.85% | 92.52% |
| Classifier corrupted hidden MSE | 20.225 | 10.339 | 10.202 | 10.299 |

Global adaptation raised corrupted classifier accuracy by 0.10 percentage points versus fixed $Q$ (paired 95% interval −0.06 to +0.26 points). Per-prototype adaptation reduced that accuracy by 0.23 points (−0.38 to −0.08), even though its corrupted hidden MSE improved. For the autoencoder, per-prototype adaptation improved corrupted pixel MSE by 0.00035 (adaptive minus fixed interval −0.00052 to −0.00018). Global adaptation raised that error by 0.00056 (+0.00037 to +0.00075). Every memory arm missed the prespecified clean-equivalence margins against bypass. The intervals describe test-image uncertainty for one training seed and corruption draw.

| Training metric | Fixed $Q$ | Global adaptive $Q$ | Per-prototype adaptive $Q$ |
|---|---:|---:|---:|
| Autoencoder two-view pre-write MSE | 24.992 | 25.046 | 25.044 |
| Classifier two-view pre-write MSE | 5.781 | 5.752 | 5.760 |
| Autoencoder mean squared prototype movement | 0.0812 | 0.0987 | 0.1084 |
| Classifier mean squared prototype movement | 0.0637 | 0.0711 | 0.0719 |
| Autoencoder epoch-1 corrupted-cue MSE, epoch 1 → 20 | 14.23 → 29.35 | 14.50 → 29.19 | 14.48 → 29.13 |
| Classifier epoch-1 corrupted-cue MSE, epoch 1 → 20 | 5.45 → 16.12 | 5.39 → 15.77 | 5.26 → 16.02 |

Adaptive process noise increased measured prototype movement on both tasks. Its effect on average pre-write recall depended on the task. Every bank lost recall on the fixed epoch-1 cues between epochs 1 and 20. [Epoch-by-epoch tracking and retention curves](results/mnist_20epochs_adaptive_q.png)

## 9. One-step Hopfield retrieval

The repository's one-step Hopfield read assigns a weight to every prototype using the raw dot product, then returns a weighted sum of the same stored vectors:

$$
a_j^{H}(q)=\operatorname{softmax}_j(\beta q^\top p_j),\qquad
f_H(q)=\sum_j a_j^H(q)\,p_j .
$$

The experiment calls `hopfieldpc.functional.hopfield_retrieve` with one update, raw vectors, and the default uniform slot prior. One arm uses the library default $\beta=1$. A second uses $\beta=1/R$ from its own current memory state. The latter matches the dot-product coefficient in the Gaussian rule at the same bandwidth. Expanding the squared distance gives

$$
a_j^{G}(q)=\operatorname{softmax}_j\!\left(
\frac{q^\top p_j}{R}-\frac{\lVert p_j\rVert^2}{2R}\right).
$$

The term $-\lVert q\rVert^2/(2R)$ cancels across slots. At $\beta=1/R$, adding the slot log prior $-\lVert p_j\rVert^2/(2R)$ to the Hopfield call exactly recovers Gaussian routing in real arithmetic. Equal-norm prototypes also give the same read at this scale. For a fully erased, zero-valued cue, plain Hopfield reads the arithmetic mean of the slots. Gaussian retrieval weights lower-norm slots more strongly in that case. [Library implementation](../src/hopfieldpc/functional.py) · [Mathematical equivalence](lean/Experiment11/Hopfield.lean)

Each bank uses its assigned rule throughout training and evaluation, including candidate scoring, the fractional Kalman evidence, the write guard, and the final read. All arms estimate $R$ from squared residuals and use fixed $Q=0.01$. They share one encoder per task, the same training examples and corruption draws, and the 16-slot capacity. Differences therefore include how routing changes the learned bank over time. [Experiment code](online_gass.py)

~~~sh
python "experiment-id 11/run_mnist.py" --profile legacy --epochs 20 --retrieval compare --process-noise fixed --capacity 16 --output "experiment-id 11/results/mnist_20epochs_hopfield.json"
~~~

To run one rule, pass `--retrieval gaussian`, `--retrieval hopfield`, or `--retrieval hopfield-r`.

### MNIST results with Hopfield retrieval

The fixed-noise Gaussian arm reproduced the prior 20-epoch training history and held-out metrics. Each memory scored 1,199,999 presentations before writing, and the frozen readouts were evaluated on the same 10,000 test images. Results are from one training seed and one corruption draw. [Full results, paired intervals, and slot histories](results/mnist_20epochs_hopfield.json)

| Held-out metric | Bypass | Gaussian GASS | Hopfield, β = 1 | Hopfield, β = 1/R |
|---|---:|---:|---:|---:|
| Autoencoder clean pixel MSE ↓ | 0.00779 | 0.05966 | 0.06628 | 0.06195 |
| Autoencoder corrupted pixel MSE ↓ | 0.08110 | 0.06786 | 0.07211 | 0.06912 |
| Classifier clean accuracy ↑ | 98.82% | 98.23% | 9.74% | 9.74% |
| Classifier corrupted accuracy ↑ | 95.97% | 92.75% | 9.74% | 9.74% |

**Classification.** Both Hopfield banks spawned a second slot on training step 3 and pruned back to one on step 4. Each finished 4,699 of 4,700 training steps with one slot. A one-slot softmax assigns that slot weight one for every cue, so the classifier head received the same vector for every test digit. The shared classifier reached 98.82% clean accuracy on bypass. The Gaussian bank finished with 16 slots. This experiment tests retrieval coupled to GASS's write and resize rules. A fixed-capacity Hopfield bank is a different experiment.

**Reconstruction.** Both Hopfield rules improved corrupted reconstruction over bypass. Gaussian retrieval gave the lowest error of the three memory arms. The paired corrupted pixel MSE increases over Gaussian were 0.00424 [0.00393, 0.00456] for β = 1 and 0.00126 [0.00101, 0.00151] for β = 1/R (approximate 95% intervals over test images). The two Hopfield autoencoder banks finished with 8 and 12 slots respectively.

**Average online recall.** Across all 20 epochs, the two-view pre-write hidden MSE for the autoencoder was 24.992 with Gaussian retrieval, 31.111 with β = 1, and 28.869 with β = 1/R. For classification these values were 5.781, 25.285, and 25.285. The Gaussian rule gave the lowest error on the experiment's pre-write objective for both models.

### Preventing a return to one slot

Two interventions address different parts of the observed classifier failure.

1. **Protect the second slot as the bank grows.** Set `--retain-slots 2`. For a bank with $K$ active slots, every eligible layout must have at least $\min(K,2)$ slots. Once the second slot has won a spawn decision, subsequent steps always have at least two. The first spawn still has to earn its place. Keep remains eligible on every batch. At capacity, replacement and merge-and-add may still change slot contents without reducing their count.
2. **Correct the dot-product scores.** Set `--retrieval hopfield-corrected`. Each call to the library uses $\beta=1/R$ and the log prior $-\|p_j\|^2/(2R)$ calculated from that candidate's centers. It requires no additional stored vector or temperature parameter. The correction restores the Gaussian weights in exact arithmetic. Two slots with identical vectors can still produce a constant read, even with a structural floor.

The targeted classifier check varies one setting at a time. It uses the same seed, training split, model, optimizer, corruption settings, and capacity as the plain Hopfield run above. The report includes counts of predicted digits 0–9 on clean and corrupted test cues to detect a classifier that always returns the same label.

~~~sh
python "experiment-id 11/run_mnist.py" --profile legacy --task classification --epochs 20 --retrieval hopfield --retain-slots 2 --output "experiment-id 11/results/mnist_20epochs_classifier_hopfield_retain2.json"
python "experiment-id 11/run_mnist.py" --profile legacy --task classification --epochs 20 --retrieval hopfield-corrected --output "experiment-id 11/results/mnist_20epochs_classifier_hopfield_corrected.json"
~~~

| Classifier after 20 epochs | Final slots | Distinct predictions on clean images | Clean accuracy | Corrupted accuracy | Two-view pre-write MSE |
|---|---:|---:|---:|---:|---:|
| Plain Hopfield | 1 | 1 | 9.74% | 9.74% | 25.285 |
| Plain Hopfield, retain two slots | 2 | 2 | 18.97% | 18.30% | 20.506 |
| Norm-corrected Hopfield, ordinary resizing | 16 | 10 | 98.24% | 92.73% | 5.772 |

The protected bank reached two slots on step 3 and kept exactly two for every subsequent step. On the 10,000 clean images it predicted 7 for 6,018 images and 8 for the other 3,982. The corrected bank used all ten labels on both clean and corrupted images. Its bypass reached 98.82% and 95.97% respectively, matching the original model. These runs use seed 42. The corrected formula and the squared-distance Gaussian read agree in real arithmetic; floating-point scoring and subsequent discrete decisions can yield slightly different training trajectories. [Slot-floor results](results/mnist_20epochs_classifier_hopfield_retain2.json) · [Corrected-routing results](results/mnist_20epochs_classifier_hopfield_corrected.json)

### Does protecting two slots improve norm-corrected retrieval?

The paired comparison crosses the two read rules with ordinary resizing and a two-slot minimum once the bank has grown to two. Each task trains one MNIST model for 20 epochs on 60,000 images with seed 42. All four memories receive the same hidden states, and the memory bypass uses the same trained model. Each bank has room for 16 prototypes and uses fixed Kalman process variance $Q=0.01$. At evaluation, each of the 10,000 test images supplies a clean hidden state and a corrupted copy. Corruption erases each coordinate with probability 0.35 and adds Gaussian noise to surviving coordinates with standard deviation 0.35 times the clean vector's RMS.

```sh
python "experiment-id 11/compare_slot_protection.py"
```

| Memory | Classifier final slots | Digits predicted on clean cues | Clean accuracy ↑ | Corrupted accuracy ↑ | Clean pixel MSE ↓ | Corrupted pixel MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Bypass | — | — | 98.82% | 95.97% | 0.00779 | 0.08110 |
| Plain Hopfield | 1 | 1 | 9.74% | 9.74% | 0.06628 | 0.07211 |
| Plain Hopfield, protect two slots | 2 | 2 | 18.97% | 18.30% | 0.06628 | 0.07211 |
| Norm-corrected Hopfield | 16 | 10 | 98.24% | 92.73% | 0.05966 | 0.06786 |
| Norm-corrected Hopfield, protect two slots | 16 | 10 | 98.23% | 92.75% | 0.05966 | 0.06786 |

**Classification.** With ordinary resizing, the corrected bank briefly returned to one slot on step 4, grew to two on step 5 and eventually used all 16. Protecting the second slot changed final clean accuracy by −0.01 percentage points (paired 95% interval −0.030 to +0.010) and corrupted accuracy by +0.02 points (−0.008 to +0.048). Both corrected banks predicted all ten digits on clean and corrupted cues. Both finished below bypass accuracy on both views.

**Reconstruction.** The corrected autoencoder bank reached two slots on step 3 and stayed at two or more thereafter. Both corrected banks finished with 16 slots and had identical held-out pixel MSE for every image in both views. Relative to bypass, corrected retrieval lowered corrupted pixel MSE by 0.01323 (paired 95% interval for the reduction 0.01273 to 0.01373). On clean cues, bypass gave the lowest error.

**Average associative recall during training.** Each bank scored 1,199,999 presentations before writing. The mean of clean-cue and corrupted-cue hidden MSE for corrected retrieval was 24.992 for the autoencoder with either resizing rule. For the classifier it was 5.772 with ordinary resizing and 5.779 with two-slot protection. The paired intervals above describe variation across test images for this training seed and corruption draw. [Full results and per-step slot histories](results/mnist_20epochs_slot_protection.json)

### Increasing the prototype capacity to 80

The capacity-80 run uses the same four memory configurations, seed, training order, model settings, and hidden-state corruptions as the capacity-16 comparison above. Every bank starts with one prototype and can grow to at most 80.

```sh
python "experiment-id 11/compare_slot_protection.py" --capacity 80
```

| Memory | Final classifier slots | Final autoencoder slots | Clean accuracy ↑ | Corrupted accuracy ↑ | Clean pixel MSE ↓ | Corrupted pixel MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Bypass | — | — | 98.82% | 95.97% | 0.00779 | 0.08110 |
| Plain Hopfield | 1 | 6 | 9.74% | 9.74% | 0.06910 | 0.07418 |
| Plain Hopfield, protect two slots | 2 | 8 | 18.97% | 18.30% | 0.06628 | 0.07211 |
| Norm-corrected Hopfield | 28 | 38 | 98.37% | 94.02% | 0.05183 | 0.06326 |
| Norm-corrected Hopfield, protect two slots | 25 | 38 | 98.20% | 93.73% | 0.05183 | 0.06326 |

**Effect of capacity.** With norm-corrected retrieval and ordinary resizing, increasing capacity from 16 to 80 raised corrupted classification accuracy from 92.73% to 94.02% and lowered corrupted reconstruction MSE from 0.06786 to 0.06326. Both tasks also improved on the average pre-write recall measure. Hidden-state MSE fell from 5.772 to 5.087 for classification and from 24.992 to 23.408 for reconstruction. Both models had exactly the same direct training loss in each epoch and the same bypass results as at capacity 16.

**Collapse and slot usage.** Both corrected classifier banks peaked at 54 slots and predicted all ten digits on clean and corrupted cues. Protecting two slots changed their clean accuracy by −0.17 percentage points (paired 95% interval −0.33 to −0.01) and corrupted accuracy by −0.29 points (−0.62 to +0.04). The plain classifier briefly reached two slots and spent 4,699 of 4,700 steps with one. The corrected autoencoder banks peaked at 39 slots and gave identical per-image reconstruction errors. These results use one training seed and one test corruption draw. [Full capacity-80 results, paired intervals and slot histories](results/mnist_20epochs_slot_protection_capacity80.json)

### Adaptive process noise with capacity 80

Each task uses one encoder for the three memories, norm-corrected Hopfield retrieval, and ordinary resizing up to 80 slots. All three start at $Q=0.01$. After each optimizer step, the adaptive memories measure how far the encoder moved for the same training images. The global rule averages that drift over the batch. The per-prototype rule weights each image by its responsibility for that prototype. Both use an exponential moving average with weight 0.1 for the new measurement and apply the updated variance at the next write.

```sh
python "experiment-id 11/run_mnist.py" --profile legacy --epochs 20 --capacity 80 --retrieval hopfield-corrected --process-noise compare --output "experiment-id 11/results/mnist_20epochs_adaptive_q_hopfield_corrected_capacity80.json"
```

| Metric | Bypass | Fixed $Q$ | Global adaptive $Q$ | Per-prototype adaptive $Q$ |
|---|---:|---:|---:|---:|
| Classifier clean accuracy ↑ | 98.82% | 98.37% | 98.11% | 98.43% |
| Classifier corrupted accuracy ↑ | 95.97% | 94.02% | 93.66% | 95.06% |
| Autoencoder clean pixel MSE ↓ | 0.00779 | 0.05183 | 0.05250 | 0.05228 |
| Autoencoder corrupted pixel MSE ↓ | 0.08110 | 0.06326 | 0.06368 | 0.06349 |
| Classifier average pre-write hidden MSE ↓ | — | 5.087 | 5.051 | 5.064 |
| Autoencoder average pre-write hidden MSE ↓ | — | 23.408 | 23.380 | 23.352 |
| Classifier final slots | — | 28 | 34 | 30 |
| Autoencoder final slots | — | 38 | 34 | 34 |

On corrupted hidden states, per-prototype $Q$ raised classification accuracy by 1.04 percentage points over fixed $Q$ (paired 95% interval +0.74 to +1.34). Its clean accuracy difference was +0.06 points (−0.07 to +0.19). Global $Q$ changed corrupted accuracy by −0.36 points (−0.81 to +0.09). For reconstruction, fixed $Q$ had the lowest corrupted pixel MSE among the memories. Per-prototype $Q$ increased that error by 0.000236 (+0.000012 to +0.000460), even though it had the lowest average pre-write hidden MSE for the autoencoder.

At epoch 20 the global estimates were 0.03151 for classification and 0.04676 for reconstruction. The final per-prototype estimates ranged from 0.02141 to 0.04715 for classification and from 0.03507 to 0.05156 for reconstruction. All three classifier banks predicted all ten digits on clean test cues.

The fixed arm reproduced the earlier capacity-80 corrected bank's epoch histories and held-out scores. Each arm scored 1,199,999 training presentations before writing. The paired intervals use the same 10,000 held-out images, one training seed (42), and one test corruption draw. [Full capacity-80 adaptive results, intervals and noise estimates](results/mnist_20epochs_adaptive_q_hopfield_corrected_capacity80.json)

### Does the assignment of process variance to prototypes matter?

For each of seeds 42, 43, and 44, the MNIST classifier and autoencoder each train for 20 epochs. Seven memories observe each model's identical stream of clean and corrupted hidden states before backpropagation. All use norm-corrected Hopfield retrieval, ordinary resizing, and initial process variance 0.01. At capacity 80 the five arms are fixed, global adaptive, per-prototype adaptive, mean-matched, and shuffled. Additional fixed and per-prototype banks at capacity 16 test the interaction with capacity using the same retrieval implementation and test cues.

| Control | Process variance applied to slot $j$ at write $t$ |
|---|---|
| Mean-matched | Every active slot gets the arithmetic mean of the variances actually used in the per-prototype arm on this write, after that arm selects a layout. This matches the variance even if the two banks have different slot counts. |
| Shuffled | The bank computes and retains its estimates under their own prototype identities. At each write it draws a fresh uniform permutation over its selected slots and uses $Q_{\pi_t(j),t}$. An independent generator seeded with the training seed plus five supplies the permutations. Each permutation preserves this bank's current distribution of variances. |

Kalman gain also depends on evidence mass, prior uncertainty, and observation variance. The reports record the mean proposed gain across active slots as well as the assigned process variance. Each memory can resize independently. The shuffled and local arms can therefore develop different prototypes and different distributions of variance over time.

The capacity interaction is the local-minus-fixed difference at 80 minus the same difference at 16. Held-out contrasts and their approximate 95% intervals use within-image differences for each seed. For the interaction, all four scores come from the same image and corrupted cue. The three seeds also vary model initialization, training order, and the corruption draw.

```sh
python "experiment-id 11/compare_noise_assignment.py" --seed 42
python "experiment-id 11/compare_noise_assignment.py" --seed 43
python "experiment-id 11/compare_noise_assignment.py" --seed 44
```

The table gives paired changes in corrupted classification accuracy in percentage points. Positive values favor the per-prototype rule. The final row gives the change in its advantage over fixed $Q$ when capacity increases from 16 to 80.

| Corrupted accuracy comparison | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|
| Local minus fixed, capacity 80 | +1.04 | +0.02 | +0.49 | +0.52 |
| Local minus global, capacity 80 | +1.40 | +0.27 | −0.67 | +0.33 |
| Local minus mean-matched, capacity 80 | +0.49 | +1.48 | −0.19 | +0.59 |
| Local minus shuffled, capacity 80 | +0.71 | +2.44 | −0.23 | +0.97 |
| Local minus fixed, capacity 16 | −0.21 | +0.19 | −0.39 | −0.14 |
| Capacity interaction | +1.25 | −0.17 | +0.88 | +0.65 |

On seed 44, the paired image-level 95% intervals for local minus mean-matched and local minus shuffled were −0.373 to −0.007 and −0.423 to −0.037 percentage points, respectively. For the classifier, averaging the active slots across writes and seeds gave 33.64 slots for local, 33.66 for mean-matched, and 33.73 for shuffled. Their mean proposed gains across slot updates, averaged over seeds, were 0.174, 0.177, and 0.177. All three arms predicted all ten digits on corrupted cues in every seed.

Treating each seed as one replicate, approximate 95% Student's $t$ intervals for the mean corrupted-accuracy effects were −1.49 to +2.68 points against mean-matched, −2.39 to +4.34 against shuffled, and −1.18 to +2.48 for the capacity interaction. Each interval uses only three seed differences and two degrees of freedom. The same test images recur across seeds.

The following results average the three seed scores with equal weight. The two pre-write columns measure hidden-state MSE averaged over clean and corrupted cues during training. Pixel MSE measures reconstruction of the image after decoding. The slot columns average the number of active prototypes across training steps and seeds.

| Capacity-80 memory | Clean accuracy ↑ | Corrupted accuracy ↑ | Clean pixel MSE ↓ | Corrupted pixel MSE ↓ | Classifier pre-write MSE ↓ | Autoencoder pre-write MSE ↓ | Classifier mean slots | Autoencoder mean slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bypass | 98.83% | 96.19% | 0.00778 | 0.07646 | — | — | — | — |
| Fixed | 98.32% | 93.83% | 0.05112 | 0.06190 | 4.479 | 19.639 | 34.16 | 27.12 |
| Global | 98.28% | 94.02% | 0.05084 | 0.06170 | 4.462 | 19.607 | 34.20 | 27.16 |
| Per-prototype | 98.33% | 94.35% | 0.05149 | 0.06228 | 4.474 | 19.596 | 33.64 | 27.31 |
| Mean-matched | 98.17% | 93.76% | 0.05154 | 0.06224 | 4.464 | 19.612 | 33.66 | 27.19 |
| Shuffled | 98.25% | 93.38% | 0.05104 | 0.06211 | 4.474 | 19.603 | 33.73 | 27.36 |

**Reconstruction.** Local assignment gave the lowest average autoencoder pre-write error. Global adaptation gave the lowest mean held-out corrupted pixel MSE. Relative to fixed process noise, local adaptation lowered corrupted pixel MSE at capacity 16 on all three seeds (mean change −0.000269) and raised it at capacity 80 on all three (mean change +0.000380). The larger capacity still improved absolute corrupted reconstruction under both rules.

**Reproducibility.** Each bank scored 1,199,999 incoming training presentations per task and seed. The matched and local arms recorded the same per-write mean variance averaged over each epoch. For seed 42, the original capacity-80 fixed, global, and local results and the capacity-16 norm-corrected fixed results reproduced exactly for both tasks, including the slot trajectories, stream recall, and held-out scores. Per-seed reports contain paired intervals, clean and corrupted scores, and all slot histories. [Seed 42](results/mnist_20epochs_noise_assignment_seed42.json) · [Seed 43](results/mnist_20epochs_noise_assignment_seed43.json) · [Seed 44](results/mnist_20epochs_noise_assignment_seed44.json)

## 10. Residual retrieval from frozen memories

Can a memory correct a damaged hidden state while preserving a useful cue? Five capacity-80 write configurations from the preceding experiment each supply a frozen memory and neural head for seeds 42, 43, and 44. The primary comparison uses fixed $Q$ and the original corruption setting. Both the classifier and the autoencoder run six read rules on the same cues from all 10,000 test images. No read changes a prototype or a network weight.

Let $r(q)$ be the full norm-corrected Hopfield read and $a_j(q)$ its attention weight for slot $j$. The output is $q+g(r(q)-q)$. The first two readers bypass memory ($g=0$) and use full retrieval ($g=1$). The fixed residual reader fits **one constant gain per frozen bank** by minimizing hidden MSE on calibration pairs: $g=\mathrm{clip}_{[0,1]}\big(\sum_i (h_i-q_i)^\top(r(q_i)-q_i)/\sum_i\|r(q_i)-q_i\|^2\big)$.

The remaining readers use $g=\sigma^2/(S+\sigma^2)$, taking $g=0$ when both terms vanish. On 12,000 randomly selected training representations, let $n_j=\sum_i a_j(h_i)$ and $S_j=\sum_i a_j(h_i)\|h_i-p_j\|^2/(d\,n_j)$. The **known-global** reader uses the pooled variance $S=\sum_j n_j S_j/\sum_j n_j$. The **known-local** reader uses $S(q)=\sum_j a_j(q)S_j$. Both use $\sigma^2=[p+(1-p)s^2]m_2$, where $p$ is the known erasure probability, $s$ is the Gaussian noise scale, and $m_2$ is the mean squared coordinate on those training representations. This is expected squared damage for the simulator, including erased signal. The gain is a shrinkage approximation because erasure is signal-dependent and $r(q)$ also depends on the cue.

The **unknown-noise** reader uses the same $S(q)$. It estimates $\sigma^2$ from the fraction of exact zeros, normalized cue energy, and normalized squared distance between cue and read. A least-squares quadratic in these three features predicts realized corruption MSE, clipped at zero. It receives neither severity nor an erasure mask. Both fitted readers use a second, disjoint set of 12,000 training representations with equal proportions of clean, mixed, noise-only and erasure-only conditions. Nonzero calibration strengths are 0.10, 0.25, 0.45 and 0.65. No fitting uses test representations, clean test targets or task labels. In this simulator erasure produces exact zeros and clean embeddings are signed; an unknown-noise result here is specific to those cue statistics.

Test conditions are clean, mixed mild $(p,s)=(0.15,0.15)$, standard $(0.35,0.35)$, severe $(0.55,0.55)$, noise only $(0,0.35)$ and erasure only $(0.35,0)$. Each seed uses the same random draws across readers and strengths. The earlier JSON reports did not contain network weights or prototype vectors. The preparation command replays each missing checkpoint, checks its complete epoch histories against the earlier report, and saves inference weights under `results/frozen_reads/`. Evaluation checks the original clean and standard bypass and full-read metrics and checks exact clean identity for both known-noise rules.

```powershell
foreach ($seed in 42, 43, 44) {
    python "experiment-id 11/compare_noise_assignment.py" --freeze-reads --seed $seed
    python "experiment-id 11/compare_residual_reads.py" --seed $seed
}
python "experiment-id 11/compare_residual_reads.py" --summarize
```

### Residual read results

Each entry below is the arithmetic mean of seeds 42, 43 and 44 for the fixed-$Q$ bank. Standard corruption erases 35% of hidden coordinates in expectation and adds Gaussian noise with scale 0.35 times each clean vector's RMS to the surviving coordinates.

| Read rule | Clean accuracy ↑ | Standard accuracy ↑ | Clean pixel MSE ↓ | Standard pixel MSE ↓ | Standard classifier hidden MSE ↓ | Standard autoencoder hidden MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Bypass | 98.83% | 96.19% | 0.00778 | 0.07646 | 16.654 | 47.081 |
| Full Hopfield | 98.32% | 93.83% | 0.05112 | 0.06190 | 8.104 | 23.711 |
| Fitted constant gain | 98.35% | 93.96% | 0.02372 | 0.05509 | 7.815 | 22.349 |
| Known noise, global variance | 98.83% | 93.88% | 0.00778 | 0.05414 | 7.044 | 21.022 |
| Known noise, per-prototype variance | 98.83% | 93.88% | 0.00778 | 0.05405 | 7.125 | 20.993 |
| Estimated noise, per-prototype variance | 98.51% | 93.90% | 0.00951 | 0.05418 | 7.049 | 20.937 |

Both known-noise rules returned every clean test vector exactly across both tasks and all 30 frozen banks (five write rules, three seeds and two tasks). On clean inputs the estimated-noise reader averaged a gain of 0.143 for classification and 0.105 for reconstruction in the fixed-$Q$ banks. On standard corruption that reader beat bypass on pixel MSE in all 15 autoencoder seed/bank combinations. Bypass had higher accuracy in all 15 classifier seed/bank combinations. The five banks in each seed share a model and test cues.

For standard corruption, estimated noise reduced reconstruction MSE relative to full retrieval by 0.00664, 0.00752 and 0.00899 in seed order. Each paired 95% test-image interval excluded zero. Relative to bypass, its classification accuracy differences were −1.89, −1.75 and −3.23 percentage points. The per-prototype known-noise rule improved slightly on the global known-noise rule for standard pixel MSE (0.05405 versus 0.05414).

| Test cue | Bypass accuracy ↑ | Estimated-noise accuracy ↑ | Bypass pixel MSE ↓ | Estimated-noise pixel MSE ↓ | Autoencoder estimated-noise mean gain |
|---|---:|---:|---:|---:|---:|
| Clean | 98.83% | 98.51% | 0.00778 | 0.00951 | 0.105 |
| Mild mixed | 98.46% | 97.71% | 0.04306 | 0.03567 | 0.479 |
| Standard mixed | 96.19% | 93.90% | 0.07646 | 0.05418 | 0.694 |
| Severe mixed | 86.76% | 79.11% | 0.09953 | 0.06840 | 0.781 |
| Noise only | 98.61% | 98.26% | 0.03614 | 0.03192 | 0.348 |
| Erasure only | 97.29% | 94.88% | 0.06649 | 0.04950 | 0.661 |

**Head geometry.** For full retrieval on standard corruption, we evaluated the directional derivative $J_F(h)e$ at the clean representation and measured $F(h+e)-F(h)$ directly. The affine classifier head agreed to a relative RMS error of about $1.7\times 10^{-7}$ for logits. For the nonlinear decoder the relative RMS error averaged 0.90. The per-image correlation of predicted and actual squared output displacement averaged 0.728 there, versus 0.760 using hidden MSE alone. The first-order approximation was inaccurate for these decoder displacements. Output displacement and classification accuracy also quantify different outcomes.

The original clean and standard bypass and full-retrieval metrics reproduced exactly. The downloadable table contains all write rules, read rules and corruption strengths. Each individual report also records paired test-image intervals, fitted parameters, noise-estimation errors and Jacobian diagnostics. [Three-seed results table](results/mnist_residual_reads_three_seeds.csv) · [Read comparison code](compare_residual_reads.py)

| Seed | Classifier | Autoencoder |
|---|---|---|
| 42 | [Classifier results](results/mnist_residual_reads_classification_seed42.json) | [Reconstruction results](results/mnist_residual_reads_autoencoder_seed42.json) |
| 43 | [Classifier results](results/mnist_residual_reads_classification_seed43.json) | [Reconstruction results](results/mnist_residual_reads_autoencoder_seed43.json) |
| 44 | [Classifier results](results/mnist_residual_reads_classification_seed44.json) | [Reconstruction results](results/mnist_residual_reads_autoencoder_seed44.json) |

## 11. Coordinate-wise and mask-aware residual reads

This evaluation uses the six frozen MNIST checkpoints from §10, all five capacity-80 write rules per checkpoint, and the same 10,000 test images. Fixed $Q$ is the primary comparison. The network and stored prototype positions remain frozen. The diagonal reader fits one auxiliary variance per coordinate of each prototype using the same 12,000 clean **training** representations and clean Hopfield responsibilities as §10. With $d$ hidden coordinates, this adds $d$ scalar variance estimates per slot. The old scalar reader and its noise estimator are taken from the saved §10 calibration.

For center $p_j$, $S_{jk}=\sum_i a_j(h_i)(h_{ik}-p_{jk})^2/\sum_i a_j(h_i)$. Empty components fall back to the pooled coordinate variance. A numerical floor of $10^{-6}$ times mean squared training activation keeps Gaussian scores finite. Let $O$ be the observed coordinates and $v_k$ the estimated additive noise power on a surviving coordinate. Equal component priors give

$$
z_j=-\tfrac12\sum_{k\in O}\left[\frac{(q_k-p_{jk})^2}{S_{jk}+v_k}+\log(S_{jk}+v_k)\right],\quad
a_j=\operatorname{softmax}_j(z),\quad g_{jk}=\frac{v_k}{S_{jk}+v_k}.
$$

For $k\in O$ the read is $q_k+\sum_j a_j g_{jk}(p_{jk}-q_k)$. For missing coordinates it is $\sum_j a_jp_{jk}$. A noiseless observed coordinate passes through exactly. When all coordinates are missing the read is the mean of the centers. This is the posterior mean under an equal-prior diagonal Gaussian mixture with independent additive Gaussian observation errors and ignorable missingness. The MNIST models, RMS-scaled corruption and held-out disturbances only approximate these assumptions.

**Controls.** Per-component scalar gain and diagonal signal-only gain use the same scalar corruption power and the original Hopfield weights. Their difference isolates within-slot coordinate diversity. The next control uses the expected corruption power for each coordinate, incorporating its training second moment and erasure probability. Mask-output uses selective imputation and the original Hopfield weights. All-address and true-mask use identical conditional updates and Gaussian scores; only the coordinates included in the address differ.

**Known and estimated inputs.** The known reader receives the simulator's actual observation mask, including observed values that happen to equal zero, and the expected observed noise power from training statistics. For the original simulator, the latter is the noise scale squared times mean squared training activation. The cue-only reader estimates the mask using exact zeros and fits observed noise power on the other 12,000 training examples by least squares using the original three cue features and their quadratic terms. The calibration target is squared damage averaged over the truly observed coordinates of each training example. A detected-mask/known-noise control isolates the cost of mask detection. No test target or task label enters any read.

**Unseen disturbances.** Nonzero-filled gaps use exactly the standard masks and Gaussian draws, replacing each erased coordinate with its frozen training mean. Common noise adds a single Gaussian offset, scaled by 0.35 times the clean vector's RMS, to all coordinates of an image. Quantization rounds each coordinate to a grid with spacing equal to training RMS and erases nothing. For this condition, the known reader uses the per-coordinate quantization error power measured on clean training representations. All blind estimators retain their original zero-erasure/independent-Gaussian calibration for all nine cases.

### Three-seed results

Standard corruption erases 35% of coordinates in expectation and adds Gaussian noise at 0.35 times each vector's RMS to surviving coordinates. Numbers below are equal-weight means over seeds 42–44 for the fixed-$Q$ write rule.

| Reader | Classifier accuracy ↑ | Reconstruction pixel MSE ↓ | Classifier hidden MSE ↓ | Classifier logit MSE ↓ |
|---|---:|---:|---:|---:|
| Bypass | 96.19% | 0.07646 | 16.654 | 30.462 |
| Full Hopfield | 93.83% | 0.06190 | 8.104 | 27.939 |
| Previous scalar, known noise | 93.88% | 0.05405 | 7.125 | 22.434 |
| Previous scalar, estimated noise | 93.90% | 0.05418 | 7.049 | 22.170 |
| Per-component scalar gain | 93.87% | 0.05406 | 7.126 | 22.437 |
| Diagonal signal variance only | 93.88% | 0.05445 | 7.252 | 22.577 |
| Diagonal signal and coordinate damage variance | 93.89% | 0.05316 | 7.129 | 22.347 |
| Selective correction, Hopfield addressing | 94.04% | 0.04704 | 5.158 | 13.821 |
| Selective correction, Gaussian scores on all coordinates | 95.44% | 0.04671 | 4.905 | 12.826 |
| True mask, known observed noise | 97.72% | 0.04178 | 3.979 | 9.932 |
| Detected mask, known observed noise | 97.72% | 0.04178 | 3.979 | 9.932 |
| Detected mask and estimated observed noise | 97.62% | 0.04276 | 4.229 | 9.480 |

Ignoring erased coordinates in Gaussian addressing raised accuracy from 95.44% to 97.72% and lowered pixel MSE from 0.04671 to 0.04178 with the same reconstruction formula and known noise. The estimated-mask/noise reader beat both bypass and the scalar estimated-noise reader on both tasks for all 15 seed/write configurations at standard corruption. Relative to bypass, its accuracy gains for the fixed bank were +1.73, +1.72 and +0.85 percentage points, with paired 95% intervals over images of [+1.36, +2.10], [+1.37, +2.07] and [+0.51, +1.19] respectively. Each seed's five write banks share one encoder and test cues.

| Test cue | Bypass accuracy | True-mask accuracy | Estimated-mask accuracy | Bypass pixel MSE | True-mask pixel MSE | Estimated-mask pixel MSE |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 98.83% | 98.83% | 98.63% | 0.00778 | 0.00778 | 0.00932 |
| Mild mixed | 98.46% | 98.52% | 98.46% | 0.04306 | 0.02197 | 0.02281 |
| Standard mixed | 96.19% | 97.72% | 97.62% | 0.07646 | 0.04178 | 0.04276 |
| Severe mixed | 86.76% | 94.30% | 94.08% | 0.09953 | 0.05940 | 0.05991 |
| Noise only | 98.61% | 98.44% | 98.40% | 0.03614 | 0.03007 | 0.03105 |
| Erasure only | 97.29% | 98.19% | 98.16% | 0.06649 | 0.02775 | 0.02908 |
| Nonzero-filled gaps | 93.89% | 97.72% | 94.70% | 0.05662 | 0.04178 | 0.05193 |
| Common Gaussian offset | 98.19% | 97.88% | 97.97% | 0.03178 | 0.02879 | 0.02588 |
| Quantization | 98.46% | 98.35% | 97.72% | 0.02918 | 0.02553 | 0.03544 |

**Mask and noise estimation.** On standard cues the zero detector recovered every erased coordinate and marked no observed coordinate as erased on these checkpoints. In the nonzero-fill test it missed all 335,188 gaps across the three draws per task. True-mask output was invariant to the fill value. Under quantization the zero detector marked 36.90% of observed classifier coordinates and 38.62% of observed autoencoder coordinates as missing. On the autoencoder its scalar total-damage estimator averaged 45.28 against a realized 47.08 on standard cues, 5.74 against 22.00 on mean-filled cues, and 27.61 against 9.12 on quantized cues. The new surviving-coordinate estimator averaged 11.25, 5.20 and 7.91 against 13.39, 13.39 and 9.12 respectively. The seed reports include both estimation errors and false-mask counts.

**Which errors changed decisions?** Logit MSE is the mean squared per-logit displacement from the clean head output. Each batch checks the identity $F(h_{out})-F(h)=W(h_{out}-h)$. On standard cues, scalar estimated-noise retrieval reduced classifier logit MSE from 30.46 to 22.17, yet changed 3.92% of all images from correct to wrong and recovered only 1.63%. Estimated-mask retrieval reduced logit MSE to 9.48. It lost 0.93% and recovered 2.37%. For the examples each reader lost, we compared the true logit to the highest competing output logit for the same image. On average the scalar correction moved this pair's margin by −16.07 from a positive bypass margin of 4.71. The mask correction moved it by −11.15 from 3.17 on its own lost subset. Aggregate logit MSE alone does not determine accuracy.

**Preferred reconstruction read.** The inference entry point `reconstruction_read(bank, cue, fit)` uses the estimated scalar residual when the erasure convention is unspecified. Supply `observed=mask` for reliable masks, or `zero_fill=True` for signed embeddings where exact zeros denote erasures. Supply `observed_variance` when known. Otherwise the masked read estimates it. Each seed/task report includes the five fit tensors for each bank under `calibration`. Load them as float64 on the same device as the bank. Clean cues known to be noiseless can bypass the memory. For quantized cues, treating valid zeros as missing degraded both tasks. [Inference and experiment code](compare_masked_reads.py) · [All 1,080 three-seed comparisons](results/mnist_mask_reads_three_seeds.csv)

```powershell
foreach ($seed in 42, 43, 44) {
    python "experiment-id 11/compare_masked_reads.py" --seed $seed
}
python "experiment-id 11/compare_masked_reads.py" --summarize
```

| Seed | Classifier report and fitted variances | Autoencoder report and fitted variances |
|---|---|---|
| 42 | [Classification](results/mnist_mask_reads_classification_seed42.json) | [Reconstruction](results/mnist_mask_reads_autoencoder_seed42.json) |
| 43 | [Classification](results/mnist_mask_reads_classification_seed43.json) | [Reconstruction](results/mnist_mask_reads_autoencoder_seed43.json) |
| 44 | [Classification](results/mnist_mask_reads_classification_seed44.json) | [Reconstruction](results/mnist_mask_reads_autoencoder_seed44.json) |
