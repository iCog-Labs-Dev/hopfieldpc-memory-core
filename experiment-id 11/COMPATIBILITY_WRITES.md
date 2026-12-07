# Compatibility-gated writes in Hopfield GASS

Experiment 11 compares what happens when a write can share evidence among prototypes and leave some of that evidence unassigned. An enrolled prototype still carries one pattern vector. Only writes use the new compatibility statistic. Reads continue to reconstruct entirely from the occupied slots. [Implementation](../src/hopfieldpc/gass/compatibility.py) · [Paired results and figures](results/compatibility/REPORT.md)

## What the experiments found

**The gate protected established patterns when their slots survived. Hard assignment had lower reconstruction error on unseen occluded images at capacity 80 on both datasets.** The table gives means across seeds 42, 43 and 44. Identity measures the fraction of occluded cues retrieved as the correct original enrolled pattern. Image MSE here counts only coordinates inside the occlusion. [Per-seed measurements](results/compatibility/per_seed.csv)

| Experiment at capacity 80 | Hard | Augmented soft | Compatibility-gated |
|---|---:|---:|---:|
| Enrolled MNIST identity after 4,096 distractors, frozen slots ↑ | 53.3% | 95.8% | 98.3% |
| Same enrolled images and distractors, live replacement ↑ | 22.9% | 47.1% | 30.8% |
| Unseen MNIST, damaged-region MSE after 60,000 images, live ↓ | 0.09564 | 0.1024 | 0.1087 |
| Unseen Fashion-MNIST, same protocol ↓ | 0.08285 | 0.08503 | 0.09076 |

In the frozen synthetic bank, unrestricted augmented soft writes pulled at least one pair of prototypes very close together. The final minimum spacing averaged 0.0023 times the initial minimum even though the mean spacing ratio was 0.996. Gating kept the minimum spacing ratio at 1.60 and reduced final rare-pattern MSE from 4.53 to 0.00077. It also reduced the average improvement on incoming batches. With live replacement, noisy historical identification was 83.3% for gated writes and 91.7% for augmented soft writes. Preserving separation alone does not establish better recall. [Synthetic results and prototype trajectories](results/compatibility/REPORT.md#synthetic-stability)

Across the 4,096 MNIST distractors, each live arm accepted 64 replacements. Gating a Kalman update therefore offered limited protection for the original enrolled set. Over the full MNIST stream, the frozen gated bank still recognized 73.8% of its occluded enrolled patterns, versus 34.2% for hard assignment. In live Fashion-MNIST compression, gating recovered more missing foreground than hard assignment (51.6% versus 40.3%) and added more false foreground (4.52% versus 3.28%). At capacity 32, gated writes had lower damaged-region MSE than hard assignment on Fashion-MNIST (0.08191 versus 0.08318) and higher error on MNIST (0.1094 versus 0.09994). [Image benchmarks](results/compatibility/REPORT.md#compressed-image-memory)

The distant-cue probe isolates a limit of the gate. One observation with compatibility 0.001 caused zero movement. Presenting 128 copies in one batch delivered mass 0.128 to the strongest slot and moved it by 0.196 per-coordinate RMS on average. The 0.1 pairwise cutoff stopped this movement. The tested retention tolerances accepted it. Conversely, the retention guard on unrestricted soft writes rejected all 235 Kalman proposals in the full live MNIST run for each seed. Its slots could still change through replacements. [Probe and runtime results](results/compatibility/REPORT.md#isolated-weak-evidence-probe)

The moving encoder exposed the cost of protecting obsolete coordinates. With frozen slots, gated writes retained 100% identity on the original perturbed anchors yet achieved 13.9% classifier accuracy after hidden-coordinate erasure, versus 51.3% with hard writes and 78.0% when passing the damaged representation directly to the classifier. With live replacement those memory accuracies were 64.1% and 66.8%. All arms used adaptive per-slot $Q_j$, so this comparison measures how the write rule behaves **with** adaptive process noise. It does not estimate the effect of changing $Q_j$ independently. These are three-seed comparisons with one compressed-image training pass and a three-epoch encoder. The gate is available for experiments where retention is the priority. [Learning-encoder results](results/compatibility/REPORT.md#learning-encoder)

## Running a bank

```python
from hopfieldpc.gass import CompatibilityGatedHopfieldGASS, HopfieldGASS

bank = CompatibilityGatedHopfieldGASS(80, write_beta=32, initial_scale=0.25)
bank.write(patterns)
audit = bank.write(next_batch, diagnostics=True)
prediction = bank.read(cues)
restored = HopfieldGASS.from_state_dict(bank.state_dict())
```

The numerical API accepts a vector or a matrix of finite real vectors. The first distinct observation enrolls immediately. A batch that exhausts the available slots sends its remaining observations through the current replacement policy and then the Kalman update. A batch entirely consumed by enrollment reports the number of new slots and has no responsibility matrix. A full bank also accepts `freeze_layout=True` for a controlled movement-only experiment. [Baseline and shared structure](../src/hopfieldpc/gass/associative.py)

Both autoencoder UIs expose **Hopfield GASS write arm** before Start Training. The standalone and learning-model commands accept `--hopfield-write`. The default, `baseline`, honors the earlier `--global-soft-write` switch. An explicit arm sets the Hopfield GASS row independently of the historical and Adaptive Recall GASS rows. The study and the launchers use the training-selected settings. The generic Python class also allows explicit settings for numeric streams with different scales.

```powershell
python "experiment-id 11/standalone_pixel_recall.py" --hopfield-write gated --capacity 80 --train-limit 320 --epochs 1
python "experiment-id 11/run_mnist.py" --task classification --hopfield-write cutoff --epochs 2
python "experiment-id 11/mnist_autoencoder_ui_gass_proof.py" --hopfield-write retained
python "experiment-id 11/fashion_autoencoder_ui_gass_proof.py" --hopfield-write gated
```

## Reader and write competition

For occupied rows $p_j\in\mathbb R^d$, let $c=K^{-1}\sum_j p_j$, $s=\sqrt{\sum_j\|p_j-c\|^2/K}$, replacing zero $s$ by one. The shared address is $a(x)=[x-c,s]/\|[x-c,s]\|$. The read on cue $q$ is

$$
\hat x_M(q)=\sum_j p_j\,\mathrm{softmax}_j\!\big(\beta_r\,a(q)^\top a(p_j)\big).
$$

The original read code chooses $\beta_r=\log((K-1)/10^{-4})/\max(g,\epsilon_{\rm machine})$, where $g=\min_{j\ne k}(1-a(p_j)^\top a(p_k))$. A singleton uses one. The paired runner passes only the cue to this function. Distances, masks and known targets enter the evaluator. The official JKU equivalence test uses the same addresses, values and scaling after a gated write. [Reader](../src/hopfieldpc/gass/associative.py) · [Equivalence test](../tests/test_hopfield_gass.py)

The experimental soft competition uses its own $\beta_w>0$. It uses the same **addresses** as retrieval, including the extra coordinate. Scores and distances are computed on the layout after enrollment and any accepted replacement, before moving its prototypes.

$$
r_{ij}=\mathrm{softmax}_j(\beta_w\,a(x_i)^\top a(p_j)),\qquad
D_{ij}=\|x_i-p_j\|^2/d,\qquad c_{ij}=\exp\!\left(-D_{ij}/(2\max(S_j,\epsilon))\right).
$$

Ungated augmented soft uses $e_{ij}=r_{ij}$. Gated writes use $e_{ij}=r_{ij}c_{ij}$. The cutoff arm additionally multiplies by $\mathbf1[c_{ij}\ge0.1]$. Each $r_i$ sums to one. Since $0\le c_{ij}\le1$, $0\le\sum_j e_{ij}\le1$. The update consumes $e$ directly. The unassigned mass $\nu_i=1-\sum_j e_{ij}$ is a diagnostic novelty heuristic, clipped to the unit interval for roundoff. A slot-level minimum-mass check occurs later. Novelty includes the compatibility cutoff and precedes that check. It has no role in choosing a swap.

## One local update

The persistent scalars are posterior estimation variance $P_j$, process variance $Q_j$ and historical per-coordinate dispersion $S_j$. The measurement variance $R_j$ belongs to the current batch. For positive effective mass,

$$
n_j=\sum_i e_{ij},\quad \bar x_j=\sum_i e_{ij}x_i/n_j,\quad
R_j=\hat S_j=\sum_i e_{ij}D_{ij}/n_j.
$$

The normalization here computes conditional moments **within a slot**. A row of $e$ can still sum to much less than one. The gated arms accept write evidence for a slot only when $n_j\ge0.05$ effective observations. Ungated soft uses every positive mass for movement. Dispersion updates require at least 0.05 in both cases.

$$
P^-_j=P_j+Q_j,\quad
G_j=\frac{n_jP^-_j}{R_j+n_jP^-_j},\quad
m_j=G_j(\bar x_j-p_j),\quad
p'_j=p_j+m_j,\quad P'_j=(1-G_j)P^-_j.
$$

As in the original bank, a zero prior with a positive residual bootstraps $P^-_j=R_j$. A zero residual and positive prior give unit gain and zero posterior, with zero displacement. If both variances are zero the code uses zero gain. Missing or insufficient evidence leaves every scalar and the center untouched in the gated arm. The implementation scales the two gain terms by their maximum variance, handles zero denominators explicitly, computes in float64 and allows the exponential to underflow to zero. Range checks reject inputs outside a conservative representable squared-distance range. Numerical failures discard the staged write.

After an accepted movement proposal, eligible slots apply

$$
Q_j^+=0.9Q_j+0.1\|p'_j-p_j\|^2/d,\qquad
S_j^+=\max(\epsilon,0.9S_j+0.1\hat S_j).
$$

Compatibility for the whole batch used the previous $S_j$. A zero-mass slot cannot widen its acceptance region via a quotient of tiny numbers. Many individually small weights **can** cross a batch mass threshold. The probe below measures this failure mode and the separate effect of a pairwise cutoff.

### Dispersion initialization

For a newly enrolled or replaced slot with at least one neighbor, set $S_j=\max(\epsilon,\lambda\min_{\ell\ne j}D(p_j,p_\ell)/4)$, with $\epsilon=10^{-12}$. The factor $1/4$ squares the half-neighbor distance. Existing slots keep their estimate across further enrollment. The first solitary slot has no neighbor and stores zero as a pending estimate. When a second slot enrolls its spacing becomes available. At capacity one, the first positive batch residual instead supplies $\lambda$ times its median positive squared distance per coordinate. Exact duplicates alone leave this initialization pending. A singleton with no observed spread cannot identify an outlier from distance history. Tiny input scales also make the absolute numerical floor material.

### Optional retention check

Take $A$ to be a snapshot of the occupied prototypes immediately **before the proposed Kalman movement**, after any structural action in the shared baseline. On a candidate $M'$, measure

$$
L_r(M,A)=\frac{1}{|A|d}\sum_{x\in A}\|x-\hat x_M(x)\|^2,\qquad
L_c(M',A)=\max_{x\in A}\min_j\|x-p'_j\|^2/d.
$$

Let $h$ be the median nearest-neighbor squared spacing per coordinate in $A$, floored at $\epsilon$. A singleton uses its dispersion on the same scale. Accept the whole local update only when $L_r(M',A)\le L_r(M,A)+0.01h$ and $L_c(M',A)\le0.04h$. Initial coverage is exactly zero on $A$. Rejection discards the proposed centers and updates to $P,Q,S$. An earlier coverage-improving replacement remains a separate decision. The diagnostic gain describes the proposal, and the movement vector records the accepted displacement. Sampled incoming error before and after the complete write measures plasticity separately. The runner also records the guard's pre-write and proposed old-anchor losses on sampled guarded steps. The bank discards $A$ at the end of the write.

These bounds apply for one step and its current reference set. Consecutive small accepted movements can accumulate, and a future replacement can evict a historical pattern. There is no indefinite-retention guarantee.

## Comparisons and hyperparameters

| Arm | Relative write allocation | Absolute gate | Local retention check |
|---|---|---|---|
| hard | Existing Euclidean winner | — | — |
| legacy_soft | Existing centered cosine and automatic beta | — | — |
| soft | Augmented-address softmax | — | — |
| gated | Augmented-address softmax | Exponential and minimum mass | — |
| cutoff | Augmented-address softmax | Exponential, minimum mass and pairwise cutoff | — |
| retained | Augmented-address softmax | Exponential and minimum mass | Recall and coverage |
| soft_retained | Augmented-address softmax | — | Recall and coverage |

The soft, gated, retained and soft_retained arms make a two-by-two comparison of gating and retention. Cutoff adds only the compatibility threshold to gated. All arms use the same reader, initial vectors, capacity, input order and deterministic corruption draws. In a live bank the same replacement policy can make different choices as centers diverge. In a frozen bank every arm keeps the original occupied slot identities. [Arm definitions](hopfield_writes.py)

The validation sweep uses only the official MNIST training split. For each seed 101, 102 and 103 it enrolls 80 digits, updates on another 512, and evaluates 128 separate validation digits. The score sums occluded enrolled MSE divided by enrolled pixel variance, occluded validation MSE divided by validation pixel variance and enrolled identification error. Lower is better. First choose $\beta_w\in\{2,8,32\}$ on unrestricted soft and then choose $\lambda\in\{0.25,1,4\}$ on gated writes at that beta. All nine gated combinations are reported for sensitivity. These selections give $\beta_w=32,\lambda=0.25$ for every benchmark, including Fashion-MNIST, synthetic vectors and hidden states. The cutoff, minimum mass, EMA coefficients and retention tolerances were specified before measuring test performance. [Validation scores and components](results/compatibility/validation.json)

## Protocol and metric definitions

- **Synthetic stability.** Eight distinct 2-D anchors. Each of seven phases presents sixteen 32-vector batches: separated clusters, overlapping clusters, exact repeats, gradual drift, an abrupt shift, one rare-anchor batch followed by frequent unrelated batches, and distant novel patterns. The same historical anchors and fixed perturbed probes measure retention throughout. Trajectories retain slot identity in the frozen control.
- **Weak-evidence accumulation.** Two opposite 8-D anchors with spacing-based initialization. Choose an offset making the nearest prototype's compatibility 0.001. Independently present one nearby cue, one distant cue or 128 copies of the distant cue to identically initialized frozen banks. This isolates movement caused by distant evidence from eviction.
- **Enrolled MNIST and long-term retention.** Enroll 80 different training images, rehearse them over five shuffled batches, then present 4,096 different training images in 64 batches. Score the original 80 after interference. Fixed occluded historical probes provide checkpoints before, during and after the new stream. Historical probes are evaluation-only.
- **Compression.** For both MNIST and Fashion-MNIST, shuffle all 60,000 training images, enroll the first $K$, then write the remainder once in batches of 256. Score all 10,000 official test images and the original enrolled identities. Capacity 80 uses both live and frozen layouts. Capacity 32 uses live layouts. The original-pattern trajectory spans the full training stream.
- **Learning encoder.** One MNIST classifier per seed, 32-D bottleneck, Adam at 0.001, 2,048 training digits, three epochs and batches of 64. Enroll the initial embeddings of 80 training images. All arms observe the same detached pre-optimizer batch before backpropagation. An external evaluator measures same-image, before/after optimizer drift, original-anchor recall, recall of the same anchors under the final encoder, and 35% hidden-coordinate erasure on the first 1,024 test examples. The scalar $Q_j$ estimates squared accepted prototype motion. Encoder drift is measured separately and never supplied to this bank.

Image tests share the standalone corruption code. Occlusion zeros a square of side round(0.4 × 28). Erasure uses probability 0.35, Gaussian noise uses standard deviation 0.30 with clipping, and salt-and-pepper replacement uses probability 0.30. The clean read takes the original image. Enrolled identification chooses the original enrolled target nearest to the recalled vector. This rate has an identity ground truth only for enrolled targets. Damaged-region MSE counts all intervention coordinates. Missing foreground recovery counts target pixels ≥0.5 driven below 0.5 that return to ≥0.5. False foreground counts predictions ≥0.5 among coordinates where both cue and target were below 0.5. Empty denominators are recorded as null.

Pairwise distances and movement use Euclidean distance divided by $\sqrt d$ so squared values are per-coordinate errors. Cumulative movement sums accepted Kalman displacements for each storage index, excluding the jump on replacement, and the counter records those swaps separately. In live runs an index can represent multiple identities. Net displacement measures final distance from the initial vector at the same index. The mean/minimum spacing ratios compare final and enrolled prototype geometry. In the diagnostic summaries a distant pair has $D_{ij}$ greater than twice the median initial nearest-neighbor squared spacing per coordinate. Far-only movement is measured for slots distant from **every** input in the batch. This external diagnostic criterion never affects writes.

Per-seed JSON includes per-slot final $P,Q,S$, last-batch $R,G,n$, cumulative movement, seven-bin histograms of global/effective responsibility and novelty, phase-specific distant evidence, historical recall trajectories, timing and tensor bytes. A historical hard/legacy-soft bank occupies $8K(d+2)$ bytes of persistent float64 tensors. The experimental bank occupies $8K(d+3)$, plus fixed-size configuration. Audit matrices, validation targets, snapshots and temporary candidate storage are external or transient.

## Reproduction

From the repository root with the existing PyTorch environment and the two official datasets cached in `data/`, run the following commands.

```powershell
python "experiment-id 11/compatibility_study.py"
python "experiment-id 11/compatibility_report.py"
python -m pytest -q tests/test_compatibility_gass.py tests/test_hopfield_gass.py
```

The first command runs the validation sweep and all protocols with training seeds 42–44. For separate processes, run `--run tune` first, then select protocols via `--run`, seeds via `--seeds`, and a common output directory via `--out`. The reporting command accepts `--dir`. Benchmark defaults are CPU and two PyTorch threads. [Study runner](compatibility_study.py) · [Report and figure generation](compatibility_report.py)
