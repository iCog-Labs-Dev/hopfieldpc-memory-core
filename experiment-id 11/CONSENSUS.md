# Cross-prototype drift consensus in Hopfield GASS

**A shared forecast improved tracking when multiple clusters really translated together. It abstained throughout the MNIST, Fashion-MNIST and learning-encoder benchmarks. Hard assignment remains the default.** The real-data comparison includes 60,000 training and 10,000 test images per dataset at capacities 32 and 80, with live and frozen slots. [Results and figures](results/consensus/REPORT.md) · [Synthetic per-seed measurements](results/consensus/synthetic_per_seed.csv) · [Real per-seed measurements](results/consensus/real_per_seed.csv)

## Experimental findings

The following are three-seed means in frozen banks. Each entry averages squared error per coordinate across the original slots and across post-warm-up time. For distractor streams, the targets are the original patterns. The local innovation baseline stores a directional EMA for every slot.

| Stream | Original gate | Local innovation | Consensus Q | Consensus prediction |
|---|---:|---:|---:|---:|
| Shared translation | 2.5402 | 0.01457 | 0.00192 | 0.00163 |
| One moving cluster | 0.31776 | 0.00216 | 0.31775 | 0.31775 |
| Persistent distant arrivals at one cluster | 0.000066 | 0.18544 | 0.000066 | 0.000066 |
| Coordinated unrelated arrivals | 0.000162 | 2.5109 | 2.5429 | 2.5744 |
| Rotation | 0.77068 | 0.00144 | 0.77065 | 0.77065 |
| Half the clusters moving in each of two opposite directions | 2.5417 | 0.01457 | 0.56224 | 2.9474 |

The uncertainty-aware gate alone scored 2.5401 on translation. Adding the shared forecast accounts for the improvement in this comparison. With live replacement, translation errors were 0.00188 for consensus Q and 0.00162 for prediction. With isolated distant arrivals, both live consensus errors rose to 0.376 because eviction remained possible. Slot-index tracking in a live bank includes identity changes.

**Independent support addresses a specific failure mode.** In the duplicate probe, 128 copies of one distant cue gave all eight slots enough unrestricted soft mass for a naive detector to declare shared drift. Counting distinct high-confidence winners gave zero eligible slots in all three seeds. In the coordinated-arrivals experiment, different inputs genuinely won different slots and produced mutually consistent innovations. The entire sequence of bank states was identical under the translation and distractor interpretations. Distinct evidence can establish a common displacement without identifying its cause. The earlier local-shift versus distractor ambiguity also reproduced at every step.

**Prediction can overshoot.** Following a shared jump of length 1.8, the mean peak signed overshoot was 1.749 for prediction and 0.0124 for consensus Q. On a separate gradual translation, after the target stopped, ordinary one-write prediction overshot the held target by 0.058–0.078 coordinate units along the drift direction. Forcing the same last forecast onto every plateau write increased the maxima to 0.355–0.548. Opposing directions and nonlinear transformations also expose the limitation of using one shared vector. [Held-target and abrupt-jump measurements](results/consensus/REPORT.md#held-target-after-translation)

**Real-data support was the binding constraint.** For each consensus writer, 7,204 of 7,206 minibatches failed the independent support check. The remaining two had insufficient displacement. No forecast was accepted. With 80 slots, the selected quorum is 50 and each needs two distinct confident winners. A batch of 64, or even the 80-image rehearsal batch, cannot supply 100 distinct votes. A batch of 256 can in principle qualify. In an additional fixed-bank probe on MNIST training data, the selected confidence of 0.95 gave a mean supported fraction of only 0.0224 at batch size 256. Reducing confidence to 0.55 and quorum to 0.375 raised mean support to 0.365, with zero accepted estimates across 24 batches. This follow-up kept the final evaluation settings fixed. [Training threshold sensitivity](results/consensus/REPORT.md#threshold-sensitivity)

The two consensus writers consequently behaved like the underlying uncertainty-aware gate on real data. At capacity 80 with live replacement, damaged-region MSE was 0.10843 on MNIST and 0.09139 on Fashion-MNIST, compared with 0.09564 and 0.08285 for hard assignment. In the 80-digit episodic test with live replacement, occluded identity was 28.75% overall and 98.15% among survivors. With frozen slots it was 98.33% overall. The live classifier achieved 66.57% after hidden-coordinate erasure, versus 66.76% for hard assignment and 77.96% for direct bypass. Live autoencoder damaged-input pixel MSE was 0.06877, versus 0.06834 for hard and 0.07131 for bypass. Any differences from hard assignment in these real runs arise from the underlying write rule. [Full image tables](results/consensus/REPORT.md#standalone-image-memory) · [Encoder tables](results/consensus/REPORT.md#learning-encoders)

## What is computed on each write

Let $p_j\in\mathbb R^d$ be the one retrievable pattern for slot $j$. Each slot also stores three scalars, posterior variance $P_j$, movement-based process variance $Q_j^{base}$ and dispersion $S_j$. A consensus bank stores one additional vector $b_{t-1}\in\mathbb R^d$ shared by all slots. A zero vector denotes abstention. The absolute floor is $\epsilon=10^{-12}$.

1. **Structural decision and soft addressing.** Enroll distinct inputs or evaluate the existing coverage-based replacement on committed centers. Let $p$ now denote those post-structural centers, before prediction or movement. Define $o=K^{-1}\sum_jp_j$, $s^2=K^{-1}\sum_j\lVert p_j-o\rVert^2$, and $a(x)=[x-o,s]/\lVert[x-o,s]\rVert$. Zero spread uses $s=1$. Compute $r_{ij}=\operatorname{softmax}_j(32\,a(x_i)^\top a(p_j))$ over all occupied slots. These same stored addresses govern write competition in both consensus variants.

2. **Use yesterday's estimate once.** Let $I_j=1$ for an identity that existed when $b_{t-1}$ was measured. A slot replaced on the current write has $I_j=0$. With the existing enrollment policy, Kalman updates first occur after the bank is full, so there is no pending forecast before initial enrollment completes. Define the quantities used for this write by

$$
\begin{aligned}
Q_j^{used}&=Q_j^{base}+I_j\lambda\lVert b_{t-1}\rVert^2/d
&&\text{(consensus Q)},\\
p^-_j&=p_j+I_j b_{t-1}
&&\text{(consensus prediction)}.
\end{aligned}
$$

The Q-only arm uses $p_j^-=p_j$. The prediction-only arm uses $Q_j^{used}=Q_j^{base}$. The secondary interaction uses both expressions. $\lambda=1$ converts a per-coordinate squared displacement directly into a variance of the same magnitude. It was held fixed. The forecast adds to $Q^{used}$ once. Only actual accepted movement enters the next $Q^{base}$.

3. **Compute compatibility and the Kalman correction.** Using $V_j=P_j+Q_j^{used}$, calculate

$$
D_{ij}=\lVert x_i-p_j^-\rVert^2/d,\qquad c_{ij}=\exp[-D_{ij}/(2(S_j+V_j+\epsilon))],\qquad
e_{ij}=r_{ij}c_{ij},\qquad n_j=\sum_i e_{ij}.
$$

The row sum of $e$ can be below one. For eligible learning mass $n_j\ge0.05$, let $\bar x_j=\sum_i e_{ij}x_i/n_j$, $R_j=\sum_i e_{ij}D_{ij}/n_j$, and apply

$$
G_j=\frac{n_j V_j}{R_j+n_jV_j},\qquad
p'_j=p^-_j+G_j(\bar x_j-p^-_j),\qquad
P'_j=(1-G_j)V_j .
$$

The existing bootstrap substitutes $V_j=R_j$ in the Kalman calculation when the prior is zero and $R_j>0$. A zero numerator and denominator gives zero gain. An unsupported identity keeps its committed $p_j,P_j,S_j,Q_j^{base}$, including when a forecast would have shifted it. For an eligible update,

$$
Q_j^{base\,\prime}=0.9Q_j^{base}+0.1\lVert p'_j-p_j\rVert^2/d,\qquad
S'_j=\max(\epsilon,0.9 S_j+0.1R_j).
$$

The total displacement includes a committed prediction and its correction. Initial dispersion, variance handling and the scalar Kalman filter otherwise follow the compatibility baseline. [Baseline equations](COMPATIBILITY_WRITES.md) · [Kalman implementation](../src/hopfieldpc/gass/compatibility.py)

4. **Estimate the next shared forecast.** Use the previously computed $r_{ij}$ and the pre-prediction centers $p_j$. Collapse exact duplicate vectors for this estimator only. For each distinct vector $u$, let $j(u)=\arg\max_j r_{uj}$, and give it one vote if $r_{u,j(u)}\ge\gamma$. Let $U_j$ be its slot's winning set. If $|U_j|\ge m$, calculate

$$
\delta_j=\frac{\sum_{u\in U_j}r_{uj}(u-p_j)}{\sum_{u\in U_j}r_{uj}},\qquad
\mathcal J=\{j:|U_j|\ge m\},\qquad f=|\mathcal J|/K .
$$

Each observation contributes to at most one slot for drift estimation. The full minibatch, including duplicates, still supplies ordinary soft write mass. Exact deduplication does not identify different noisy observations generated by one latent source.

Require $|\mathcal J|\ge3$ and $f\ge f_{\min}$ before fitting the shared estimate. Each eligible slot has one unit of influence. Let

$$
u^\star\in\arg\min_v\sum_{j\in\mathcal J}\lVert\delta_j-v\rVert,\quad
A=\lVert u^\star\rVert^2/d,\quad
D=\operatorname{median}_{j\in\mathcal J}\lVert\delta_j-u^\star\rVert^2/d,\quad
\rho=D/(A+\epsilon).
$$

Accept $b_t=u^\star$ only if $A/\max(\operatorname{median}_{j\in\mathcal J} S_j,\epsilon)\ge a_{\min}$ and $\rho\le\rho_{\max}$. Otherwise store zero for the next write. The dispersion here also comes from before the Kalman update. If a caller explicitly enables the existing retention veto, a rejected proposal clears the outgoing forecast. The primary experiments use no veto. A forecast is a residual relative to committed centers. It may contain accumulated lag as well as one-step motion.

The geometric median uses modified Weiszfeld iterations with coincident-point handling, centered and rescaled coordinates, an 80-iteration cap and a step tolerance of $10^{-7}$ in those coordinates. Medians used for disagreement and scale use PyTorch's lower middle value for an even number of slots. A geometric median may be non-unique, especially for opposing motions. Low median disagreement does not require unanimous agreement. [Estimator implementation](../src/hopfieldpc/gass/consensus.py)

**Reader.** The returned value is $\hat x(q)=\sum_j p_j\operatorname{softmax}_j(\beta_r a(q)^\top a(p_j))$. The existing adaptive $\beta_r$ depends only on the separation of stored addresses. Reads use committed centers. The forecast, temporary predictions, corruption metadata and neural-network parameters never enter recall. [Existing reader and adaptive temperature](HOPFIELD_GASS_MATH.md)

## Evaluation design

- **Threshold calibration.** Independently generated seeds 201–203 supplied stationary, coherent, partial, sparse, opposing, boundary and noisy training examples. The 48 settings crossed confidence $\{0.55,0.8,0.95\}$, minimum distinct winners $\{2,4\}$, minimum fraction $\{0.375,0.625\}$, minimum relative power $\{0.02,0.15\}$ and maximum disagreement ratio $\{0.15,0.65\}$. We minimized the average of false-positive and false-negative rates. Ties favored a larger supporting fraction, higher confidence, more distinct winners, lower disagreement and larger minimum power, in that order. Two settings tied at 0.08333 error. The selected $(\gamma,m,f_{\min},a_{\min},\rho_{\max})=(0.95,2,0.625,0.15,0.65)$. These settings characterize small synthetic populations. The follow-up image support grid used only the official training split. [Full grid with per-seed errors](results/consensus/validation.json)
- **Synthetic evaluation.** Seeds 42–44 used identical external streams for each writer. Eight separated centers lie on a circle embedded in a seed-rotated four-dimensional space. Five stationary batches precede 25 scored batches. Balanced batches normally contain six samples per source. Cases cover shared and single-cluster translation, local near and far interference, identical copies, coordinated arrivals, stationary data, rotation, scaling, opposing directions, nonlinear deformation, a jump and a reversal. The two inherited ambiguity cases use the previous six-slot, 24-step stream. We hash every persistent tensor at every write and check both ambiguity pairs exactly. Tracking MSE uses the stipulated slot targets. Current-pattern recall MSE also measures the actual reader, independently of slot ordering. Pairwise-distance distortion compares the final pairwise distances with those of the stipulated targets. Historical recall uses fixed perturbed original cues. [Stream definitions](consensus_streams.py)
- **Progression.** Evaluate seven primary arms with frozen slots first. For each seed, require at least 20% lower mean shared-translation tracking MSE than the original gate, and extra mean near and far disturbance at most 1% of initial median nearest-neighbor squared spacing per coordinate. Both variants passed. Repeat the seven arms with live replacement, and subsequently test the prediction-plus-Q interaction with frozen slots. A separate uncertainty-aware gate without consensus isolates the contribution of the forecast. The expensive benchmarks were conditional on the frozen result. [Per-seed decision](results/consensus/decision.json)
- **Images and encoders.** Reuse the preceding experiment's exact shuffled data, corruption draws and seeds. The episodic test enrolls 80 digits, rehearses them five times, then writes 4,096 distractors. Score all original identities and the subset whose slot survived. Compressed memory uses capacity 32 or 80 and a single full training pass, then clean and 11-by-11 square occlusion reads on every official test image. Damaged MSE is over the square. Foreground recovery uses erased target pixels at or above 0.5. Incorrect additions use originally and observably dark pixels. The MNIST classifier and autoencoder each train three epochs on 2,048 examples, exposing detached 32-dimensional pre-backpropagation vectors. The evaluator scores 1,024 test examples and compares with a direct head bypass, including 35% hidden-coordinate erasure. Original-anchor retention and final re-encoded anchor errors are separate. Each new writer and hard assignment ran afresh in both layouts. The other paired real baselines come from the preceding archives. The report checks fresh hard outcomes, replacement histories, encoder trajectories and bypass scores against those archives. [Real-data protocol and attribution](ADAPTIVE_DRIFT.md)

## Memory and runtime

Exactly one shared $d$-vector persists in addition to the gated bank's $K$ patterns and $3K$ scalars. At $K=80,d=784$ this is 6,272 extra bytes over the gated bank, versus 501,760 extra bytes for the local innovation estimator. Total tensor storage was 509,952 bytes for either consensus arm and 1,005,440 bytes for local innovation.

Temporary distinct rows and winning offsets can be $O(Bd)$, per-slot sums $O(Kd)$, responsibility matrices $O(BK)$ and geometric-median work $O(|\mathcal J|d)$ per iteration. Deduplication and median fitting add computation. For one representative 256-observation CPU write, the measured transient tensor peaks were 10.70 MB for consensus Q, 11.21 MB for prediction and 6.04 MB for local innovation. Median write times were 31.0, 27.5 and 17.5 ms respectively. These decimal MB measurements are from the PyTorch CPU allocation timeline, using peak live bytes above the larger endpoint. They exclude Python overhead and untracked native allocations. Timings are seven unprofiled replays from the same checkpoint, with no returned diagnostics. [Allocator totals and individual timings](results/consensus/cost.json)

## Reproduction

For a standalone numeric stream, a forecast requires independent observations in the current minibatch. One observation still enrolls or updates memory online. A stream written exclusively one vector at a time cannot establish a multi-slot consensus with this estimator.

```python
from hopfieldpc.gass import CompatibilityGatedHopfieldGASS

bank = CompatibilityGatedHopfieldGASS(
    80,
    uncertainty_aware=True,
    consensus=dict(mode="prediction", confidence=0.95, min_distinct=2,
                   min_fraction=0.625, min_power=0.15, max_rho=0.65),
)
bank.write(observations)
recalled = bank.read(cues)
```

From the repository root, run the following in the project Python environment with the two official datasets cached. The study uses one CPU thread for synthetic work and two for image and neural runs.

```powershell
python "experiment-id 11/consensus_study.py" --stage tune
python "experiment-id 11/consensus_study.py" --stage frozen
python "experiment-id 11/consensus_study.py" --stage decision
python "experiment-id 11/consensus_study.py" --stage live
python "experiment-id 11/consensus_study.py" --stage interaction
python "experiment-id 11/consensus_study.py" --stage control
python "experiment-id 11/consensus_study.py" --stage real
python "experiment-id 11/consensus_cost.py"
python "experiment-id 11/consensus_report.py"
python -m pytest -q tests/test_consensus_gass.py tests/test_hopfield_gass.py "experiment-id 11/tests/test_consensus_protocol.py"
```

The launchers and both autoencoder UIs accept `consensus_q` and `consensus_predict`. The secondary interaction is `consensus_both`. CLI selection uses `--hopfield-write`. Regression tests cover vote uniqueness, geometric-median outliers and coincidences, lagged influence, variance nonrecursion, predicted measurement residuals, inactive identities, replacement, checkpoint continuation and JKU reader equivalence. [Core tests](../tests/test_consensus_gass.py) · [Protocol tests](tests/test_consensus_protocol.py)
