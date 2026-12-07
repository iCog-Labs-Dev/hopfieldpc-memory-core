# Adaptive compatibility and independent drift in Hopfield GASS

This experiment asks whether a memory observing a stream of vectors can decide when to protect a prototype and when to move it. The evaluation follows both the original pattern identity and the current target. The comparison includes eight write rules with replacement enabled and disabled. [Three-seed tables and plots](results/adaptive_drift/REPORT.md) · [Per-seed measurements](results/adaptive_drift/per_seed.csv)

## Findings

**Using both uncertainty-aware compatibility and independent innovation estimates restored tracking in cases where either change alone left the memory nearly stationary. The same response also erased established patterns under repeated unrelated observations.** All numbers below are three-seed means.

| Outcome | Hard | Original gate | Both changes | Both with capped $Q$ |
|---|---:|---:|---:|---:|
| Abrupt synthetic shift, final source-slot MSE, frozen ↓ | 0.4445 | 3.0868 | 0.0001 | 3.0839 |
| Identical observations from an unrelated source, MSE to original source, frozen ↓ | 1.7119 | 0.0006 | 3.0365 | 0.0011 |
| Occluded enrolled digit ID after 4,096 distractors, frozen ↑ | 53.3% | 98.3% | 37.5% | 37.5% |
| Same episodic test with live replacement ↑ | 22.9% | 30.8% | 25.0% | 25.0% |
| Damaged classifier accuracy, live ↑ | 66.8% | 64.1% | 69.6% | 63.7% |
| Damaged autoencoder pixel MSE, live ↓ | 0.06834 | 0.06870 | 0.06753 | 0.06806 |

**What the vector stream can tell us.** The abrupt-shift and persistent-distractor experiments shared every input, responsibility and internal state. Only the evaluation target differed. For original target $p$ and shifted target $p+u$, any common estimate $z$ satisfies

$$
\frac{\Vert z-p\Vert^2+\Vert z-(p+u)\Vert^2}{2d}
=\frac{\Vert z-(p+u/2)\Vert^2}{d}+\frac{\Vert u\Vert^2}{4d}.
$$

Thus at least one interpretation incurs MSE of $\Vert u\Vert^2/(4d)$ or more when tracking the same designated source. Directional consistency alone cannot identify which association the evaluator wants to preserve. This limit concerns observationally identical histories. In the gradual-shift experiment, all eight frozen arms followed the source, with final source-slot MSE between 0.00043 and 0.00111. [Synthetic measurements and trajectories](results/adaptive_drift/REPORT.md#synthetic-streams)

**Why the original episodic memories were lost.** Every live arm accepted 64 swaps during the 64 distractor batches. For the original gate, about 19.7 of 80 original slots survived. Occluded recall was 98.3% among survivors, 8.8% among evicted identities and 30.8% overall. The bank made from the slot occupants' birth vectors already scored 30.8%. Subsequent movement and addressing produced no net change in this measure. Unrestricted soft writes retained 36.3 original slots on average and reached 47.1% overall. The combined estimator retained 23.7 slots but identified only 37.6% of surviving originals. Its observed birth-vector, final-value and final-address stages scored 31.3%, 12.1% and 25.0% respectively. Eviction dominated loss for the original gate. With the combined estimator, movement also impaired surviving memories and readdressing recovered some of that loss. [Episodic results](results/adaptive_drift/REPORT.md#episodic-memory)

**Batching matters.** With replacement disabled, 128 copies of one distant cue in one batch moved the most affected combined slot by 0.00008 per-coordinate RMS. Presenting the same copies one at a time moved it by 1.723. Splitting the batch gave the cue repeated opportunities to use variance estimated on previous writes. Across slots, mean peak $Q$ rose from 0.516 to 12.873. The cap held peak $Q$ to 0.1 and blocked displacement on the individual schedule. The original gate showed the reverse behavior in this probe. The single batch supplied enough total mass for movement (0.196 RMS), while individual cues never crossed the mass threshold. [Batch-size results](results/adaptive_drift/REPORT.md#repeated-distant-observations)

**Real image and encoder tasks.** Inside the occluded region of unseen images, live hard versus combined MSE was 0.09994 versus 0.09815 on MNIST at capacity 32 and 0.09564 versus 0.09602 at capacity 80. Fashion-MNIST gave 0.08318 versus 0.07924 at capacity 32 and 0.08285 versus 0.07908 at capacity 80. At Fashion capacity 80 the combined arm improved on hard in two of three seeds. For the live classifier, direct bypass achieved 78.0% on damaged hidden states, above every memory arm. For the live autoencoder, combined writes reduced damaged-input pixel MSE from bypass's 0.07131 to 0.06753. Clean bypass MSE was 0.06236 and clean combined MSE was 0.06296. The frozen classifier recovered from 13.9% with the original gate to 52.7% with both changes. A high original-anchor score alone would miss that recovery. [Compression](results/adaptive_drift/REPORT.md#image-compression) · [Encoder results](results/adaptive_drift/REPORT.md#learning-encoders)

**Operating cost and default.** At capacity 80 with 784-dimensional vectors, hard assignment used 503,040 tensor bytes, the original gate used 503,680 and innovation used 1,005,440. Mean instrumented MNIST write time was 2.78 s for hard, 4.97 s for gated and 5.77 s for combined. The training scores tied exactly at caps 0.1 and 1.0 for the selected $\eta$ and floor. The grid selected the smaller cap first. Its protection and undertracking in the matched synthetic probe are results for that operating point. The task and seed differences support keeping hard assignment as the general default. [Runtime and storage](results/adaptive_drift/REPORT.md#runtime-and-storage) · [Per-seed data](results/adaptive_drift/per_seed.csv)

## One write, in time order

Each slot stores one retrievable pattern $p_j\in\mathbb R^d$, its posterior variance $P_j$, and its process variance $Q_j$. The compatibility writers also store a scalar dispersion $S_j$. Innovation variants use a second $d$-vector $b_j$ as a signed running statistic. Only $p_j$ serves as a key or contributes value content during recall.

1. **Apply the existing structural rule.** Enroll the first distinct observations until the bank is full. On the remaining minibatch, the live bank may replace one slot with the input least covered by the current bank. Every write arm uses the same coverage criterion. A new identity starts with zero $P$ and $b$, the configured initial $Q$ and the existing local spacing initialization for $S$. Original movement-based arms start with $Q=0$. In a frozen run the bank starts full and skips this replacement step.
2. **Compute relative and absolute evidence.** Use the post-enrollment, post-replacement centers and the statistics from preceding writes. For $K$ occupied slots, let $o=K^{-1}\sum_jp_j$ and $s^2=K^{-1}\sum_j\Vert p_j-o\Vert^2$. Set $s=1$ when the spread is zero. The address is $a(x)=[x-o,s]/\Vert[x-o,s]\Vert$. Define

$$
r_{ij}=\operatorname{softmax}_j(\beta_w a(x_i)^\top a(p_j)),\qquad
D_{ij}=\Vert x_i-p_j\Vert^2/d .
$$

The original width is $H_j=\max(S_j,\epsilon)$. The uncertainty-aware width is $H_j=S_j+P_j+Q_j+\epsilon$. Then

$$
c_{ij}=\exp[-D_{ij}/(2H_j)],\qquad
e_{ij}=r_{ij}c_{ij},\qquad \nu_i=1-\sum_j e_{ij}.
$$

The cutoff arm also multiplies $e_{ij}$ by $\mathbf 1[c_{ij}\ge 0.1]$. The ungated arm uses $e=r$. Effective mass can sum to less than one. The memory never redistributes the remainder.

3. **Update the pattern and its local uncertainty.** Set $n_j=\sum_i e_{ij}$, $\bar x_j=\sum_i e_{ij}x_i/n_j$ and $R_j=\sum_i e_{ij}D_{ij}/n_j$. A gated slot requires $n_j\ge 0.05$ to update its center, posterior and dispersion. The Kalman calculation uses the process variance available **at the start of this write**.

$$
P_j^-=P_j+Q_j,\quad
G_j=\frac{n_jP_j^-}{R_j+n_jP_j^-},\quad
p'_j=p_j+G_j(\bar x_j-p_j),\quad P'_j=(1-G_j)P_j^- .
$$

The existing zero-prior bootstrap uses $R_j$ when $P_j^-=0$ and $R_j>0$. With positive prior and zero residual the gain is one. When both terms vanish it is zero. An eligible dispersion update gives $S'_j=\max(\epsilon,0.9S_j+0.1R_j)$. A new slot normally uses $S_j=\max(\epsilon,0.25\min_{\ell\ne j}D(p_j,p_\ell)/4)$, where 0.25 is the previous training-selected multiplier. A singleton defers initialization until a neighbor or a positive residual is available. [Full baseline equations and edge cases](COMPATIBILITY_WRITES.md)

4. **Predict process variance for the next write.** The movement estimator uses $Q'_j=0.9Q_j+0.1\Vert p'_j-p_j\Vert^2/d$ on eligible slots. The independent estimator uses ungated responsibilities and the center **before** Kalman movement. For $m_j=\sum_i r_{ij}>0$,

$$
\delta_j=\frac{\sum_i r_{ij}(x_i-p_j)}{m_j},\qquad
b'_j=(1-\eta)b_j+\eta\delta_j,\qquad
Q'_j=Q_{\min}+\Vert b'_j\Vert^2/d .
$$

The bounded variant takes $\min(Q_{\max},Q'_j)$. The vector EMA itself remains uncapped. A nonzero gross assignment can therefore raise future $Q$ even when this write had zero accepted movement. An exactly zero gross mass leaves $b_j,Q_j$ untouched. A positive but tiny gross mass still gives a conditional direction. Repeating a cue assigned even weakly to a slot can influence that direction. An optional explicit retention veto discards the local proposal, including its innovation update. The eight primary arms use no retention veto. Initial $Q_{\min}$ applies to every independently estimated slot, including replacements. One write advances the EMA clock once, independent of minibatch size. [Implementation](../src/hopfieldpc/gass/compatibility.py)

**Read.** For a cue $q$, the answer is $\hat x=\sum_jp_j\,\operatorname{softmax}_j(\beta_r a(q)^\top a(p_j))$. The bank sets $\beta_r=\log((K-1)/10^{-4})/\max(\min_{j\ne k}(1-a(p_j)^\top a(p_k)),\epsilon_{\mathrm{machine}})$ for $K>1$ and uses one for a singleton. Corruption metadata, $b_j$, labels, downstream gradients and encoder parameters are absent from the read. [Shared Hopfield reader](../src/hopfieldpc/gass/associative.py)

## Arms and calibration

| CLI arm | Write rule | Process variance |
|---|---|---|
| hard | Existing nearest-slot assignment, default | Accepted movement |
| soft | Augmented-address global softmax | Accepted movement |
| gated | Absolute dispersion gate | Accepted movement |
| uncertain | Uncertainty-aware gate | Accepted movement |
| innovation | Absolute dispersion gate | Ungated directional EMA |
| combined | Uncertainty-aware gate | Ungated directional EMA |
| bounded | Uncertainty-aware gate | Ungated directional EMA with a cap |
| cutoff | Absolute dispersion gate, cutoff 0.1 | Accepted movement |

All experimental arms use $\beta_w=32$ and $\epsilon=10^{-12}$. The existing legacy soft and retention configurations also remain available in the launchers. For the experimental rates and bounds, grid search crossed $\eta\in\{0.05,0.2\}$, $Q_{\min}\in\{0,0.001\}$ and $Q_{\max}\in\{0.01,0.1,1\}$. Each configuration ran on seeds 101–103. Within each seed, 80 MNIST training vectors were enrolled, 512 different training vectors supplied writes, and 128 held-out training vectors supplied validation cues. A separate frozen, six-slot synthetic bank followed a displaced cluster for 16 batches. The score averaged four equally weighted components. They were enrolled occlusion miss rate, held-out occluded MSE divided by target variance, tracking MSE divided by squared shift per coordinate, and disturbance of the original prototype on that same scale. The selected settings were $\eta=0.2$, $Q_{\min}=0.001$ and $Q_{\max}=0.1$. Both innovation arms without a cap use the same selected rate and floor. The floor and cap are in **input coordinate variance units**. Rescaling a representation can change the operating point. [Grid and seed-level scores](results/adaptive_drift/validation.json)

## Measuring eviction, movement and addressing

For a proposed swap, let $P$ and $P'$ be the occupied banks immediately before and after replacing a vector. The actual objective evaluated on that step is

$$
J(B;X,P)=\sum_{x\in X}\min_{v\in B}\Vert x-v\Vert^2
+\sum_{p\in P}\min_{v\in B}\Vert p-v\Vert^2 .
$$

Accepted events record $J(P;X,P)$, $J(P';X,P)$, step, slot, incoming row index, original identity if still present, and straight-line and cumulative displacement of the evicted occupant since enrollment. Swap frequency is the event count divided by total write steps. Six accepted events had independently summed costs equal within float64 rounding. The largest apparent increase was $1.82\times 10^{-12}$ on a cost of 11,008.78. The policy compares the decomposed batch improvement with the deletion cost. A survivor is an original slot identity that never experienced eviction. Survivors may have moved. A previously evicted image can still be recalled through other slots. Conditional identity scores use each subgroup's own denominator. The external observer alone holds the initial vectors, replacement vectors and survival flags.

To attribute observed changes in enrolled identification, use the same evaluation cues at four stages. Let $A$ contain original centers, $B$ each slot's most recently enrolled vector, $F$ final centers, and $W_M$ Hopfield cue weights computed from bank $M$. The four predictions are $W_AA$, $W_BB$, $W_BF$, $W_FF$. Consecutive accuracy differences measure the observed replacement history, movement of values holding addresses fixed, and changing addressing holding final values fixed. They telescope exactly. Their division depends on this ordering and on which replacements earlier movement led the policy to choose. It is a retrospective diagnostic. Frozen banks independently measure the effect of writes with no eviction. [Lineage and instrumentation](drift_audit.py)

## Benchmarks and measurement units

- **Synthetic.** Six two-dimensional anchors with seed-specific rotation. Each independent case starts identically with four stationary batches of 16, then 20 batches of stationary, gradual, abrupt, isolated, persistent, repeated-identical, or rare-then-frequent arrivals. The abrupt and persistent cases have exactly the same initial state and observed batches. In one, the established source moves. In the other, it stays in place and a new source generates the arrivals. Both the designated slot's tracking error and recall of the target are scored. A live storage index can change identity.
- **Batch size.** The two-slot probe presents 1, 8, 32, 128 or 256 copies of a distant vector either in one batch or one at a time. The original strongest-slot compatibility is 0.001. Each schedule, arm and layout starts from fresh enrollment. Outcomes include maximum slot displacement, peak $Q$, accepted swaps, effective mass and final gains.
- **Episodic.** Enroll 80 MNIST training images, rehearse five shuffled batches, then write 4,096 disjoint images in 64 batches. Score clean, 40%-side square occlusion, 35% coordinate erasure, clipped Gaussian noise of standard deviation 0.30 and 30% salt-and-pepper corruption. The before/after comparison uses identical cues. Identity is the nearest **original enrolled vector** to the output. All conditions also have reconstruction errors.
- **Compression.** Both MNIST and Fashion-MNIST use all 60,000 training and 10,000 official test images. Capacities 32 and 80 each run with both live and frozen slots. After enrollment the stream uses batches of 256. The occlusion zeros an 11-by-11 square in a 28-by-28 image. Damaged-region MSE averages intervention coordinates. Foreground recovery measures originally bright ($\ge0.5$) pixels driven below threshold that return above threshold. False foreground measures predicted bright pixels among originally and observably dark coordinates.
- **Learning encoders.** Each seed trains one classifier and, separately, one autoencoder with a 32-dimensional bottleneck. Each uses Adam at 0.001, 2,048 training examples, batch size 64, three epochs and the first 1,024 official test digits. Every observer receives the same detached pre-backpropagation vectors for its task. The evaluator uses original embeddings, current re-encoded anchors, clean test embeddings and 35% hidden-coordinate erasure. Direct bypass feeds the same clean or damaged embedding straight to the same head. Task scores are classifier accuracy or decoded pixel MSE.

Evaluation seeds are 42–44. Records include per-slot $P,Q,R,S$, gains, mass, innovation RMS, compatibility means and empirical compatibility histograms. For hard assignment, compatibility is undefined. For ungated soft assignment it is a diagnostic. A per-slot innovation RMS is the norm of the diagnostic $\delta_j$ divided by $\sqrt d$, including on arms which never store the EMA. Synthetic archives contain every post-write state. Larger protocols sample during and at the end of training. Runtime measures CPU wall time with concurrent jobs. Persistent float64 tensor bytes are $8K(d+2)$ for hard, $8K(d+3)$ for compatibility, and $8K(2d+3)$ for directional EMA. The last cost includes the auxiliary vector. Temporary diagnostics and external research snapshots are excluded.

## Regression checks

The tests independently calculate the pre-gate directional mean, the delayed width on the following batch and the capped variance. They exercise the case where the gate admits no learning mass but the innovation estimator still sees the observation. They also check detached gradients, continuation from a checkpoint, loading earlier checkpoints, replacement and estimator reset, the coverage objective computed directly on old centers and incoming vectors, and the incoming row index when enrollment and replacement occur within the same write. An explicitly vetoed update leaves the staged state untouched. [Update tests](../tests/test_adaptive_drift.py)

The protocol tests check identity denominators, empty subgroups and the exact equality of the two deliberately ambiguous input streams. The reader matches the official JKU static Hopfield computation after an adaptive write. Across both datasets, both capacities and all three seeds, the live hard, unrestricted soft and original gated runs reproduced the previous damage-region MSE exactly. The historical live hard classifier's damaged accuracy also matched separately on each seed. [Protocol tests](tests/test_drift_protocols.py) · [JKU equivalence test](../tests/test_hopfield_gass.py)

## Reproduction

From the repository root, with the project dependencies and official datasets cached under `data/`, run

```powershell
python "experiment-id 11/drift_validation.py"
python "experiment-id 11/drift_study.py"
python "experiment-id 11/drift_report.py"
python -m pytest -q tests/test_adaptive_drift.py tests/test_hopfield_gass.py "experiment-id 11/tests/test_drift_protocols.py"
```

The recorded runs used one CPU thread for the synthetic and batch probes and two for the image and encoder benchmarks. The study accepts `--seeds`, `--run`, `--datasets`, `--capacities`, `--threads` and `--out`. Raw reports are gzip-compressed JSON. Use the arm names above with `--hopfield-write` in the existing classification, standalone or autoencoder launchers or select the arm in either reconstruction UI. [Benchmark runner](drift_study.py) · [Synthetic and neural streams](drift_challenges.py) · [Report generator](drift_report.py)
