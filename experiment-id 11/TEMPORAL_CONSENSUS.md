# Does pooling evidence across writes help Hopfield GASS track a learning encoder?

**Keep hard assignment as the default.** Pooling independent observations across two to eight minibatches substantially improved tracking when the same translation really did affect sparsely observed regions. On MNIST, the learned representations also had a large shared translation component. Recovering its direction and scale from the memory's unpaired observations was harder. No tested window improved both current recall and downstream performance while retaining enough original associations on all three seeds. [Measurements and plots](results/temporal_consensus/REPORT.md)

## Measuring the movement the memory would need to track

An external evaluator encodes the same inputs on both sides of an optimizer step. For a block of $W$ steps starting at $t$, the endpoints are immediately before step $t$ and immediately after step $t+W-1$. Define

$$
\Delta_i=E_{\theta_{t+W}}(x_i)-E_{\theta_t}(x_i),\qquad
b_*=\sum_i w_i\Delta_i,\qquad T=\frac{1}{d}\sum_i w_i\|\Delta_i\|^2.
$$

The nonnegative weights sum to one. Sample weighting gives each input $1/B$. For equal-region weighting, assign an input at the start of the interval to its nearest re-encoded enrollment anchor in Euclidean distance. With $H$ occupied regions and $n_h$ inputs in region $h$, use $w_i=1/(Hn_h)$. Each occupied region then has equal influence, and variation *within* each region still contributes to the denominator.

$$
C=\frac{\|b_*\|^2/d}{T},\qquad
U=\frac{\sum_i w_i\|\Delta_i-b_*\|^2/d}{T}.
$$

The weighted mean minimizes squared residual error. Expanding the residual squares gives $T=\|b_*\|^2/d+\sum_i w_i\|\Delta_i-b_*\|^2/d$ because the weighted centered displacements sum to zero. Thus $C+U=1$ for $T>0$. A stationary interval has $T=0$ and both ratios are undefined. The evaluator records the energy, independently computes both ratios and records undefined ratios as null.

We first ran this diagnostic without a memory. Each seed used the exact optimizer minibatch for single-step measurements and a separate fixed panel of 256 MNIST training inputs for matched intervals. The panel is disjoint from the 2,048 examples used to train the encoder. The benchmark used 80 anchors, 32 latent coordinates, Adam at 0.001, batches of 64 and three epochs (96 steps) for each task. The memory receives a detached pre-backpropagation vector once per sample occurrence. Pairings, regions, optimizer state, downstream heads and corruption metadata belong to the evaluator. [Diagnostic implementation](temporal_encoder_drift.py) · [Per-seed geometry](results/temporal_consensus/geometry_per_seed.csv)

## Read and write equations

Let $p_j$ be the sole retrievable vector in occupied slot $j$. The existing augmented address is $a(x)=[x-\mu,s]/\|[x-\mu,s]\|$, where $\mu$ is the mean center and $s$ is the RMS distance of the centers from $\mu$ (one in a constant bank). The memory read and the relative write responsibility are

$$
\hat x(q)=\sum_j p_j\,\operatorname{softmax}_j\!\left(\beta_r a(q)^\top a(p_j)\right),\qquad
r_{ij}=\operatorname{softmax}_j\!\left(\beta_w a(x_i)^\top a(p_j)\right).
$$

The reader uses the existing address-separation temperature. The experiments use $\beta_w=32$. Enrollment stores distinct vectors until the bank fills. Any remaining rows in that write are eligible for correction. Online correction uses the existing optional replacement rule before computing innovations. Only writes that reach correction advance the window. Ordinary writes and reads require no labels or model access. [Address, temperature and replacement equations](HOPFIELD_GASS_MATH.md)

**Disjoint support.** Within each non-overlapping block of $W$ writes, a row votes for its single maximum-responsibility slot if $\max_j r_{ij}\ge\gamma$. Count each distinct numeric vector once across the block, including when a slot is replaced. A row rejected for low confidence has cast no vote. Let $I_{j,t}$ be the retained rows for the slot. With $p_{j,t}$ its post-replacement, pre-correction center, the per-write and block statistics are

$$
n_{j,t}=|I_{j,t}|,\quad n_{j,t}\delta_{j,t}=\sum_{i\in I_{j,t}}(x_i-p_{j,t}),\quad
A_j=\sum_t n_{j,t}\delta_{j,t},\quad N_j=\sum_t n_{j,t},\quad \bar\delta_j=A_j/N_j .
$$

The final quotient is evaluated only for $N_j\ge m=2$. Each retained vector has equal weight in its slot. The confidence threshold determines eligibility. Within a batch the implementation compares exact rows. Across batches it stores 16-byte BLAKE2b digests of canonical little-endian float64 values, with signed zeros normalized. A digest collision would discard a distinct row. Distinct numeric rows can still be statistically dependent, including almost-identical measurements. The duplicate guarantee applies to votes. Every incoming row continues to participate in the ordinary Kalman correction.

**Evidence age and identity.** Maintain the cumulative center travel $L_j=\sum_u\|p_{j,u+1}-p_{j,u}\|/\sqrt d$ since the first retained vote, using accepted movements. Before adding new evidence, clear $A_j,N_j$, the first-vote index and $L_j$ if $L_j^2>\max(S_j,\epsilon)$ or the slot was replaced. By the triangle inequality, $L_j$ bounds the RMS change to any retained residual caused by the center moving since that vote. This is a staleness bound in center coordinates. The encoder can change even while a center stays still. Digests of previously counted rows survive a slot reset until the block ends. Every vote expires after at most $W-1$ intervening writes. A checkpoint preserves a partial block and a pending forecast.

**A feasible quorum.** For $h$ writes so far in the block, with $B_u$ rows each, define

$$
M_h=\min\left(K,\left\lfloor\frac{\sum_{u=1}^{h} B_u}{hm}\right\rfloor\right),\qquad
q_h=\max(3,\lceil f_{\min} M_h\rceil),\qquad
\mathcal J=\{j:N_j\ge m\},\qquad f_{\rm observed}=|\mathcal J|/K .
$$

The relative threshold scales with the **average batch size**. At fixed batch size the one-batch and temporal arms therefore have the same quorum. Pooling gives them different opportunities to meet it. The absolute floor still prevents decisions from one or two slots. At $K=80,B=64$, the original population rule required 50 slots and at least 100 distinct rows. The feasible rule requires four slots with at least two rows each. A window that never sees three independently supported slots always abstains. The old estimator also confidence-weights the within-slot mean. The feasible and temporal arms share the same unweighted mean, so their comparison isolates accumulation.

**One decision per block.** At the last write, if $|\mathcal J|\ge q_W$, compute

$$
b=\arg\min_z\sum_{j\in\mathcal J}\|\bar\delta_j-z\|,\qquad
V=\|b\|^2/d,\qquad
D=\operatorname{median}_{j\in\mathcal J}\|\bar\delta_j-b\|^2/d,\qquad
\rho=D/(V+\epsilon).
$$

Accept if $V/\max(\operatorname{median}_{j\in\mathcal J}S_j,\epsilon)\ge0.15$ and $\rho\le0.65$, with $\epsilon=10^{-12}$. Dispersion is read before correction. The geometric median uses the original modified Weiszfeld solver, with up to 80 iterations and tolerance $10^{-7}$ in rescaled coordinates. Scalar medians use the lower middle observation for even counts. Store $b_t=b$ on acceptance and zero on abstention or an intermediate collection step. Discard accumulated evidence after the decision. The optional pre-existing retention veto also clears a rejected write's temporal evidence. [Estimator](../src/hopfieldpc/gass/temporal.py) · [Shared decision rule](../src/hopfieldpc/gass/consensus.py)

**Kalman correction.** $P_j$ is uncertainty in the prototype, $S_j$ is a running within-slot residual scale, and $Q_j^{\rm base}$ tracks accepted center motion. A forecast produced by write $t-1$ can affect only write $t$. Set $u_{j,t}=0$ for an identity replaced on this write and one otherwise. The experiment uses $\lambda=1$.

$$
Q_{j,t}^{\rm used}=Q_{j,t}^{\rm base}+u_{j,t}\lambda\|b_{t-1}\|^2/d,\quad
e_{ij}=\|x_i-p_j\|^2/d,\quad
c_{ij}=\exp\!\left[-\frac{e_{ij}}{2(S_j+P_j+Q_{j,t}^{\rm used}+\epsilon)}\right],\quad
\tilde r_{ij}=r_{ij}c_{ij}.
$$

The effective weights keep their absolute mass. With $m_j=\sum_i\tilde r_{ij}$, define the conditional mean $\bar x_j$ and noise estimate $R_j$ using weights $\tilde r_{ij}/m_j$ for positive mass. In particular $R_j=\sum_i\tilde r_{ij}e_{ij}/m_j$. For an active slot ($m_j\ge0.05$), use

$$
P_j^-=P_j+Q_{j,t}^{\rm used},\qquad
G_j=\frac{m_j P_j^-}{R_j+m_jP_j^-},\qquad
p_j'=p_j+G_j(\bar x_j-p_j),\qquad P_j'=(1-G_j)P_j^- .
$$

A zero prior uses $R_j$ for initialization. If both terms in the gain denominator vanish, the gain is zero. An accepted correction gives

$$
Q_{j,t+1}^{\rm base}=0.9Q_{j,t}^{\rm base}+0.1\|p_j'-p_j\|^2/d,\qquad
S_j'=\max(\epsilon,0.9S_j+0.1R_j).
$$

Inactive slots retain their state. Dispersion initializes from center spacing and is updated when the slot has sufficient mass and a positive old or measured scale. Only actual motion feeds back into the base variance. A bonus can indirectly influence the posterior through that write's correction, but its additive value expires after that write. The temporal estimator makes no direct shift of a prototype. The previous predictive baseline remains `consensus_predict`. [Kalman implementation](../src/hopfieldpc/gass/compatibility.py) · [Previous predictive comparison](CONSENSUS.md)

## What the comparisons establish

1. **The original quorum explains the silence at batch size 64.** It was arithmetically impossible. Training-only calibration used three separate seeds (301–303), 80 actual MNIST training anchors per seed and 16 combinations of confidence and support fraction. The minimum balanced false-positive and false-negative error was 0.3214 at $(\gamma,f_{\min})=(0.35,0.125)$. In the 12 positive and 21 negative trials the old rule accepted 0 and 0. The feasible rule accepted 6 and 3. All three false accepts were partial interference. Relaxing support therefore bought both sensitivity and false alarms. These are calibration outcomes on constructed perturbations. [Grid, labels and decisions](results/temporal_consensus/validation.json)
2. **Time supplies missing spatial coverage in a controlled stream.** Eight four-dimensional regions moved together. Each eight-row write covered only two regions, with four distinct jittered rows per region. A shuffled cycle covered all eight in four writes. Compared with the matched feasible control, two-batch windows cut population tracking MSE by **80.2%, 86.2% and 77.0%** on seeds 42, 43 and 44. Four- and eight-batch windows also passed on all seeds. The 16-batch window improved by 18.6% on seed 42, below the 20% threshold. The other requirements were a positive consensus count, zero accepts on repeated-only evidence and extra distant-interference disturbance at most 1% of initial squared spacing. Extra disturbance was zero in that sparse far-interference control. [Per-seed decisions](results/temporal_consensus/sparse_decision.json)
3. **A shared translation explains meaningful real movement, with a task-dependent scale.** Average one-step $C$ across the three epochs was **0.694, 0.861, 0.901** for classification and **0.965, 0.951, 0.776** for the autoencoder. Equal-region weighting gave **0.691, 0.861, 0.901** and **0.966, 0.953, 0.776** respectively. Classifier mean squared displacement per coordinate rose from 0.0109 to 0.0379, while autoencoder displacement fell from 0.132 to 0.00377. A large late autoencoder $C$ can therefore correspond to little absolute motion. The plots show seed ranges, and the CSV includes energy-weighted coherence and $U$. [Geometry and figures](results/temporal_consensus/REPORT.md)
4. **Better tracking could cost established memories.** The classifier's four-batch window with fixed slot identities accepted 8 of 72 completed blocks. The old quorum accepted 0 of 288 writes and the feasible control accepted 67 of 288. Four-batch damaged accuracy rose from 44.69% to 53.91% relative to the feasible control, while identification of the original noisy anchor fell from 93.33% to 82.08%. Current re-encoded anchor MSE averaged 4.17 versus 4.51. The live four-batch arm accepted zero blocks for either task. On the frozen autoencoder it accepted once in 72 blocks. That estimate had cosine 0.89 with the measured translation but 16.6 times its norm. A prototype residual includes accumulated lag and sample composition. Even a good direction can badly misstate how far the encoder moved during the window. [Per-seed alignment and recall](results/temporal_consensus/encoder_per_seed.csv)
5. **The encoder results do not justify the additional cost.** Promotion required, on each of three seeds for the same task and layout, at least 5% lower re-encoded anchor MSE, at least one percentage point higher damaged classification accuracy or 2% lower damaged reconstruction MSE, and at most five percentage points lost in original noisy-anchor identification, all relative to the feasible one-batch control. No combination passed. The planned full MNIST and Fashion-MNIST pixel sweeps therefore stopped at the encoder decision. This conclusion applies to these encoders, budgets, corruption and seeds. [All promotion components](results/temporal_consensus/pixel_decision.json)

The frozen classifier's result can be read seed by seed. The reference is the feasible single-batch writer, and each percentage is computed on the same cues in both arms.

| Seed | Damaged accuracy, feasible → four batches | Original ID, feasible → four batches | Current anchor MSE, feasible → four batches | Met all criteria |
|---|---:|---:|---:|---|
| 42 | 45.12% → 52.83% | 92.50% → 87.50% | 5.443 → 5.146 | Yes |
| 43 | 53.81% → 61.52% | 92.50% → 80.00% | 3.067 → 3.532 | No |
| 44 | 35.16% → 47.36% | 95.00% → 78.75% | 5.023 → 3.827 | No |

In the frozen classifier every four-batch block met the support requirement. Of the 72 blocks, 41 failed the disagreement test, 23 fell below minimum displacement and eight were accepted. In the frozen autoencoder, 68 of 72 blocks still had insufficient support. This distinguishes two regimes within the same experiment. The classifier frequently had enough votes pointing in incompatible directions. The autoencoder rarely produced enough eligible winners. [Per-seed support and rejection counts](results/temporal_consensus/encoder_per_seed.csv)

All comparisons used identical starting banks, streams and seeds within a protocol. The frozen study compared hard assignment, global soft, compatibility-gated, per-slot combined innovation, original single-batch consensus Q, feasible single-batch consensus Q and all four temporal windows. Frozen here means that slot identities persist while prototype values continue to learn. The successful synthetic configurations also ran with the existing replacement policy enabled. The 15 streams include gradual and abrupt translation, local and independent movement, rotation, scaling, opposing motions, interference and duplicates across writes. Three pairs have identical observed rows under different external interpretations. Their complete persistent state hashes matched after every write, including the fingerprints and partial accumulators. The four-batch writer improved sparse-translation MSE from 3.064 to 0.836, but increased MSE on the observationally identical coordinated distractors from 0.000134 to 1.986. The per-slot combined estimator achieved 0.0103 and 2.954 on the same pair. A slot-index tracking score with live replacement also includes changes of identity. The archived lineage and memory-read scores expose that effect. [Streams](temporal_streams.py) · [Per-seed synthetic measurements](results/temporal_consensus/synthetic_per_seed.csv)

For the neural benchmark we used the same fixed 1,024 official MNIST test examples as the earlier study. At evaluation, 35% of latent coordinates were erased for the damaged condition. Classification uses accuracy, reconstruction uses decoded pixel MSE, current recall queries the re-encoded original anchors, and retention queries fixed noisy enrollment cues and scores the nearest original identity. The evaluator also scores bypassing memory. Estimated versus true translation uses the fixed panel over the *same completed window*, with both weightings. Direction cosine and norm ratio use accepted nonzero pairs. Pooled forecast NMSE sums squared vector errors over all completed windows and divides by summed true translation energy. A zero forecast scores one if that energy is positive. Alignment is retrospective. The post-final-step encoder state was unavailable when the memory produced its estimate.

## Storage and timing

In a partial block, the bank keeps a shared $d$-vector for the next write, a $K\times d$ innovation sum, three per-slot arrays (count, first-vote step and travel), two integer counters and up to $16\sum_u B_u$ bytes of fingerprints. Auxiliary storage is $O(Kd+K+WB+d)$ for bounded batch size $B$. The sole vector returned by retrieval for each slot is its prototype. No old observation vectors are replayed. Within a write there are also $B\times K$ responsibilities, row and innovation temporaries and geometric-median work. Hashing moves unique voting rows to the CPU and may synchronize an accelerator.

At $K=80,d=784,B=64$, the feasible control peaked at **509,952 persistent tensor bytes**. The four-batch writer peaked at **1,016,704 bytes** and its float32-sum variant at **765,824 bytes**. Both reductions in word size and any near-threshold decision changes are empirical. The lower-precision version still uses $O(Kd)$ storage. A four-batch write took 14.80 ms versus 14.58 ms for the feasible control and 3.42 ms for hard assignment on this CPU. The four-batch run's sampled temporary peaks were **5,154,024 PyTorch CPU bytes** and **32,857 Python-traced bytes**, measured in separate replays. Timing is the mean of phase-specific medians over five unprofiled writes from identical checkpoints with diagnostics off and two CPU threads. Allocation measurements sample block start, closure and the following write, reporting high-water excess above the larger endpoint. These measurements cover the observed allocator activity and exclude whole-process RSS and GPU execution. [Full- and lower-precision comparisons](results/temporal_consensus/REPORT.md) · [Byte counts and individual timings](results/temporal_consensus/cost.json)

## Reproduction

Run from the repository root in the project Python environment with the official MNIST data cached. The conditional pixel stage requires Fashion-MNIST only if a writer qualifies. Geometry was measured before evaluating the new writer.

```powershell
python "experiment-id 11/temporal_encoder_drift.py"
python "experiment-id 11/temporal_study.py" --stage tune
python "experiment-id 11/temporal_study.py" --stage frozen
python "experiment-id 11/temporal_study.py" --stage decision
python "experiment-id 11/temporal_study.py" --stage encoder
python "experiment-id 11/temporal_study.py" --stage pixel-decision
python "experiment-id 11/temporal_study.py" --stage pixels
python "experiment-id 11/temporal_study.py" --stage live
python "experiment-id 11/temporal_study.py" --stage compact
python "experiment-id 11/temporal_cost.py"
python "experiment-id 11/temporal_report.py"
python -m pytest -q tests/test_temporal_consensus.py tests/test_consensus_gass.py tests/test_hopfield_gass.py "experiment-id 11/tests/test_temporal_protocol.py"
```

For an opt-in comparison in the experiment runner, select `--hopfield-write feasible_q` or `temporal_q2`, `temporal_q4`, `temporal_q8` or `temporal_q16`. Both reconstruction UIs expose the same write choices. The report checks the external encoder trajectory and the historical hard baseline. Unit tests exercise distinct evidence, unequal confidence, zero energy, region weighting, block endpoints, expiry, slot replacement, veto, checkpoint continuation, delayed nonrecursive variance and the official JKU static read. Each raw per-seed archive contains the traces used in its CSV. [Experiment runner](temporal_study.py) · [Core regressions](../tests/test_temporal_consensus.py) · [Evaluation regressions](tests/test_temporal_protocol.py)
