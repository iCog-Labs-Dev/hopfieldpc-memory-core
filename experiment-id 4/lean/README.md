# Lean proofs for Experiment 4 Dynamic memory

The project pins Lean and mathlib to 4.19.0. Its 29 public theorems cover exact-real equations for reads, writes and selected structural edits. They give sufficient conditions for recall and stability, and disprove unconditional convergence and retention under arbitrary writes. Dataset accuracy, whether a stream satisfies a sufficient condition, and floating-point behavior require separate evidence.

## When a cue retrieves the intended target

Let the active bank have $m ≥ 1$ slots. Suppose slot $t$ beats every competing slot by at least $g$ in the logits **after multiplying by the inverse read temperature β**. Let $R$ bound the distance from its value to any competing value, and let $e$ be the distance from its value to the intended target. With $C=(m-1)\exp(-g)$, Lean proves

$$
\|\mathrm{readout}-\mathrm{target}\| \le e + R\frac{C}{1+C}.
$$

If the distance from the target to every rival target is strictly greater than twice the right-hand side, the intended target uniquely wins nearest-target scoring. The proof sums the competing softmax mass and uses the triangle inequality. It applies to the last read iteration with its actual logits. The values may be full embeddings or just the coordinates the scorer reads. For fixed-length images, Euclidean distance and pixel MSE induce the same ordering. A classifier acting on the retrieved embedding has its own decision boundaries. [Lean read theorems](Dynamic/Read.lean) · [Tensor read](../../src/hopfieldpc/functional.py#L314)

For example, with 24 active slots and a logit advantage of 5, the competing slots together receive at most 13.42% of the read weight. If the winning slot stores the exact target, the read error is at most 0.1342 times the prototype radius. Rival targets farther than 0.269 times that radius are uniquely distinguishable from the intended target under this bound.

**Retention through intervening writes.** For the same cue and active slot identities, suppose every final logit differs from its initial logit by at most $h$ and every slot value moves by at most $d$ in norm. The theorem `retention_after_drift` uses the initial margin, radius and target error with the replacements $g-2h$, $R+2d$ and $e+d$. If the resulting bound is still below half the rival separation, the final read identifies the same target. A count such as “32 writes” alone gives no bound on $h$ or $d$. [Retention proof](Dynamic/Read.lean)

## What happens during a write

For an effective responsibility $r∈[0,1]$, positive prior uncertainty and positive observation noise, the Kalman gain $k$ lies strictly between zero and one. Holding the other quantities fixed, a larger responsibility gives a larger gain when the John exponent is positive. The Lean gain includes both the stabilizer inside the noise power and the one in the gain denominator. Clipping places the new uncertainty inside the configured ordered bounds. [Lean write theorems](Dynamic/Write.lean) · [Tensor gain and update](../../src/hopfieldpc/kalman.py#L172)

For one coordinate, write $x$ for the prototype, $y$ for the target, $v$ for the incoming velocity and $a=\gamma_{\rm mom}^{r}$. The implemented equations before the similarity penalty are $v'=av+(1-a)(y-x)$ and $x'=x+kv'$. From rest, the distance to $y$ is multiplied by $1-k(1-a)$. With momentum, the distance can increase. The checked counterexample sets $x=0$, $y=1$, $v=10$, $r=1$, momentum 0.9, unit prior and observation noise, John exponent 1, and both stabilizers to $10^{-8}$. The next coordinate is approximately 4.55. [Momentum implementation](../../src/hopfieldpc/momentum.py#L33) · [Counterexample](Dynamic/Write.lean)

For a repeated target and **fixed** $0<k<1$ and $0≤a<1$, the theorem `fixed_target_geometric` gives a rate $0≤ρ<1$ such that $E_n≤ρ^n E_0$, even with nonzero initial velocity. The energy is

$$
E=(x-y)^2+\left(\frac{k}{1-a}-k^2\right)v^2.
$$

The exact one-step drop is $k(1-a)(x-y)^2+k(1+a-k)v^2$. Coordinates share the scalar coefficients, so the estimate applies to each coordinate. A convergence theorem for the full adaptive loop would need hypotheses on the stream and on how responsibilities, gains and structural edits evolve. [Energy proofs](Dynamic/Write.lean) · [Sequential and minibatch paths](../../src/hopfieldpc/global_dynamic.py#L412)

## Counterexamples under arbitrary writes

Consider two claims quantified over **every** legal configuration and stream. The first says the stored prototype values approach a fixed limit as online writes continue. The second says each correctly recalled association stays correct after every later write, provided its cue keeps the same target. Here recall means the returned target coordinate is strictly closer to the intended target than to its rival. One stream falsifies both claims. Convergence of repeated reads with the bank frozen is a separate question.

**Construct the stream.** Use two-coordinate observations `(cue, target)`. Initialize with `(3/8, 0)` and `(5/8, 0)`. Write the old pair $A=(1/4,0)$ once, then repeat $B,A,B,A,\ldots$ with $B=(3/4,1)$. To recall $A$, query $(1/4,0)$ with the target coordinate masked to zero and compare the returned target coordinate with 0 and 1. The two cue coordinates are distinct and their assignments stay fixed. [Single-observation API](../../src/hopfieldpc/global_dynamic.py#L394)

**Derive the update from the implementation.** Set the minimum, initial and maximum slot counts to one. Set initial uncertainty and both uncertainty bounds to 1, process noise to $1/2$, observation noise to $63/64$, `eps_stab` to $1/8$, the John exponent to 1 and momentum to 0. Supply no task score. A single active slot has read and write weight 1 and no pairwise penalty. Its effective observation noise is $(63/64)/(1+1/8)=7/8$, giving gain $1/(1+7/8+1/8)=1/2$. The uncertainty update returns 1. If $x_n$ is its stored target coordinate, each `step_observation` therefore gives $x_{n+1}=(x_n+y_n)/2$. Immediately after the initial write of $A$, $x_0=0$. [Configuration](../../src/hopfieldpc/api.py#L107) · [Tensor write](../../src/hopfieldpc/global_dynamic.py#L462) · [Exact half-gain and singleton-read proofs](Dynamic/Counterexamples.lean)

| Subsequent writes | Most recent write | Output for the old cue | Nearest target |
|---:|---|---:|---|
| 0 | $A$ | $0$ | $0$ |
| 1 | $B$ | $1/2$ | tie |
| 2 | $A$ | $1/4$ | $0$ |
| 3 | $B$ | $5/8$ | $1$ |

At write 3 the old cue is strictly closer to the wrong target. For convergence, let $z_m=x_{2m}$. Each pair of writes gives $z_{m+1}=(z_m+1)/4$, so $x_{2m}=(1-4^{-m})/3$ tends to $1/3$. The odd terms $x_{2m+1}=(x_{2m}+1)/2$ tend to $2/3$. A convergent sequence has the same limit along both subsequences. One coordinate with two limits rules out a fixed limit for the prototype. [Lean proofs of forgetting and both limits](Dynamic/Counterexamples.lean)

**How far the convergence argument extends.** For an uninterrupted coordinate update with fixed momentum retention $a<1$ and possibly varying gains $k_n\geq\kappa>0$, Lean proves that $x_n\to L$ requires $y_n\to L$. Indeed, $|v_{n+1}|\leq |x_{n+1}-x_n|/\kappa$ forces velocity to zero, and the velocity equation gives $y_n=x_n+(v_{n+1}-a v_n)/(1-a)$. Thus alternating targets also preclude convergence in this regime with positive momentum and adaptive gain. Applying the theorem to a particular slot requires its two update equations to hold throughout. [Necessary condition](Dynamic/Counterexamples.lean)

**A recall limit at any slot count.** Fix the bank and its center $c$. Consider distinct queries $c+u$ and $c+2u$ with $\|u\|\geq\epsilon_{\rm norm}>0$. The default centered-cosine reader normalizes both to $u/\|u\|$. Their scores, weights and first read are identical. Every further deterministic read then starts from the same value. If the two cues have different targets, a decoder given only the read cannot strictly prefer the correct target for both. This applies at the Experiment 4 slot counts as well. Its relevance to a particular dataset depends on the cues presented to the reader. Experiment 9 uses cosine on the visible upper half, so the same reasoning there uses positive multiples of the visible half with center zero. [Direction and recall proofs](Dynamic/Counterexamples.lean) · [Default reader](../../src/hopfieldpc/functional.py#L314) · [Experiment 9 cue reader](../../experiment-id%209/recall.py#L106)

## What splitting and merging preserve

- **Spectral split.** The midpoint of the two children equals the weighted feature mean used to construct them. For automatic child uncertainty, let $S=\|\delta\|^2/\mathrm{dim}$, $P$ be parent uncertainty, and $F$ the effective child floor. With $P$ and $F$ at most the cap, the exact identity is $P_{\rm child}+S=\max(P,F+S)$. Conservation holds exactly when $F+S≤P$. [Lean structural theorems](Dynamic/Structure.lean) · [Child geometry](../../src/hopfieldpc/functional.py#L654) · [Variance clamp](../../src/hopfieldpc/kalman.py#L308)
- **Coalescence.** For combined support $s>ε$, the sum of the merge weights falls short of one by exactly $ε/(s+ε)$. The low-support fallback uses two halves and sums to one. An assertion that merges always preserve the exact weighted centroid would miss this stabilizer. The proofs concern the edits once selected. The data-dependent choice to prune, merge or split is outside these theorems. [Lean merge theorem](Dynamic/Structure.lean) · [Merge rule](../../src/hopfieldpc/global_dynamic.py#L789)

## Reproduce

From this directory, run the following commands. On a fresh checkout, the first command fetches precompiled mathlib dependencies.

```powershell
lake exe cache get
lake build
lake env lean -DwarningAsError=true Audit.lean
```

`lake build` succeeded. The audit covered all 29 public theorems and reported only `propext`, `Classical.choice` and `Quot.sound`. CPU float64 checks against the PyTorch routines reproduced the overshoot, energy identity, masked read, split midpoint, and both branches of the child variance budget. On the stream above, the public bank API reproduced the four table entries exactly and agreed with the formula through write 81 to within $2\times10^{-16}$. With 24 active slots, the two ray queries gave bit-identical outputs when evaluated separately with one or three read iterations. Batched evaluation differed by at most $1.12\times10^{-16}$ across the same checks. [Audit list](Audit.lean)
