# Hopfield GASS mathematics

In Experiment 11, **Hopfield GASS** is the memory behind the `HopfieldGASS` class. Euclidean distances determine coverage and replacement. During the Kalman update, each observation can supply evidence to its nearest prototype (default) or distribute that evidence across the bank (global soft writes). A read uses one modern Hopfield update to reconstruct a vector from the stored prototypes. [Memory implementation](../src/hopfieldpc/gass/associative.py) · [Shared Hopfield operations](../src/hopfieldpc/functional.py)

## 1. What a slot stores

Let $d$ be the vector dimension, $C$ the capacity (80 by default), and $K$ the number of occupied slots. The bank starts empty and $0\leq K\leq C$.

| Quantity | Shape | Meaning |
|---|---|---|
| $p_j$ | Vector in $\mathbb R^d$ | The pattern stored in slot $j$ |
| $P_j$ | Nonnegative scalar | Posterior variance used to update this prototype |
| $Q_j$ | Nonnegative scalar | Estimated process variance from recent movement of this prototype |
| $R_j$ | Scalar calculated for the current batch | Mean squared residual per coordinate of observations assigned to the slot |

Only $p_j$, $P_j$, and $Q_j$ persist per slot. A write accepts finite vectors of the same dimension. A read requires at least one occupied slot.

## 2. How the bank changes size

| Operation | Implemented behavior | Change in $K$ |
|---|---|---:|
| Enroll or spawn | While space is available, append each exactly distinct incoming vector in presentation order. An exact duplicate skips enrollment. | $+1$ per new vector |
| Replace | At capacity and with at least two slots, try at most one swap per write batch. | $0$ |
| Move a prototype | Update a slot toward the observations assigned to it. | $0$ |
| Standalone pruning, merging, or splitting | The implementation has no such operations. | — |

A new slot starts at $(p_j,P_j,Q_j)=(x,0,0)$. Near-duplicates can occupy separate slots because enrollment uses exact equality. If the bank fills partway through a batch, the remaining rows go through the full-bank write below. If capacity is one, subsequent observations can still move that single prototype. The occupied slot count is nondecreasing. [Enrollment and full-bank writes](../src/hopfieldpc/gass/associative.py)

## 3. When a full bank replaces a prototype

Let $M=(p_1,\ldots,p_K)$ be the current prototypes and $B=(x_1,\ldots,x_b)$ the observations to process. For a candidate bank $S$, define squared distance to its nearest prototype by

$$
D(x,S)=\min_{v\in S}\|x-v\|_2^2.
$$

The replacement objective measures coverage of the batch **and** of the old prototypes. Each old prototype contributes once, regardless of how many past observations it represents.

$$
J(S\mid B,M)=\sum_{i=1}^{b}D(x_i,S)+\sum_{j=1}^{K}D(p_j,S).
$$

**Nominate a new pattern.** For observation $x_i$, let $a_i$ be its nearest slot and $e_i^{(1)},e_i^{(2)}$ its smallest and second-smallest squared distances. The candidate is the worst represented observation,

$$
z=x_{i^\star},\qquad i^\star=\arg\max_i e_i^{(1)}.
$$

If every nearest distance is zero, the bank skips replacement.

**Nominate a slot to evict.** If slot $j$ disappears, its assigned observations fall back to their second choices. Its own stored vector also loses coverage. Its deletion cost is

$$
L_j=\min_{\ell\ne j}\|p_j-p_\ell\|_2^2
    +\sum_{i:\,a_i=j}\big(e_i^{(2)}-e_i^{(1)}\big),
\qquad j^\star=\arg\min_j L_j.
$$

**Test the proposed swap.** Let $M'$ be $M$ with slot $j^\star$ replaced by $z$. Accept precisely when

$$
J(M'\mid B,M)<J(M\mid B,M).
$$

A tie keeps the old slot. An accepted swap resets that slot's $P_j,Q_j$ to zero, then assignments are recalculated. Only this nominated swap is tested. The strict decrease applies to the swap on this batch and these old centers. Future batches have different objectives, and the subsequent movement step has its own update rule.

## 4. How the Kalman write moves a prototype

Use the prototypes after the replacement decision. In the default hard mode, $r_{ij}$ is one for the nearest slot chosen for observation $x_i$ and zero elsewhere. With global soft writes, let $c=K^{-1}\sum_j p_j$ and $u(v)=v/\max(\lVert v\rVert_2,10^{-8})$. Experiment 11 uses the repository's centered-cosine write rule and automatic inverse temperature

$$
\beta_w=1.5\sqrt d+\log(\max(K,2)),\qquad
r_{ij}=\frac{\exp(\beta_w\,u(x_i-c)^\top u(p_j-c))}
{\sum_{\ell=1}^K\exp(\beta_w\,u(x_i-c)^\top u(p_\ell-c))}.
$$

Each observation supplies one unit of evidence, $\sum_j r_{ij}=1$. Set $n_j=\sum_i r_{ij}$. This is a count for hard writes and can be fractional, including below one, for soft writes. For $n_j>0$, compute

$$
\bar x_j=\frac1{n_j}\sum_i r_{ij}x_i,\qquad
\delta_j=\bar x_j-p_j,\qquad
R_j=\frac1{n_j d}\sum_i r_{ij}\|x_i-p_j\|_2^2.
$$

$\delta_j$ is the average direction and distance to move. $R_j$ measures disagreement with the **current prototype**. It can include variation within the cluster, movement of the source, and observation noise. The calculation needs no externally supplied noise level. Slots with $n_j=0$ or $R_j=0$ keep their state in this step.

For an active slot, the predicted uncertainty and scalar gain are

$$
P_j^-=
\begin{cases}
P_j+Q_j,&P_j+Q_j>0,\\
R_j,&P_j+Q_j=0,
\end{cases}
\qquad
G_j=\frac{P_j^-}{P_j^-+R_j/n_j}.
$$

The second case lets a freshly enrolled slot move on its first nonzero residual. $R_j/n_j$ is the effective variance assigned to the batch mean. The resulting displacement $m_j$ sets the new center and contributes to its process variance.

$$
\begin{aligned}
m_j &= G_j\delta_j,\\
p_j^{\mathrm{new}} &= p_j+m_j,\\
P_j^{\mathrm{new}} &= G_j R_j/n_j=(1-G_j)P_j^-,\\
Q_j^{\mathrm{new}} &=0.9Q_j+0.1\,\|m_j\|_2^2/d.
\end{aligned}
$$

For fixed assignments and positive variances, the updated center minimizes the quadratic below over $v$.

$$
\frac{\|v-p_j\|_2^2}{2P_j^-}
+\frac{n_j\|v-\bar x_j\|_2^2}{2R_j}.
$$

This explains the gain. Greater prior uncertainty allows a larger move. More observations increase the pull of their mean for the same $R_j$. The update of $Q_j$ is an exponential average of **actual squared center movement**. It estimates tracking speed using only the vector stream.

For example, take fresh scalar centers $-1$ and $1$ and write $x=0$. The replacement rule keeps both slots. A soft write gives each slot $n_j=1/2$, $R_j=1$ and $G_j=1/3$. Both move toward the observation, ending at $-2/3$ and $2/3$. A hard write moves just the selected slot halfway toward zero.

### Worked hard write with replacement

Suppose $d=1$, $C=3$, the old centers are $(0,1,10)$, and the incoming batch is $(1,10,20,21)$. The worst represented observation is $21$. The slot holding $0$ has no assigned observations and costs just $1$ to delete because center $1$ is nearby.

Before the swap, the batch contributes $0+0+100+121=221$ and the old centers contribute zero. Replacing $0$ with $21$ leaves a batch cost of $1$ from observation $20$, plus an old-center cost of $1$ from the evicted zero. **The objective drops from 221 to 2**, so the swap is accepted.

The new center at $21$ now receives observations $20$ and $21$. Thus $n=2$, $\delta=-1/2$, $R=1/2$, and the reset gives $P^-=1/2$. The gain is $2/3$, so the center moves to $21-1/3$, its new $P$ is $1/6$, and its new $Q$ is $1/90$. All three slots remain occupied.

## 5. How a cue retrieves a vector

**Build addresses.** Compute the common center $c$ and scale $s$ from the occupied prototypes.

$$
c=\frac1K\sum_{j=1}^{K}p_j,\qquad
s=\sqrt{\frac1K\sum_{j=1}^{K}\|p_j-c\|_2^2}.
$$

Use $s=1$ if the computed spread is zero. Let $[x-c,s]$ mean appending the scalar $s$ as one extra coordinate. The unit address of $x$ is

$$
a(x)=\frac{[x-c,s]}{\sqrt{\|x-c\|_2^2+s^2}}.
$$

Two centered vectors pointing in the same direction can have different lengths. Appending the shared coordinate lets their normalized addresses distinguish those lengths. Each key $a(p_j)$ is derived from its stored vector whenever the bank is read.

**Set the inverse temperature.** For $K>1$, the smallest cosine gap between distinct slots sets the inverse temperature.

$$
g=\min_{j\ne\ell}\big(1-a(p_j)^\top a(p_\ell)\big),\qquad
\beta=\frac{\log((K-1)/10^{-4})}{\max(g,\epsilon_{64})},
$$

where $\epsilon_{64}$ is float64 machine epsilon. For $K=1$ the implementation sets $\beta=1$, and the sole prototype receives weight one for every cue.

**Read the values.** The similarity $u_j$ of cue $q$ to slot $j$ determines its softmax weight $w_j$ in the recovered vector.

$$
u_j=a(q)^\top a(p_j),\qquad
w_j(q)=\frac{\exp(\beta u_j)}{\sum_{\ell=1}^{K}\exp(\beta u_\ell)},\qquad
\boxed{\hat x(q)=\sum_{j=1}^{K}w_j(q)p_j.}
$$

This is one static Hopfield update. The weights sum to one, so the output lies in the convex hull of the stored prototypes. The cue determines the weights and every output coordinate comes from stored values. The read treats zero as an ordinary numeric value. End-of-epoch fitting, damage masks, and labels play no role in this read. [Shared softmax implementation](../src/hopfieldpc/functional.py) · [Numerical comparison with the official JKU layer](../tests/test_hopfield_gass.py)

### Why an enrolled pattern is easy to recall

At $q=p_t$, the correct address has similarity one, and each competitor's similarity is at most $1-g$. For distinct addresses in exact arithmetic and with the numerical floor inactive,

$$
\frac{\sum_{j\ne t}w_j}{w_t}\le (K-1)e^{-\beta g}=10^{-4},
\qquad
w_t\ge\frac{1}{1+10^{-4}}.
$$

This bounds the weight on an **exact current prototype**. For a damaged cue the relevant quantity is its remaining margin, $u_t-\max_{j\ne t}u_j$. A negative margin means a different prototype receives more weight. A previously enrolled vector can also have moved or been replaced.

### Worked read with an erased coordinate

Store $p_1=(1,1)$ and $p_2=(-1,-1)$. Then $c=(0,0)$, $s=\sqrt2$, $g=1$, and $\beta=\log(10^4)$. Give the reader $q=(1,0)$. The address similarities are $3/(2\sqrt3)$ and $1/(2\sqrt3)$, so

$$
w_1=\frac{1}{1+\exp(-\beta/\sqrt3)}\approx0.99512,\qquad
\hat x(q)\approx(0.99024,0.99024).
$$

The surviving first coordinate selects a pattern with a positive second coordinate. If the cue is instead $(0,0)$, the two similarities are tied. Each pattern receives half the weight, giving $(0,0)$. An identical cue from two different originals cannot identify which original supplied it.

## 6. Where this fits in the MNIST autoencoder UI

Let $E_\theta$ be the encoder and $D_\phi$ the decoder. For training image $I$, the UI computes $h=E_\theta(I)$ and calls `memory.write` on $\operatorname{stopgrad}(h)$ before the optimizer step. Backpropagation trains the autoencoder using the direct pixel reconstruction loss $\operatorname{MSE}(D_\phi(h),I)$. The bank starts receiving detached vectors in the first minibatch.

For a damaged image $\tilde I$, the **Hopfield GASS** row displays

$$
D_\phi\!\left(\hat x\!\left(E_\theta(\tilde I)\right)\right).
$$

The same memory equations apply directly to numeric vectors without an encoder or decoder. Whether recovery succeeds depends on which prototypes are still present and whether the surviving cue distinguishes them. [UI training and reconstruction](reconstruction_comparison.py) · [Standalone vector experiment](standalone_pixel_recall.py)
