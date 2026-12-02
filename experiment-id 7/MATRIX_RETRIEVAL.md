# How matrix retrieval works in Experiment 7

When a noisy image activates several memory slots, GASS needs to decide how much to retrieve from each one. **Learned routing** learns how to interpret the pattern of matches across slots. **Learned keys** learns which queries activate each slot by differentiating through a matrix fit. Both return a weighted blend of the same stored values. The difference lies in how they obtain the weights.

## From image to memory read

| Symbol | Shape | Meaning |
|---|---|---|
| $Q$ | $B \times d$ | Query features for a batch of $B$ input images |
| $K$ | $N \times d$ | One key for each of the $N$ active slots |
| $V$ | $N \times d_v$ | The value retrieved from each slot |
| $\pi$ | $N$ | Positive slot prior masses that sum to one |
| $A$ | $B \times N$ | One row of retrieval weights per query |
| $H=AV$ | $B \times d_v$ | Retrieved features |

At the decoder output, $d=d_v=784$. The network turns a noisy input into 784 **logits**, the reader produces $H$, and the displayed image is $\operatorname{sigmoid}(H)$ reshaped to $28\times28$. Blending happens before the sigmoid. At the encoder bottleneck, the default feature dimension is 64. The decoder turns the retrieved latent vector back into image logits. [Readout placement](<../experiment-id 6/marc_mnist/model.py>)

For a convex read, each row $a$ of $A$ belongs to the probability simplex, meaning every weight is nonnegative and the weights sum to one. This restricts $h=aV$ to the convex hull of the stored values. The local affine reader allows signed weights, and the residual reader has a direct path from the query to its output.

## How Dice scores a query

For one query $q$, let $p=\sigma(q)$ and $z_j=\sigma(k_j)$, where $\sigma$ is the elementwise sigmoid. The match to slot $j$ is

$$
s_j(q)=\frac{2p^\top z_j}{\lVert p\rVert^2+\lVert z_j\rVert^2+10^{-8}}.
$$

The implementation clips the score to $[0,1]$ and gives two empty masks a score of one. In the baseline, $a_0=\operatorname{softmax}(80s+\log\pi)$ across slots. The inverse temperature 80 sharpens small score differences. The prior favors a higher-mass slot when scores are equal. Both learned readers start from this rule. [Dice implementation](warmup_readers.py) and [score convention](<../experiment-id 5/gass/geometry.py>)

## Learned routing matrix

The fitted parameters are a matrix $W\in\mathbb R^{N\times N}$ and a bias $b\in\mathbb R^N$. Across noisy training queries, compute the mean $\mu_j$ and population standard deviation $u_j$ of each slot's Dice score. For one query, using row vectors,

$$
x_j=\frac{s_j-\mu_j}{\max(u_j,10^{-5})},\qquad
a=\operatorname{softmax}(80s+\log\pi+xW+b),\qquad h=aV.
$$

Entry $W_{ij}$ tells the reader how an unusually strong match to key $i$ should change the weight logit for slot $j$. For example, a query can strongly match two similar handwriting patterns. The router can use the combination of scores to favor the value that reconstructs the clean target more accurately. It learns this association from noisy/clean pairs without digit labels.

Training initializes $W$ and $b$ to zero, so the first read reproduces Dice at β = 80. AdamW fits them for 20 epochs with learning rate 0.003, weight decay 0.01, and minibatches of up to 512. The key vectors, values, priors, and training-score normalization statistics are fixed during optimization. With 25 slots, this head learns **650 parameters**. At inference, the correction takes one score-vector–matrix product followed by a softmax and a value blend. [LearnedRoutingMatrix implementation](warmup_readers.py)

## Matrix with learned keys

This reader starts with a trainable copy $K'$ of the bank's keys. A forward pass computes the query-to-key scores $s$ and a key-to-key **Gram matrix** $G$, where $G_{ij}=\operatorname{Dice}(k'_i,k'_j)$. An off-diagonal entry measures how similar two candidate keys are to each other. This lets the fit account for redundancy when two keys both match the query.

**The inner problem chooses the weights for one query.** Write $a$, $s$, and the Dice anchor $a_0$ as column vectors here. The objective is

$$
\min_{a\in\Delta_N}
\frac12 a^\top G a-s^\top a+\frac{\lambda}{2}\lVert a-a_0\rVert^2,
\qquad a_0=\operatorname{softmax}(80s+\log\pi).
$$

The first two terms measure squared query-fit error in the Dice feature space, up to a query-only constant. The last term charges for moving away from that query's Dice weights. The learned-key profile uses $\lambda=1$ and **eight accelerated projected-gradient iterations**. It starts at $a_0$. At iteration $t$, it evaluates $Gy-s+\lambda(y-a_0)$ at the extrapolated weights $y$, takes a step of size $1/(N+\lambda)$, then projects onto the simplex. Projection chooses a threshold $\theta$ so the entries $\max(0,u_j-\theta)$ of the projected trial vector sum to one. The next extrapolation adds $t/(t+3)$ times the change between successive projected vectors, starting at $t=0$. The eighth projected vector gives $h=V^\top a$. All eight iterations use the **same input query**.

**The outer problem teaches the keys which values to retrieve.** Backpropagation follows the reconstruction loss through the value blend, the eight iterations, the Dice anchor, and the query–key and key–key scores into $K'$. Adam updates the key logits for 20 epochs with learning rate 0.01 and minibatches of up to 512. Each update clips the keys to the configured bounds, normally ±16. At inference the learned keys and their Gram matrix can be cached. With 25 decoder-output slots, this profile learns **19,600 key coordinates**. The matched experimental control uses the same eight steps, penalty, and step size at the original keys. [Implementation in DiceAnchoredReadout and fit_matrix_keys](warmup_readers.py)

### What both learned readers optimize

At decoder-output placement, let $v^*$ be the frozen network's logits for the clean version of a training image and $h$ the memory output for its noisy version. Training minimizes mean binary cross-entropy with logits, using the **soft target** $p^*=\sigma(v^*)$. Its gradient with respect to each output logit is proportional to $\sigma(h)-p^*$. Subtracting the target entropy gives the reported Bernoulli retrieval KL and leaves the training gradient unchanged. **Pixel MSE** instead compares $\sigma(h)$ with the original image. At bottleneck placement the UI fits the head on clean/noisy latent features and subsequently decodes the result. [Training and scoring](evaluate_warmup.py) and [UI fitting](matrix_ui_model.py)

## The other matrix readers

**Raw-logit and sigmoid matrix.** Let $F$ contain the key coordinates being fitted and $x$ the query in those same coordinates. The raw version uses bounded logits. The sigmoid version applies sigmoid to the keys and query. For feature dimension $d_f$, the reader solves

$$
\min_{a\in\Delta_N}
\frac{\lVert F^\top a-x\rVert^2}{2d_f}
+\frac{\tau}{2}\sum_{j=1}^N\frac{a_j^2}{\pi_j}.
$$

The prior penalty has its minimum at $a=\pi$. Increasing $\tau$ pulls weights toward that distribution. The solver subtracts the same prior-weighted center from keys and query, which preserves the fit because $\sum_j a_j=1$. It caches the centered Gram matrix, starts at $\pi$, and uses accelerated gradient steps with simplex projection weighted by $1/\pi_j$. Positive $\tau$ and positive priors give a unique exact minimizer. The implementation returns a finite-iteration approximation. Its optional Frank–Wolfe gap $a^\top g-\min_j g_j$, for objective gradient $g$, bounds the remaining objective error for a feasible code. [Solver and gap](../src/hopfieldpc/gass/matrix.py)

For a small example, take scalar keys 0 and 1, query 0.8, equal priors, and $\tau=0.05$. If $t$ is the second slot's weight, minimizing the objective gives $t=(0.8+2\tau)/(1+4\tau)=0.75$. The fitted query is 0.75. If the associated **values** are −2 and +2, the retrieved logit is $0.25(-2)+0.75(2)=1$, giving a displayed probability of about 0.731. This illustrates why fitting the query and retrieving the target are distinct steps.

| UI variant | Calculation |
|---|---|
| **Dice-kernel matrix** | Builds a finite feature map from the symmetric Dice Gram eigendecomposition, retaining eigenvalues greater than $10^{-7}$ times the largest. Fits the prior-weighted simplex objective above in that space. |
| **Dice-anchored matrix** | Uses the query-dependent anchor objective from the learned-key section with the original keys. The ordinary reader sets its step denominator to $\lambda_{\max}(G)+\lambda$. The learned-key profile and its matched control use the common upper bound $N+\lambda$. |
| **Local affine matrix** | Selects the top $k$ Dice matches. For the local slots, forms $C_{ij}=G_{ij}-s_i-s_j+1$, solves $(C+\rho I)w=\mathbf1$, then divides $w$ by its sum. Negative coefficients allow extrapolation. The resulting feature vector is clipped to the bank's bounds. |
| **Residual ridge, GASS or random landmarks** | Standardizes query-to-landmark Dice scores $x$ and fits ridge regression to the training residual $\sigma(v^*)-\sigma(q)$. It predicts $\sigma(q)+b+xW$, clips to $[10^{-6},1-10^{-6}]$, and returns the logit. The random control uses clean training landmarks and matches the GASS landmark count. |

The raw, sigmoid, kernel, anchored, routing, and learned-key readers all blend the original stored **values**. The residual head uses landmark matches to correct the direct prediction. Its accuracy therefore measures a different capability. [Reader implementations](warmup_readers.py)

## When the UI fits a reader

With the default warm-up, epoch 1 trains the autoencoder and initializes the bank from the training reference window. At each epoch boundary, after the bank's structural update, the UI snapshots active keys, priors, and values and encodes clean and Gaussian-corrupted reference images (σ = 0.30) with the current network. Random initialization also supplies an epoch-0 snapshot. Each selected matrix head is built on first use and cached for that snapshot. A new snapshot starts a fresh cache. Switching back to similarity retrieval uses the live bank's configured read score. GASS writes, structural acceptance, and MARC checks also use that configured similarity reader. [Snapshot lifecycle](matrix_ui_model.py) and [UI controls](README.md)

The offline benchmark froze the bank after 20 epochs and fitted learned heads on **55,000 noisy/clean pairs**. The default UI window holds **256 pairs**. At batch size 512, that gives the UI learned head one optimizer update per fitting epoch, versus 108 in the full benchmark. This difference matters when interpreting a live preview.

On the full noisy MNIST test, the learned routing matrix reached mean retrieval KL **0.19891** at **0.99 ms** per batch of 128 pre-encoded GPU queries. Learned keys reached **0.18574** at **6.79 ms**. A diagnostic allowed to see the clean targets placed the best achievable mean KL for convex blends of these banks near **0.1745**. That floor quantifies how much improvement was still possible by changing only retrieval weights. [Per-seed results, timings, and uncertainty intervals](FULL_WARMUP_RESULTS.md)
