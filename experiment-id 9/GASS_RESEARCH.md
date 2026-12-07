# Improving GASS under a stream of new associations

**Use vacant slots to capture new pairs immediately, then develop a separate rule for consolidating associations worth keeping.** The first part worked in two groups of paired episodes with the existing 24-slot budget. In the confirmation group it raised final recall of practiced cues from 6.67% to 26.04% and final recall of incoming cues from 2.21% to 32.81% at β = 80. The successful prototype keeps exact recent pairs in a small FIFO beside the practiced GASS prototypes. Learning a lasting association from a pair before its FIFO slot is reused remains the next research problem. [Confirmation measurements](results/gass_reserve_confirmation.json)

## What needs to improve

GASS has two problems on the grayscale association task. At β = 80, it identified **24.85%** of the old targets immediately after 20 epochs. After 32 unrelated writes it identified **9.08%**. Improving retention alone leaves the first number as a poor starting point. In a separate 12-episode diagnostic, restoring the original keys and slot weights after the stream recovered 116 of 576 identifications, compared with 53 after normal writes and 54 when only the original image values were restored. This points to cue-to-slot matching as the first intervention to test. [Full benchmark](RESULTS.md#retention-after-training) · [Component restoration experiment](RESULTS.md#why-gass-lost-old-associations-during-new-writes)

## Prospective write interventions

The pilot uses seeds 9012–9023 from the original benchmark. These episodes follow the 12 used to diagnose the failure and draw from the same image pool. Each GASS variant starts from the identical 20-epoch state within its branch and sees the same 32 single-pair writes. The exact FIFO control starts from the 24 presented pairs. Settings are fixed across seeds. Every bank has at most 24 slots. Temperature-dependent writes use β = 20. β = 80 is a second read-only probe.

| Intervention | What changes during the 32 writes |
|---|---|
| Ordinary GASS | Runs native online updates to values, keys and slot weights. |
| Slower key and weight updates | Multiplies the starting step sizes for keys and mixture weights by 0.1. Native backtracking still chooses the accepted step. The value update is unchanged. |
| Four reference pairs, native MARC | Requires the mean retrieval loss on four old training pairs to stay level or improve when accepting protected updates. Uses the existing zero-margin reference guard. |
| Four reference cues, routing veto | Saves four old cues and their epoch-20 slot probabilities. Proposes a full native write and accepts it if the mean total variation distance from those original probabilities is at most 0.10. A rejection discards the entire proposed bank update. |
| Fixed routing, native values | Keeps the epoch-20 keys and mixture weights fixed during the stream. Native value, variance and uncertainty updates continue. |
| Fixed routing, recursive least squares | Keeps the same fixed addresses and fits only the values with the covariance-aware residual update described below. |
| Frozen GASS | Probes the trained bank throughout. This controls for apparent retention from skipping every new write. |
| Frozen GASS with a FIFO in its unused slots | Copies new pairs into inactive rows in a ring. During a read, a reserve key with cosine similarity ≥ 0.97 returns its paired bottom. Otherwise the usual trained GASS reader answers. Both the old bank and the reserve fit inside the original 24 rows. |
| Hard nearest cue, full FIFO | Gives all 24 rows to exact pairs and retrieves the nearest key. This control measures how much the hybrid gains from keeping practiced prototypes and how much new capacity it gives up. |

The four reference positions are sampled once per seed from the first 22 training pairs, independently of performance. Both branches use the same positions. The primary old-cue comparison excludes all four. Each top-1 response is scored against **all 56 candidate bottoms**, including old and new targets. Future candidate bottoms are visible only to the scorer. An immediate new hit is measured just after writing that pair. The final new score probes every new pair again at the end of the stream, so its delay ranges from 0 to 31 writes. [Runner](gass_write_pilot.py) · [Per-episode measurements](results/gass_write_pilot.json)

### What happened when we protected the practiced bank

All entries are top-1 percentages at β = 80 against the same 56 candidates. The old column scores 480 queries outside the four reference positions. Each new column scores 768 queries. Uniform guessing would give 1.79%.

| Write strategy | Old, after 32 writes | New, immediately after its write | New, at end of stream |
|---|---:|---:|---:|
| Ordinary GASS | 5.63% | 21.09% | 3.78% |
| Slower key and weight updates | 4.38% | 19.27% | 2.34% |
| Four reference pairs, native MARC | 12.92% | 4.17% | 1.43% |
| Four reference cues, routing veto | 21.88% | 1.30% | 0.91% |
| Fixed routing, native values | 16.67% | 4.69% | 2.21% |
| Fixed routing, recursive least squares | 23.33% | 1.04% | 1.43% |
| Frozen GASS | 26.88% | 0.65% | 0.65% |
| Frozen GASS with a FIFO in its vacant slots | 26.88% | 100.00% | 34.51% |
| Hard nearest cue, full FIFO | 0.00% | 100.00% | 75.00% |

The hybrid used 6–15 vacant rows per branch, averaging 10.83. Its 34.51% end-of-stream recall is close to the fraction of the 32 new pairs that still fit in that reserve. Immediate 100% uses the identical cue just written. The full FIFO can hold the last 24 of 32 exactly. These results establish the value of assigning separate storage to a new association. They leave consolidation of evicted pairs into the GASS prototypes unresolved.

At β = 80, the zero-margin reference guard improved recall on old cues outside its reference set in 10 of 12 paired episodes. Its accuracy on the four protected positions was 53.13%, compared with 12.92% on the other old cues. It also reduced immediate new recall in all 12 episodes. Guarding the slot probabilities rejected 594 of 768 proposed writes. The effect was already visible at the training read setting. At β = 20, the routing veto raised final old accuracy from 1.88% to 19.58% and reduced immediate new accuracy from 25.91% to 4.43%. Simply lowering both routing step sizes tenfold showed no consistent benefit.

The native guard stores four old pairs, 64 KiB of float32 data. The routing veto needs four old cue vectors (32 KiB) plus at most 384 bytes of float32 routing probabilities. Both storage figures exclude temporary workspaces. The reserve uses existing inactive key and value rows plus slot indices and a write pointer. Keeping these budgets explicit matters when comparing a replay buffer with a prototype-only bank. Experiment 6 also found a cost to protecting retrieval on a different task, noisy MNIST, where the protected window contained the current observations. [Experiment 6 results](<../experiment-id 6/RESULTS.md>) · [Native reference protection](../src/hopfieldpc/gass/bank.py#L327)

### Confirmation on 12 different episode seeds

Seeds 9024–9035 repeat the ordinary, frozen, hybrid and full-FIFO conditions with the same threshold. No settings were tuned on these seeds. At β = 80 the hybrid improved final old and final new recall over ordinary GASS in **all 12 paired episodes**. Its practiced bank averaged 13.58 active rows, leaving 10.42 for new pairs. The two seed groups share the dataset. These are repeated episodes of this task, and the uncertainty across image domains is still open. [Confirmation measurements](results/gass_reserve_confirmation.json)

| Strategy, β = 80 | Old cues, end of stream | New cues, end of stream | New cues, end of stream with extra mask |
|---|---:|---:|---:|
| Ordinary GASS | 6.67% | 2.21% | 2.60% |
| Frozen GASS | 26.25% | 0.39% | 0.13% |
| GASS with vacant-slot FIFO, whole-cue cosine | 26.04% | 32.81% | 0.52% |
| Same hybrid, cosine on known visible pixels | 26.04% | 32.81% | 32.68% |
| Full FIFO, hard nearest on the whole cue | 0.00% | 75.00% | 50.78% |
| Full FIFO, hard nearest on known visible pixels | 0.00% | 75.00% | 75.00% |

The extra mask covers a known rectangle in the original top half. With whole-cue cosine, zeroing that rectangle can push even the correct reserve key below the 0.97 gate. The visible-pixel comparison omits those coordinates from both query and stored key. It changes only the exact-exemplar lookup. The slow GASS fallback sees the same masked input. This lifted masked new hits from **4 to 251 of 768**, while masked old hits outside the reference set went from **84 to 82 of 480**. The full-FIFO control receives the same mask information. Unknown occlusions, noise and natural viewpoint changes need separate tests. [Mask comparison code](gass_write_pilot.py)

## Designs worth testing next

### Give a novel association a distinct address

In the interference diagnostic, branches used 10–17 of the available 24 slots after training. The ordinary stream writer updates existing slots. Structural birth runs at epoch boundaries, and its default candidate pools at least two high-loss observations. Two unrelated image bottoms can therefore contribute to one proposed value. A one-write association may need an address before the next epoch. [Native birth rule](../src/hopfieldpc/gass/reference.py#L353) · [Experiment 9 stream](train_recall.py#L118) · [Diagnostic slot counts](results/gass_interference.json)

Test a single-pair birth into an unused slot when the best existing key matches weakly **and** the incoming target is reconstructed poorly. Initialize the key from the cue and the value from its paired bottom. Give the slot a probation period and promote it only if it is used again or helps recall under cue corruption. If an almost identical cue arrives with a conflicting target, test explicit reassociation or a context cue. Creating two identical addresses leaves recall ambiguous. At capacity, evaluate a replacement on old as well as incoming cues. Keep the total at 24 and compare with exact FIFO and hard nearest cue at the same budget.

For consolidation, use plain FIFO eviction as the baseline. Compare giving the oldest pair one ordinary prototype update before eviction with practicing it alongside a small set of old pairs whose retrieval margin the proposal threatens. A decisive test probes that cue **after its exact slot has been overwritten**. Count it as successfully consolidated only if the slow bank still retrieves its target, and report how many previously correct old targets the transfer cost. This isolates the benefit a prototype learner could add beyond the tested FIFO hybrid.

Kaiser and colleagues demonstrated rapid one-shot learning with an explicit key–value memory. Bricken and colleagues demonstrated a continual learner with sparse activation. Leutgeb and colleagues observed separation of similar experiences in hippocampal recordings. These motivate testing distinct addresses and sparse writes in GASS. The birth criterion and probation policy above are engineering hypotheses. [Learning to Remember Rare Events](https://arxiv.org/abs/1703.03129) · [Sparse Distributed Memory is a Continual Learner](https://arxiv.org/abs/2303.11934) · [Hippocampal pattern separation](https://pubmed.ncbi.nlm.nih.gov/17303747/)

### Protect the old decisions most exposed to a write

Average reconstruction loss across four references can hide damage to an individual cue. Protecting every old slot assignment can also preserve a wrong answer. For an old cue that previously retrieved correctly, measure its **margin** as the MSE to the closest competing bottom minus the MSE to the intended bottom. A positive margin means the intended target still wins. With the same four-pair budget, test replacing redundant anchors with small-margin cues from distinct winning slots. Retain a competing target or a compressed representation for each protected comparison and charge it to the memory budget. Check old cues outside that set for the actual benefit.

For each proposed write, first try reducing only the key or mixture-weight step that causes the margin violation, then recheck the native objective. That can leave an acceptable value update available. Gradient Episodic Memory constrains updates using remembered examples, functional regularisation preserves behavior at selected inputs, and maximally interfered retrieval chooses examples predicted to suffer most. The GASS-specific hypothesis is that a **cue identification margin** is a better protection target for this benchmark than mean pixel loss or the full vector of slot probabilities. [Gradient Episodic Memory](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html) · [Functional regularisation](https://arxiv.org/abs/1901.11356) · [Maximally interfered retrieval](https://arxiv.org/abs/1908.04742)

### Measure the mismatch between writing and reading

GASS reads using cue similarity and a slot prior. Its value-aware write also scores the squared distance between the target and each stored bottom, summed over 2,048 pixels and divided by twice the observation variance. A slot can fit a target well and still be hard to find from its cue. Before changing this term, measure how often the read and write distributions choose different slots, their entropy, and the spread of the cue and value contributions across slots. Run this at acquisition as well as after interference. The restoration diagnostic identifies readout drift but leaves this possible cause open. [Score and objective](../src/hopfieldpc/gass/bank.py#L80)

Test a calibrated coefficient on target evidence alongside a centered-cosine cue representation estimated solely from training images. Vary them independently. Check masked-cue recall, initial acquisition and later retention. Altering the likelihood term changes the meaning of the fitted variance and the objective used for accepting updates, so apply a consistent objective to fitting and acceptance. A quick control is to measure whether centered cosine improves the correct-key margin in an exact-pair store before changing GASS at all.

### Use the overlap between addresses to control value updates

For fixed routing, let `a` be the vector of read probabilities and `V` the matrix of slot values. GASS returns `aᵀV`. Updating values in a direction used by many old cues can change all of their outputs. The pilot initializes `P = (I + AᵀA)⁻¹` using the 24 old routing rows once at the training boundary. For each new pair it computes `g = Pa / (1 + aᵀPa)`, adds `g(y − aᵀV)ᵀ` to the values, and updates `P ← P − g(aᵀP)`. An old cue with address `b` experiences an output change proportional to `bᵀg` before value clipping. This gives a direct measure of overlap. Recursive least squares has been used to train neural readouts, and fast-weight studies have shown how a residual update can correct a key–value mapping. [Sussillo and Abbott](https://pmc.ncbi.nlm.nih.gov/articles/PMC2756108/) · [Schlag, Irie and Schmidhuber](https://proceedings.mlr.press/v139/schlag21a.html)

The sufficient statistic costs at most 4.5 KiB at 24 slots in float64. It assumes the addresses keep their meaning. A moving-key version would need to rebuild or transport that statistic after substantial key changes or structural edits. With a fixed layout the matrix of all recalled images has rank at most the number of active slots. Correct top-1 identification can still occur with approximate images. Measure both identification and pixel error before spending computation on a more elaborate value optimizer. [Implemented residual update](gass_write_pilot.py) · [Native readout](../src/hopfieldpc/functional.py#L55)

## How to decide whether to change GASS

Use a separate validation stream to select novelty thresholds, reserve size and read settings. Lock the choices before a larger, paired run on fresh episode seeds. Also try a different image pool. Keep 24 total slots and disclose the bytes retained outside those slots, the number of old observations revisited, and write latency. Report immediate new recall, new recall after fixed lags, retention of initially correct old cues, strict swaps, image reconstruction error, and masked-cue recall against a common candidate set. Report paired differences by episode since the two branches share images.

The pilot supplies a boundary between 20 epochs of practice and a stream of new associations. A deployable version should also work when old and new cues arrive interleaved and the bank has to decide for itself which memories are established. Include repeated cues, intentional reassignment, and cases in which all 24 slots are occupied. A comparison with a no-write bank detects suppressed learning. A comparison with a full FIFO detects gains supplied by exact storage. A complementary-learning-systems account motivates testing a fast store plus slower updates from interleaved experience. Whether consolidation helps GASS beyond the simple hybrid is an experimental question. [McClelland, McNaughton and O’Reilly](https://pubmed.ncbi.nlm.nih.gov/7624455/)

Reproduce from the repository root with the Experiment 9 environment and prepared grayscale dataset.

```powershell
python "experiment-id 9/gass_write_pilot.py" --workers 4
python "experiment-id 9/gass_write_pilot.py" --confirmation --workers 3
```
