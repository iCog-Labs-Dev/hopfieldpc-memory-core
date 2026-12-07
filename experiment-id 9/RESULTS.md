# Experiment 9 results · Grayscale image recall

**After 20 epochs, JKU with exact FIFO storage led immediate soft recall, and Dynamic retained the most associations after 32 unrelated writes.** At a sharp read (β = 80), JKU FIFO identified 99.71% of assigned bottom halves immediately. Dynamic reached 79.73% immediately and retained 75.50% after 32 writes. JKU with gradient-trained slots reached 57.62% immediately and retained 51.69%. GASS reached 24.85% and retained 9.08%. [Paired 20-epoch measurements](results/recall_epochs20.json)

## Training for 20 epochs

An epoch presented each of the 24 cue–bottom pairs once, for 480 scheduled presentations per branch in the same order. Dynamic and GASS used their own update rules and revisited the 24 training pairs at each epoch boundary to adapt their prototypes. The original JKU FIFO copied each pair directly into a slot. A second JKU arm used the same reader and learned its key and value slots by backpropagating the bottom-pixel MSE. It started with unrelated warm-up slots. The no-write control kept its initial pairs fixed. [Training protocol and reproduction](README.md#train-each-memory-for-20-epochs)

### Recall of randomly assigned image halves

Each of 100 paired trials used top halves from one set of test images and assigned bottom halves from a different set. The two copies of each memory learned opposite assignments for the last two cues. Immediate top-1 accuracy covers all 4,800 responses to the 24 visible tops across both copies. A strict swap requires both exchanged cues to select the correct bottom in both copies. The maximum is 100 successful trials.

| System | Epoch 20 top-1, β = 20 | Strict swaps, β = 20 | Epoch 1 top-1, β = 80 | Epoch 20 top-1, β = 80 | Strict swaps, β = 80 |
|---|---:|---:|---:|---:|---:|
| JKU, external FIFO | 47.27% | 15 | 99.71% | 99.71% | 100 |
| JKU, gradient-trained slots | 56.71% | 25 | 5.44% | 57.62% | 20 |
| Dynamic | 45.94% | 15 | 5.60% | 79.73% | 45 |
| GASS | 29.85% | 3 | 7.60% | 24.85% | 2 |
| Hard nearest cue, FIFO | 100.00% | 100 | 100.00% | 100.00% | 100 |
| No-write control | 4.15% | 0 | 3.96% | 3.96% | 0 |

The choice of read setting changes the ranking. At the training setting (β = 20), the gradient-trained JKU slots had the highest immediate accuracy among the soft readers. At β = 80, Dynamic led the methods that learned their slots. GASS scored higher at β = 20. The epoch-1 column uses this run's batches and epoch-end updates so the gain to epoch 20 is measured within the same training schedule. [All per-episode scores, including pixel MSE](results/recall_epochs20.json)

### Retention after training

Both copies received the same stream of fresh, unrelated pairs after epoch 20. The first four numeric columns count strict swaps out of 100 at β = 80. The last column scores all 24 original cues after 32 writes.

| System | Immediate | After 8 writes | After 32 writes | Immediate with extra mask | Top-1 after 32 writes |
|---|---:|---:|---:|---:|---:|
| JKU, external FIFO | 100 | 100 | 0 | 43 | 3.56% |
| JKU, gradient-trained slots | 20 | 18 | 17 | 2 | 51.69% |
| Dynamic | 45 | 50 | 44 | 16 | 75.50% |
| GASS | 2 | 0 | 0 | 1 | 9.08% |
| Hard nearest cue, FIFO | 100 | 100 | 0 | 51 | 4.00% |
| No-write control | 0 | 0 | 0 | 0 | 3.96% |

FIFO had evicted all 24 trained pairs by the last probe. Dynamic still followed both exchanged assignments in 44 trials and the gradient-trained JKU slots did so in 17. These results measure recall of the practiced associations under the stated update rules and read settings. The scorer uses the original 24 candidate bottoms throughout. [Raw retention scores](results/recall_epochs20.json)

### Why GASS lost old associations during new writes

Across all 100 episodes, GASS's old-cue accuracy at β = 80 fell from 24.85% before the fresh writes to 17.33% after eight and 9.08% after 32. The bank began with limited recall and then lost more during the new writes. Each fresh update fits a single new cue and bottom. It can change the stored images, the keys that match cues to slots, and the mixture weights that favor some slots across cues. The update in this experiment receives no old cue–bottom pairs to check for interference. [Experiment 9 write call](recall.py#L129) · [GASS update](../src/hopfieldpc/gass/bank.py#L327)

To locate the loss, we replayed the first 12 paired episodes (seeds 9000–9011, 576 old-cue queries). We saved GASS immediately after epoch 20, ran the usual 32 fresh writes, and then restored selected fields **for the final read only**. The active slot identities stayed fixed through those writes in every branch. Each branch's most frequently selected slot was the strongest match for an average of 10.7 of the 24 old cues before the writes and 17.3 afterward at β = 80.

| Fields restored to their pre-write state | Correct old cues at β = 20, out of 576 | Correct old cues at β = 80, out of 576 |
|---|---:|---:|
| None (ordinary post-write read) | 39 | 53 |
| Stored bottom images only | 43 | 54 |
| Cue keys only | 41 | 72 |
| Slot mixture weights only | 58 | 62 |
| Cue keys and mixture weights together | 117 | 116 |
| Keys, mixture weights, and bottom images (pre-write read) | 173 | 140 |

Restoring the old cue-to-slot matching recovered much of the lost identification accuracy while keeping the updated image values. Restoring the old images alone recovered one additional identification at β = 80. The image values also contributed. With the old matching restored, restoring the images raised the count from 116 to 140. The writes improved recall of the *incoming* pair on average, reducing its bottom-pixel MSE from 0.05585 immediately before its write to 0.02655 immediately afterward at the training setting (β = 20). These field substitutions locate the loss in the final readout for these episodes. [Per-branch measurements](results/gass_interference.json) · [Diagnostic runner](gass_interference.py)

A follow-up compared nine write strategies, then checked the vacant-slot design on 12 different episode seeds. Keeping practiced GASS prototypes fixed and storing recent pairs in their unused rows raised final old recall from **6.67% to 26.04%** and final new recall from **2.21% to 32.81%** at β = 80. This follow-up scores against all 56 old and new targets and excludes four designated reference positions from the old-cue metric. The hybrid tests fast storage within the original 24 slots. The research note examines its dependence on exact cue matching, the cost of stricter write protection, and how to test consolidation after eviction. [GASS research and paired comparisons](GASS_RESEARCH.md)

### Completing the 24 saved images after training

Counts give the number of correctly identified bottom halves out of 24. Both read settings probe the same learned memory. All updates used the training read setting β = 20.

| System | Epoch 1, β = 20 | Epoch 20, β = 20 | Epoch 1, β = 80 | Epoch 20, β = 80 | Epoch 20 MSE, β = 80 |
|---|---:|---:|---:|---:|---:|
| JKU, external FIFO | 5 | 5 | 24 | 24 | 0.00173 |
| JKU, gradient-trained slots | 1 | 14 | 1 | 12 | 0.05064 |
| Dynamic | 1 | 7 | 1 | 17 | 0.00925 |
| GASS | 0 | 3 | 1 | 6 | 0.06543 |
| Hard nearest cue, FIFO | 24 | 24 | 24 | 24 | 0 |
| No-write control | 1 | 1 | 1 | 1 | 0.04494 |

At β = 80, Dynamic improved from 1 to 17 identified frames and GASS from 1 to 6. The learned JKU slots identified 14 frames at the training read setting and 12 with the sharper probe. A correct identification only requires the intended bottom to be closest among the 24 candidates. Hard nearest cue reproduced the saved pixels exactly. [All 20 epochs and pixel errors](results/recall_epochs20.json)

![First six saved frames, their masked cues and the six reconstructions after 20 epochs at beta 80](results/completions_epochs20_beta80.png)

A separate single-process run reproduced every saved-frame epoch and every score for the first paired trial. Across all 100 trials, the external FIFO reader, hard nearest cue and no-write control matched their one-write results in all 3,600 comparisons across masks, delays and read settings.

## Completing the 24 saved frames after one write

The benchmark used the 64 × 64 grayscale frames and half-black cues saved by `experiment.py` with seed 42. Every method saw exactly the top 32 rows at recall. The evaluator compared the returned bottom 32 rows with all 24 original bottoms. A correct identification means the intended frame had the smallest pixel mean squared error (MSE). An MSE of zero means the missing pixels were recovered exactly.

| System | Correct after one online write per frame | Missing-half MSE | Correct when initialized directly on the 24 frames |
|---|---:|---:|---:|
| JKU with external FIFO storage | 5/24 | 0.02455 | 5/24 |
| Dynamic | 1/24 | 0.04066 | 5/24 |
| GASS | 1/24 | 0.04276 | 5/24 |
| Nearest cue with FIFO storage | 24/24 | 0 | 24/24 |
| JKU with writes disabled after warm-up | 1/24 | 0.04306 | — |

The three soft readers used cosine similarity at β = 20. When initialized on the prepared pairs, all three identified the same number of frames and produced bottom-half MSE within 0.000001 of each other. The online condition starts from unrelated images and gives each system one write per frame. JKU's external store and the nearest-cue baseline save each new pair verbatim. Dynamic and GASS update existing prototypes. [Full measurements](results/recall.json)

![Six grayscale image completions with the visible top half, clean target and four model outputs](results/completions.png)

The contact sheet shows the first six saved frames in their original order. Each output keeps the visible top for context. Only the bottom half was predicted and scored.

### Effect of a sharper read

In a follow-up on these 24 frames, each method kept the memory produced by its original online writes. Increasing β concentrates more weight on the closest stored keys.

| System | Correct at β = 20 | Correct at β = 80 | Correct at β = 320 | Missing-half MSE at β = 320 |
|---|---:|---:|---:|---:|
| JKU with external FIFO storage | 5/24 | 24/24 | 24/24 | 0.00000014 |
| Dynamic | 1/24 | 1/24 | 3/24 | 0.04045 |
| GASS | 1/24 | 1/24 | 2/24 | 0.04322 |

A sharper read recovered the individual images from JKU's explicit store. It brought smaller changes for the two banks that had assimilated each frame into prototypes. [Read-strength measurements](results/read_strength.json)

## Do the answers follow a new association?

Each of 100 episodes used a random pairing of top and bottom halves from disjoint sets of official test frames. Two copies of each memory received the same writes, except that the last two cues exchanged their assigned bottoms. A strict success required both cues to retrieve the appropriate bottom in both copies, four correct identifications in total. Across episodes, 955 distinct eligible test frames were available for sampling. The memory output went directly to the pixel scorer. Only the memory's write rule could learn the assignment. Ordinary top-1 accuracy compares each output with the original 24 candidate bottoms, giving uniform guessing an expectation of 4.17%.

| System at primary β = 20 | Strict successes immediately, out of 100 | Exchanged cues correct in both copies, out of 200 | Overall top-1 accuracy immediately | Missing-half MSE immediately |
|---|---:|---:|---:|---:|
| JKU with external FIFO storage | 15 | 73 | 47.27% | 0.01971 |
| Dynamic | 0 | 0 | 4.35% | 0.04539 |
| GASS | 0 | 9 | 5.29% | 0.04841 |
| Nearest cue with FIFO storage | 100 | 200 | 100.00% | 0 |
| No-write control | 0 | 0 | 4.15% | 0.04763 |

At the primary read setting, a hard cosine match to explicitly stored pairs followed every immediate swap. JKU's weighted read of the same pairs followed both cues in 15 episodes. GASS followed one exchanged cue in nine episodes, and Dynamic followed none. Descriptive 95% Wilson intervals for strict success over these sampled episodes are 96.3–100% for nearest, 9.3–23.3% for JKU and 0–3.7% for each zero-success arm. Each interval is conditional on this image pool and setup.

### Retention and partial cues

Entries are strict successes out of 100 episodes. Each delay counts unrelated writes after the second exchanged cue. The additional mask blacks out one quarter of the visible top half.

| System at β = 20 | Top visible, 0 writes | 8 writes | 32 writes | Masked top, 0 writes | 8 writes | 32 writes |
|---|---:|---:|---:|---:|---:|---:|
| JKU with external FIFO storage | 15 | 15 | 0 | 6 | 5 | 0 |
| Dynamic | 0 | 0 | 0 | 0 | 0 | 0 |
| GASS | 0 | 0 | 0 | 0 | 0 | 0 |
| Nearest cue with FIFO storage | 100 | 100 | 0 | 51 | 48 | 0 |
| No-write control | 0 | 0 | 0 | 0 | 0 | 0 |

After eight unrelated writes, FIFO still contains the two exchanged pairs, and nearest-cue recall succeeds on both with the full top visible. After 32 writes, the 24-slot FIFO has evicted the entire scored bank, so its two branches contain identical pairs. Dynamic and GASS retain weighted prototypes and also recorded zero strict successes at this delay. These results describe one-pass online writes into a prewarmed bank, with no structural editing or replay during an episode. [Per-episode scores and aggregates](results/recall.json)

### Held-out follow-up at β = 80

The saved-image check motivated a second read setting. All 100 episodes used the same initial memory, inputs, pair assignments and write rules as the primary run. Only the temperature at query time changed. The first four numeric columns count strict successes out of 100.

| System | Immediate | After 8 writes | After 32 writes | Immediate with extra mask | Immediate top-1 across all 24 cues | Immediate bottom MSE |
|---|---:|---:|---:|---:|---:|---:|
| JKU with external FIFO storage | 100 | 100 | 0 | 43 | 99.71% | 0.00071 |
| Dynamic | 0 | 0 | 0 | 0 | 5.90% | 0.04729 |
| GASS | 0 | 0 | 0 | 0 | 6.65% | 0.05417 |
| Nearest cue with FIFO storage | 100 | 100 | 0 | 51 | 100.00% | 0 |
| No-write control | 0 | 0 | 0 | 0 | 3.96% | 0.05406 |

On the unmasked top, JKU recovered the two deliberately exchanged associations in every episode. Its 99.71% overall accuracy includes the other 22 cues. When a quarter of the visible cue was additionally masked, JKU completed 43 swaps immediately and 42 after eight writes. Both JKU and hard nearest-cue lost the swap after FIFO eviction. These measurements favor verbatim storage for this one-write, short-delay task. [All six conditions at β = 80](results/recall_beta80.json)

![First held-out episode showing the two cues and retrieved bottom halves before and after exchanging their assignments](results/swap_beta80.png)

Adjacent columns show the same cue in branches A and B. The target bottom changes across branches. This is episode 9000, the first by protocol order. [Same episode at β = 20](results/swap_beta20.png)

**Reproduction.** The run used the prepared NPZ with SHA-256 `b7b89ff0da403892097bbcf45012ea31fa44dbb8979a59a1b449f26d8ec99e0b`, upstream `hopfield-layers` 1.0.2 at revision `f56f929c95b77a070ae675ea4f56b6d54d36e730`, and PyTorch 2.7.1 on CPU. Independent single-process replays matched every first-episode score at each temperature. [Protocol and commands](README.md#run-the-recall-comparison)

## Comparison with hippocampal associative memory

**Of the three systems tested, Dynamic is the closest functional analogy for retaining a practiced association as new experiences arrive. JKU with exact FIFO storage is the closest for immediate recall after a single exposure.** These judgments concern behavior on the image task. Establishing which learning rule most closely resembles a hippocampal circuit would require comparison with neural measurements.

Mouse studies link the hippocampal CA3 region to learning a new location from one experience and to recalling a familiar location when some environmental cues are missing. A separate hippocampal slice experiment found that pairing activity in two input pathways could persistently strengthen the response to a previously weak input. A change in connection strength can therefore carry an association, which is why trainable slots are compatible with associative memory in principle. [One-experience learning in CA3](https://pubmed.ncbi.nlm.nih.gov/12718863/) · [Recall from partial cues](https://pubmed.ncbi.nlm.nih.gov/12040087/) · [Associative synaptic plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC390052/)

- **Dynamic** updates a prototype from the cue and target together, then uses the cue alone at recall. Its strongest evidence for association is the swap test. After 20 epochs and 32 unrelated writes, two copies given the same cues still retrieved both targets according to their respective training histories in **44 of 100 trials** at β = 80. Overall old-cue accuracy was **75.50%**. Dynamic completed **0 of 100** immediate strict swaps after one write, which limits the analogy to rapid episodic learning. [Repeated-practice results](results/recall_epochs20.json) · [Single-write results](results/recall_beta80.json)
- **GASS** illustrates interference during retrieval. In the 12-episode diagnostic at β = 80, restoring the old cue keys and slot weights raised correct identifications from **53 to 116 of 576** while keeping the updated image values. This shows how an old association can become harder to access when new learning changes which slot a cue selects. Whether hippocampal interference arises in the same way remains open. [GASS interference measurements](results/gass_interference.json)
- **JKU** shows why the write rule matters. With exact FIFO storage, it completed **100 of 100** immediate strict swaps after one write at β = 80. The reader could recover either assignment because the external store copied the presented pair verbatim. The gradient-trained version learned its slots through pixel reconstruction error and still completed **17 of 100** strict swaps after 20 epochs and 32 unrelated writes. Both versions demonstrated associative recall through different storage mechanisms. [Single-write results](results/recall_beta80.json) · [Gradient-trained slot results](results/recall_epochs20.json)
