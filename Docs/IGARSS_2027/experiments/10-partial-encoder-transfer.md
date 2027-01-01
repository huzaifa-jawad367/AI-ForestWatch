# Phase 10 · Partial encoder training

**18 fits and 27 evaluations.** Prithvi EO 2.0 300M, DOFA Base, and TerraMind Base each used three seeds (42, 123, and 2024) and two 84-tile training splits. The pooled KP split was evaluated on KP and western Nepal. KP training with Group A excluded was evaluated on Group A. Each partial fit was paired with a frozen-head fit on the same seed, training and validation splits, and test cohort.

The segmentation head and final encoder quarter were trainable. Prithvi used its final six of 24 blocks. DOFA and TerraMind each used their final three of 12 blocks. The fraction matches block depth across encoders. The trainable parameter counts differ by architecture. The cached outputs of the frozen prefix reproduced the initial full-forward logits on a KP and a Nepal tile for each model.

Training used AdamW with a head learning rate of 0.001, an encoder learning rate of 0.00001, BF16 autocast, and batch size eight. Source-validation loss selected the checkpoint, with at most 30 epochs and five epochs of patience. Evaluation used a cutoff of 0.50.

## Paired district-macro forest IoU

Values are the difference in percentage points between partial encoder training and frozen-head training, mean ± sample standard deviation across three paired seeds.

| Model | Pooled KP to KP | Pooled KP to western Nepal | KP excluding Group A to Group A |
| --- | ---: | ---: | ---: |
| Prithvi | +0.99 ± 1.22 | +2.68 ± 1.23 | −2.68 ± 3.00 |
| DOFA | +2.38 ± 0.91 | +6.94 ± 4.29 | −1.78 ± 2.30 |
| TerraMind | +0.61 ± 0.82 | −1.33 ± 1.52 | +2.51 ± 7.23 |

The mean effect varied by model and held-out geography. DOFA and Prithvi gained on western Nepal and declined on Group A. TerraMind moved in the opposite direction, with substantial seed variation on Group A. These comparisons cover the pooled and Group A exclusion splits at 84 training tiles.

## Training audit

The queue took 1 minute 38 seconds on the RTX 5070 Ti. Each fit ran 11–18 epochs with 11 optimizer steps per epoch. All 18 saved checkpoints updated the head and every intended encoder block. The final normalization stayed frozen. Recomputing the cached prefix gave identical tensors for all 331 tiles per model. Scoring the saved checkpoints reproduced their selected validation losses and all 27 reported test IoUs.

The original training used CUDA operations without deterministic mode. The pooled-KP TerraMind fit at seed 42 sometimes selected epoch 7 and sometimes epoch 14 on replay. Two replays with deterministic PyTorch operations and a fixed cuBLAS workspace configuration produced the same result, selecting epoch 14. Replaying all six TerraMind fits with those settings moved mean KP-to-Nepal IoU relative to the frozen baseline from −1.33 to −2.06 percentage points. The sign of the mean difference stayed the same on all three evaluation settings. The frozen-head and partial training recipes also use different numerical precision.

## Evidence

[Full paired report](../../../output/igarss_2027/partial-encoder-transfer/REPORT.md) · [Per-seed results](../../../output/igarss_2027/partial-encoder-transfer/results.json) · [Training recipe](../../../output/igarss_2027/partial-encoder-transfer/manifest.json) · [Deterministic TerraMind replays](../../../output/igarss_2027/partial-encoder-transfer/audit-terramind-deterministic-replay.json) · [Completion record](../../../output/igarss_2027/partial-encoder-transfer/queue-status.json)
