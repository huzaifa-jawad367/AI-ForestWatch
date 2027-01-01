# Phase 9 · Full I12 western Nepal local-label experiment

**160 training fits and 248 evaluations.** Prithvi, DOFA, TerraMind, and U-Net each used four local label budgets (2, 4, 8, and 16 tiles), five paired nested draws, and two training arms. The matrix reused 24 pilot fits and completed 136 new fits. It also includes 80 threshold-only evaluations and eight source-only controls.

Each draw uses one tile per Nepal training block and contains both classes at two tiles. All evaluations use the same 75 reserved western Nepal test tiles. KP adaptation starts from the seed-42 pooled KP checkpoint. Local-only foundation models train a fresh segmentation head on cached frozen features. Local-only U-Net starts from its ImageNet initialization. Both U-Net arms update the participating encoder and decoder layers. Each fit uses 60 AdamW steps, an effective batch size of two in the two-tile condition and four elsewhere, and a fixed cutoff of 0.50. The two training arms use different learning rates, so their comparison measures the recipes as implemented. Each threshold-only arm adjusts the KP checkpoint's cutoff using its local draw.

## Sixteen-tile results

District-macro forest IoU (%) is mean ± sample standard deviation over five draws.

| Model | Threshold only | Adapt from KP | Train with Nepal labels | Nepal-only minus KP adaptation (pp) |
| --- | ---: | ---: | ---: | ---: |
| Prithvi | 71.55 ± 0.46 | 75.24 ± 0.61 | 78.83 ± 0.78 | +3.59 |
| DOFA | 64.67 ± 0.49 | 64.88 ± 3.18 | 66.17 ± 4.07 | +1.29 |
| TerraMind | 73.32 ± 0.31 | 76.88 ± 0.58 | 79.49 ± 0.53 | +2.61 |
| U-Net | 69.83 ± 0.30 | 84.58 ± 0.75 | 86.47 ± 1.15 | +1.89 |

KP adaptation beat threshold-only adjustment in 20 of 20 paired draw–budget comparisons for U-Net, 19 for Prithvi, 17 for TerraMind, and 12 for DOFA. At two tiles, adapting from KP improved mean IoU over local-only training for U-Net and DOFA. TerraMind's two training arms had nearly identical means at that budget, and Prithvi's local-only arm had the higher mean.

The five draws vary training support within one target geography. The results quantify how local labels helped on this western Nepal test cohort and how that effect varied by model and use of labels.

The [matched-rate follow-up](11-i12-matched-learning-rates.md) tests the effect of KP initialization at shared learning rates for Prithvi and U-Net. Use that follow-up when comparing initializations for those two models.

## Training audit

The full queue took 3 minutes 44 seconds on the RTX 5070 Ti. All 160 checkpoints had 60 finite losses and updated the expected weights. Inference from the saved weights reproduced all 12,000 trained-arm test tile IoU counts. The 80 threshold-only evaluations and eight source-only controls also reproduced from their saved inputs.

The 24 reused fits used the pilot manifest's original tile order. The full manifest lists the same tiles in a different order for those cells. Since minibatch shuffling operates on the ordered list, replay with the full manifest can change results even with the same seed. Across the 24 order-sensitivity replays, the largest observed individual IoU difference was 3.22 percentage points. The audit record provides the actual ordered inputs and checkpoint hashes for every fit.

## Evidence

[Full IoU table](../../../output/igarss_2027/i12-full/REPORT.md) · [Per-draw and per-tile results](../../../output/igarss_2027/i12-full/results.json) · [Frozen draw and training recipe](../../../output/igarss_2027/i12-full/manifest.json) · [Training-order audit](../../../output/igarss_2027/i12-full/audit-training-order.json) · [Completion record](../../../output/igarss_2027/i12-full/queue-status.json)
