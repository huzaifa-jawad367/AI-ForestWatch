# 10. First frozen UNet-family recipe

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](9-learning-rate-and-weighting-results.md) · [Next](11-learning-rate-and-weighting-test-results.md)

**Experiment period:** 2026-10-09. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/protocol-lr-weighting-p10/FINAL_PROTOCOL.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/protocol-lr-weighting-p10). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/protocol-lr-weighting-p10/FINAL_PROTOCOL.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Lower LRs did not improve the prespecified small-data validation-loss selection. LR 3e-4 was retained. W1 increased Forest recall by 0.151685 and F1 by 0.033880 versus W0, while reducing Forest precision by 0.058519 and slightly reducing mIoU. Weighting changed the operating trade-off rather than solving generalization.

The first UNet-family matrix used LR 3e-4 and W1 weights [10, 16.015226643744583], with dense stride 8 and A1. Larger-data runs later changed sampling and epoch accounting explicitly.

## Recorded protocol, results and evidence

## Recommended global UNet-family training recipe

Recommend **LR 0.0003, W1 focal weighting** (forest/non-forest weight ratio 1.601523). This choice was frozen from validation before the suite evaluated any test data.

The selected LR checkpoint has validation loss 0.097919 and Forest F1 0.545190. Relative to LR 3e-4, the changes are +0.000000 loss and +0.000000 Forest F1. The later/earlier checkpoint epoch does not determine selection.

W1 minus W0 at their minimum-objective-loss checkpoints:

| Validation metric | Change |
| --- | ---: |
| val_precision_forest | -0.058519 |
| val_recall_forest | +0.151685 |
| val_f1_forest | +0.033880 |
| val_iou_forest | +0.032779 |
| val_mean_iou | -0.000590 |
| val_precision_non_forest | +0.029644 |
| val_recall_non_forest | -0.068754 |
| val_f1_non_forest | -0.021572 |
| val_iou_non_forest | -0.033960 |
| val_common_unweighted_focal_loss | +0.004844 |

Weight selection prioritizes Forest F1 at each loss-selected checkpoint, then mIoU and common unweighted focal loss. Weighted objective loss across W0/W1 is not used as a comparable scale. The table exposes forest and non-forest precision/recall trade-offs.

| Setting | Global recipe |
| --- | --- |
| AdamW initial LR | 0.0003 |
| Weight decay | 1e-4 |
| Scheduler | CosineAnnealingLR, T_max=60, eta_min=1e-6, once per epoch |
| Corrected focal loss | gamma=2, class weights [10.0, 16.015226643744583] |
| Batch size / dropout / gradient clip | 32 / 0.6 / 0.5 |
| Sampling | Fixed dense stride 8, 256 crops per source tile |
| Augmentation | Existing A1 paired geometric flips |
| Precision / seed | FP32 / 42 |
| Patience / maximum epochs | 10 / 60 |
| Checkpoint rule | Minimum validation focal loss |
| Data preprocessing | Frozen split, fitted v3 normalization, input clip 10, unknown labels ignored |

Apply this same recipe to all UNet-family architectures, including explicit dropout 0.6. This suite does not launch the architecture matrix or edit its configs.

One seed supports an exploratory protocol choice. Small numerical margins do not establish statistical significance. Full validation tables, convergence curves, and per-class loss contributions are in SUMMARY.md and comparison.csv. FINAL_RECIPE.json is the frozen machine-readable recipe; TEST_RESULTS.md reports subsequent descriptive tests.
