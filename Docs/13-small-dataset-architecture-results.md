# 13. Small-dataset MS architecture results

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](12-small-dataset-architecture-protocol.md) · [Next](14-small-dataset-architecture-comparison-snapshot.md)

**Experiment period:** 2026-10-11–12. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/architecture-ms-final/SUMMARY.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/architecture-ms-final). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/architecture-ms-final/SUMMARY.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The small-data architecture matrix did not establish a consistent MFF+SE gain; all five queued jobs eventually completed. A separate comparison table was written while seed 123/2024 were still pending, so its provisional wording is historical.

The recall/precision behavior motivated a validation PR audit and Experiment A rather than attributing the result to architecture capacity alone.

## Recorded protocol, results and evidence

## Final-protocol MS architecture queue

Sequential training: UNet-MFF seed 42; UNet-SE seed 42; UNet-MFF-SE seeds 42, 123, 2024.

Frozen recipe: LR 3e-4, W1 focal gamma 2 (weights 10 / 16.015226643744583), batch 32, dropout 0.6, gradient clip 0.5, FP32, dense stride 8, A1 paired flips. Frozen source split and normalization. Patience 10; maximum 60 epochs; checkpoint selected by minimum validation loss.

| job | status | best_epoch | best_step | val_loss | val_precision_forest | val_recall_forest | val_f1_forest | val_iou_forest | val_mean_iou | val_boundary_iou_forest | gap_f1_forest | total_steps | runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mff-s42 | completed | 1 | 2360 | 0.112938 | 0.579219 | 0.574918 | 0.577061 | 0.405541 | 0.602136 | 0.090466 | 0.085366 | 25960 | 9303.672641 |
| se-s42 | completed | 3 | 7080 | 0.111510 | 0.582475 | 0.570738 | 0.576546 | 0.405034 | 0.602503 | 0.110832 | 0.152451 | 30680 | 8837.952381 |
| mffse-s42 | completed | 1 | 2360 | 0.109292 | 0.632524 | 0.423265 | 0.507157 | 0.339725 | 0.575062 | 0.103751 | 0.162611 | 25960 | 8101.124417 |
| mffse-s123 | completed | 1 | 2360 | 0.105925 | 0.551525 | 0.597729 | 0.573698 | 0.402228 | 0.594456 | 0.101835 | 0.089320 | 25960 | 7931.809056 |
| mffse-s2024 | completed | 1 | 2360 | 0.115413 | 0.564073 | 0.570934 | 0.567483 | 0.396144 | 0.594246 | 0.078208 | 0.100109 | 25960 | 7267.960245 |

![Convergence curves](assets/Ablations/Sampling-Strategy/architecture-ms-final/convergence.png)
