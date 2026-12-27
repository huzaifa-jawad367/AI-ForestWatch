# 6. Dense baseline with patience 20

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](5-random-crop-sampling-results.md) · [Next](7-sampling-test-and-model69-comparison.md)

**Experiment period:** 2026-10-06–07. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/baseline-p20/SUMMARY.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/baseline-p20). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/baseline-p20/SUMMARY.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Dense overlap was a plausible contributor to rapid memorization. Random-16 had the best minimum-loss validation Forest IoU among the random variants (0.3823), but all random strategies developed large late train–validation gaps. At 108,560 matched updates their Forest F1 gaps were about 0.40–0.41. This does not support crop overlap as the sole explanation.

This motivated testing LR, class weighting and checkpoint timing. The subsequent small-data protocol search deliberately retained dense stride 8; later Experiment A/B used Random-16. These are separate protocol stages, not one unchanged recipe.

## Recorded protocol, results and evidence

## UNet-MS sampling ablation — seed 42

Live results; pending/running rows are not final conclusions. Best means minimum validation focal loss.

Budget epoch = one reference epoch's optimizer updates. Loss gap = val − train; F1/IoU gaps = train − val.

| strategy | status | best_epoch | best_step | best_val_loss | best_val_f1_forest | best_val_iou_forest | best_val_mean_iou | best_val_boundary_iou_forest | best_gap_f1_forest | total_optimizer_steps | crop_exposures | runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | completed | 1 | 2360 | 0.0979 | 0.5452 | 0.3747 | 0.5831 | 0.1038 | 0.0821 | 49560 | 1585920 | 10114.9965 |
| random-32 | not scheduled | — | — | — | — | — | — | — | — | — | — | — |
| random-16 | not scheduled | — | — | — | — | — | — | — | — | — | — | — |
| random-8 | not scheduled | — | — | — | — | — | — | — | — | — | — | — |

Latest shared observed update budget: 49,560 steps (among 1 started strategies).

| strategy | step | train loss | val loss | train Forest F1 | val Forest F1 | val Forest IoU | val mIoU | val Forest Boundary IoU | F1 gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 49560 | 0.0484 | 0.1494 | 0.8611 | 0.5071 | 0.3397 | 0.5673 | 0.1435 | 0.3540 |


## Supplementary saved figures

![curves](assets/Ablations/Sampling-Strategy/baseline-p20/curves.png)
