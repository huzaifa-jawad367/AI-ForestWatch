# 18. Experiment A: descriptive held-out test results

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](17-experiment-a-early-step-validation.md) · [Next](19-superseded-experiment-b-preflight.md)

**Experiment period:** 2026-10-12. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-A-early-step/held-out-test/test_report.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-A-early-step/held-out-test). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-A-early-step/held-out-test/test_report.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The minimum validation loss occurred at step 2,000 for Vanilla and 1,250 for MFF+SE, before the original 2,360-update epoch boundary. Their Forest-IoU optima occurred at different steps. “Best epoch 1” did not mean the network learned everything possible in one pass.

The next major experiment moved to the larger specified source split and complete-tile unique-pixel evaluation. This was not a nested train-size study, so dataset-size causality cannot be isolated.

## Recorded protocol, results and evidence

## Experiment A — Held-out Test Results

Checkpoint selection was completed using validation only before this evaluation. All rows use the fixed 0.50 threshold and unique source pixels (four nonoverlapping 128×128 crops per 256×256 tile). No test result was used for model or checkpoint selection. The collection has been used in previous project evaluations and is not an untouched confirmatory set.

| Run | Policy | Step | Loss | Forest P | Forest R | Forest F1 | Forest IoU | Nonforest P | Nonforest R | Nonforest F1 | Nonforest IoU | mIoU | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vanilla-unet-ms-s42 | loss | 2000 | 0.1144 | 0.6497 | 0.7927 | 0.7141 | 0.5553 | 0.9062 | 0.8242 | 0.8632 | 0.7594 | 0.6574 | 0.8150 |
| vanilla-unet-ms-s42 | forest_iou | 2360 | 0.1131 | 0.6153 | 0.8223 | 0.7039 | 0.5431 | 0.9151 | 0.7885 | 0.8471 | 0.7348 | 0.6389 | 0.7983 |
| vanilla-unet-ms-s42 | miou | 5000 | 0.1144 | 0.6740 | 0.7657 | 0.7169 | 0.5588 | 0.8979 | 0.8476 | 0.8720 | 0.7731 | 0.6659 | 0.8237 |
| unet-mff-se-ms-s42 | loss | 1250 | 0.1145 | 0.6567 | 0.7464 | 0.6987 | 0.5369 | 0.8895 | 0.8395 | 0.8637 | 0.7602 | 0.6485 | 0.8123 |
| unet-mff-se-ms-s42 | forest_iou | 4000 | 0.1102 | 0.6460 | 0.8114 | 0.7193 | 0.5617 | 0.9133 | 0.8171 | 0.8625 | 0.7582 | 0.6599 | 0.8154 |
| unet-mff-se-ms-s42 | miou | 4000 | 0.1102 | 0.6460 | 0.8114 | 0.7193 | 0.5617 | 0.9133 | 0.8171 | 0.8625 | 0.7582 | 0.6599 | 0.8154 |

### Macro tile summaries

| Run | Policy | Forest IoU mean | Forest IoU median | Tiles | mIoU mean | mIoU median | Tiles |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vanilla-unet-ms-s42 | loss | 0.2980 | 0.2468 | 36 | 0.5079 | 0.4808 | 37 |
| vanilla-unet-ms-s42 | forest_iou | 0.3012 | 0.3070 | 36 | 0.4948 | 0.4772 | 37 |
| vanilla-unet-ms-s42 | miou | 0.2960 | 0.2393 | 36 | 0.5150 | 0.4843 | 37 |
| unet-mff-se-ms-s42 | loss | 0.2550 | 0.1246 | 36 | 0.4889 | 0.4770 | 37 |
| unet-mff-se-ms-s42 | forest_iou | 0.3112 | 0.2656 | 36 | 0.5127 | 0.4915 | 37 |
| unet-mff-se-ms-s42 | miou | 0.3112 | 0.2656 | 36 | 0.5127 | 0.4915 | 37 |

Global scores pool the source-pixel confusion matrix; tile macro summaries give each tile equal weight and exclude undefined tile-class scores. Per-tile counts are in `test_per_tile.csv`. Test metrics are descriptive only. Boundary IoU was not computed.
