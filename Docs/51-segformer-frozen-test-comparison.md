# 51. SegFormer optimization frozen test comparison

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](50-segformer-optimization-results.md) · [Next](52-validation-accuracy-checkpoint-audit.md)

**Experiment period:** 2026-10-25. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison/RESULTS.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison/RESULTS.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Among the 13 minimum-validation-loss checkpoints, MS RGB-preserving initialization had the highest measured test accuracy (81.09%), Forest F1 (67.60%) and Forest IoU (51.05%). Its MS reference had 80.25% accuracy, 67.31% F1 and 50.73% IoU; recall decreased from 70.07% to 67.95%.

These are modest descriptive gains with a recall trade-off. They are not maximum-over-all-epochs test scores. The user next requested maximum-validation-accuracy checkpoint evaluation, exposing a checkpoint-retention gap.

## Recorded protocol, results and evidence

## SegFormer optimization: frozen test comparison

All scores below are **test** scores. Each checkpoint was selected by minimum common W1 validation focal loss, never by test performance. Threshold is fixed at 0.5. No retraining or threshold optimization is performed.

Frozen larger leak-free split: `Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree`. Evaluation covers all 117 test source tiles once, using four nonoverlapping 128×128 crops per 256×256 tile (468 crops). Unknown labels are excluded. Each model uses its recorded channel selection and normalization; the ImageNet candidate uses ImageNet normalization. Percentages are pooled over valid pixels; F1 and Dice coincide.

The RGB reference reached 60 epochs. Other screened configurations reached 20 epochs. The queue stopped after the reference continuation at a scheduler consistency assertion; the planned MS continuation has not run. Training budgets are therefore labelled explicitly. Test results are descriptive and do not choose the tuning winner.

| Configuration | Channels | Trained epochs | Selected epoch | Accuracy | Forest P | Forest R | Forest F1/Dice | Forest IoU | Nonforest P | Nonforest R | Nonforest F1/Dice | Nonforest IoU | mIoU | Test W1 focal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ms-reference | MS | 20 | 3 | 80.25 | 64.76 | 70.07 | 67.31 | 50.73 | 87.34 | 84.40 | 85.85 | 75.20 | 62.97 | 0.117308 |
| ms-rgb-preserve | MS | 20 | 3 | 81.09 | 67.24 | 67.95 | 67.60 | 51.05 | 86.84 | 86.46 | 86.65 | 76.45 | 63.75 | 0.117179 |
| ms-transfer | MS | 20 | 7 | 80.53 | 65.96 | 68.02 | 66.97 | 50.34 | 86.75 | 85.65 | 86.20 | 75.74 | 63.04 | 0.119214 |
| refine-ce | RGB | 20 | 1 | 78.53 | 61.73 | 68.47 | 64.92 | 48.06 | 86.50 | 82.64 | 84.53 | 73.20 | 60.63 | 0.200122 |
| refine-clip1 | RGB | 20 | 3 | 79.74 | 63.83 | 69.64 | 66.61 | 49.94 | 87.11 | 83.86 | 85.45 | 74.60 | 62.27 | 0.120512 |
| refine-imagenet | RGB | 20 | 3 | 79.88 | 63.80 | 70.87 | 67.15 | 50.55 | 87.52 | 83.56 | 85.50 | 74.67 | 62.61 | 0.118965 |
| refine-wd1e3 | RGB | 20 | 3 | 80.28 | 65.57 | 67.48 | 66.51 | 49.83 | 86.54 | 85.51 | 86.02 | 75.47 | 62.65 | 0.121914 |
| rgb-head10 | RGB | 20 | 3 | 80.24 | 66.27 | 65.02 | 65.64 | 48.85 | 85.81 | 86.47 | 86.14 | 75.65 | 62.25 | 0.121922 |
| rgb-head3 | RGB | 20 | 3 | 80.30 | 65.76 | 66.98 | 66.37 | 49.66 | 86.40 | 85.74 | 86.07 | 75.54 | 62.60 | 0.121431 |
| rgb-lr1e4 | RGB | 20 | 3 | 80.10 | 65.27 | 67.17 | 66.21 | 49.49 | 86.41 | 85.39 | 85.90 | 75.28 | 62.38 | 0.121309 |
| rgb-lr2e5 | RGB | 20 | 3 | 80.16 | 65.09 | 68.27 | 66.64 | 49.97 | 86.76 | 85.03 | 85.89 | 75.26 | 62.62 | 0.121588 |
| rgb-no-decay-norm | RGB | 20 | 3 | 79.10 | 61.75 | 73.53 | 67.13 | 50.52 | 88.26 | 81.38 | 84.68 | 73.43 | 61.97 | 0.121123 |
| rgb-reference | RGB | 60 | 3 | 80.02 | 64.69 | 68.63 | 66.60 | 49.93 | 86.85 | 84.68 | 85.75 | 75.05 | 62.49 | 0.121944 |

[Full metrics, checkpoint hashes and counts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison/test_metrics.csv) · [Locked evaluation inputs](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison/evaluation_plan.json)
