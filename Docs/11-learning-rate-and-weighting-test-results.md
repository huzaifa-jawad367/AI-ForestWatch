# 11. Protocol ablation descriptive test results

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](10-first-frozen-unet-recipe.md) · [Next](12-small-dataset-architecture-protocol.md)

**Experiment period:** 2026-10-09. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/protocol-lr-weighting-p10/TEST_RESULTS.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/protocol-lr-weighting-p10). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/protocol-lr-weighting-p10/TEST_RESULTS.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Stride-8 crop-exposure metrics and four-quadrant unique-pixel metrics are different estimands and must not be mixed. Later content matching found that evaluation of larger-trained models on the old small collection had leakage; Model69 training exposure remains unknown.

These historical test tables are descriptive. Compare only rows with the same source set, coordinates, preprocessing and checkpoint policy; use the later provenance audit for corrected membership counts.

## Recorded protocol, results and evidence

## Descriptive test results after validation-only protocol selection

These tables reproduce the three sampling protocols in the earlier [RESULTS.md](7-sampling-test-and-model69-comparison.md). Tests do not determine LR, weights, or checkpoints.
All models here use their fitted training normalization, FP32, corrected focal loss and masked unknown labels. Loss is each run's objective; common unweighted loss is provided for W0/W1 comparison. W0 at the selected LR is the corresponding LR-job column, not a separately trained model.

### small-stride8

| Metric | lr-3e-4 | lr-1e-4 | lr-5e-5 | weighting-W1 |
| --- | ---: | ---: | ---: | ---: |
| Objective focal loss | 0.097332 | 0.097388 | 0.097062 | 0.106502 |
| Common unweighted focal loss | 0.097332 | 0.097388 | 0.097062 | 0.102715 |
| Accuracy | 0.841827 | 0.847494 | 0.844129 | 0.828193 |
| Forest precision | 0.713717 | 0.742460 | 0.762348 | 0.668694 |
| Forest recall | 0.777009 | 0.741811 | 0.687413 | 0.830956 |
| Forest F1 / Dice | 0.744020 | 0.742135 | 0.722944 | 0.741046 |
| Forest IoU | 0.592382 | 0.589996 | 0.566102 | 0.588621 |
| mIoU | 0.693498 | 0.697306 | 0.685220 | 0.680406 |
| Forest Boundary IoU | 0.103481 | 0.116438 | 0.104723 | 0.085537 |
| Mean Boundary IoU | 0.099066 | 0.109147 | 0.096241 | 0.085990 |

Crops: 9,472; labelled crop-pixels: 102,841,470.

### 117-tiles-stride8

| Metric | lr-3e-4 | lr-1e-4 | lr-5e-5 | weighting-W1 |
| --- | ---: | ---: | ---: | ---: |
| Objective focal loss | 0.112829 | 0.112983 | 0.112868 | 0.122124 |
| Common unweighted focal loss | 0.112829 | 0.112983 | 0.112868 | 0.120494 |
| Accuracy | 0.789477 | 0.798505 | 0.799126 | 0.762242 |
| Forest precision | 0.626968 | 0.681063 | 0.713694 | 0.566313 |
| Forest recall | 0.685793 | 0.580645 | 0.519112 | 0.787066 |
| Forest F1 / Dice | 0.655063 | 0.626858 | 0.601047 | 0.658686 |
| Forest IoU | 0.487058 | 0.456513 | 0.429640 | 0.491075 |
| mIoU | 0.611969 | 0.606983 | 0.596476 | 0.591265 |
| Forest Boundary IoU | 0.095852 | 0.110373 | 0.099583 | 0.087326 |
| Mean Boundary IoU | 0.093441 | 0.107655 | 0.097653 | 0.083625 |

Crops: 29,952; labelled crop-pixels: 356,923,628.

### 117-tiles-nonoverlap

| Metric | lr-3e-4 | lr-1e-4 | lr-5e-5 | weighting-W1 |
| --- | ---: | ---: | ---: | ---: |
| Objective focal loss | 0.111119 | 0.111803 | 0.111436 | 0.123429 |
| Common unweighted focal loss | 0.111119 | 0.111803 | 0.111436 | 0.118374 |
| Accuracy | 0.801188 | 0.804460 | 0.804424 | 0.774129 |
| Forest precision | 0.644794 | 0.688791 | 0.717702 | 0.580858 |
| Forest recall | 0.701363 | 0.595189 | 0.537605 | 0.796548 |
| Forest F1 / Dice | 0.671890 | 0.638578 | 0.614735 | 0.671815 |
| Forest IoU | 0.505899 | 0.469053 | 0.443767 | 0.505815 |
| mIoU | 0.628137 | 0.616340 | 0.606016 | 0.606012 |
| Forest Boundary IoU | 0.092813 | 0.108573 | 0.101084 | 0.083123 |
| Mean Boundary IoU | 0.090071 | 0.103905 | 0.096807 | 0.082103 |

Crops: 468; labelled crop-pixels: 5,633,002.
