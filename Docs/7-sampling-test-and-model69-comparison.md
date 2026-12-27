# 7. Sampling test protocols and Model69 comparison

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](6-dense-baseline-patience-20.md) · [Next](8-learning-rate-and-weighting-protocol.md)

**Experiment period:** 2026-10-06–07. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/max-sampling-p50/test-comparison/RESULTS.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/max-sampling-p50/test-comparison). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/max-sampling-p50/test-comparison/RESULTS.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Stride-8 crop-exposure metrics and four-quadrant unique-pixel metrics are different estimands and must not be mixed. Later content matching found that evaluation of larger-trained models on the old small collection had leakage; Model69 training exposure remains unknown.

These historical test tables are descriptive. Compare only rows with the same source set, coordinates, preprocessing and checkpoint policy; use the later provenance audit for corrected membership counts.

## Recorded protocol, results and evidence

## Random-16 versus original stride-8: test evaluation

Original stride-8 and Random-16 checkpoints selected by minimum validation loss (epoch 1).
Identical frozen test split and dense stride-8 sampling; FP32, masked unknown labels, corrected focal loss.

| Metric | Original stride-8 | Random-16 | Model 69 (.pt) | Difference (Random-16 - original) |
| --- | ---: | ---: | ---: | ---: |
| Focal loss | 0.097332 | 0.097565 | 0.156062 | +0.000233 |
| Accuracy | 0.841827 | 0.841603 | 0.837142 | -0.000224 |
| Forest precision | 0.713717 | 0.714807 | 0.727985 | +0.001089 |
| Forest recall | 0.777009 | 0.772992 | 0.717664 | -0.004017 |
| Forest F1 / Dice | 0.744020 | 0.742762 | 0.722788 | -0.001258 |
| Forest IoU | 0.592382 | 0.590788 | 0.565911 | -0.001594 |
| mIoU | 0.693498 | 0.692715 | 0.679578 | -0.000784 |
| Forest Boundary IoU | 0.103481 | 0.095477 | 0.099553 | -0.008003 |
| Mean Boundary IoU | 0.099066 | 0.091358 | 0.097930 | -0.007708 |

Test crops: 9,472; labelled crop-pixels: 102,841,470.
Overlapping test crops count repeated source pixels; these are crop-level aggregate results, not stitched source-tile metrics.
The peak-validation-F1 epoch is not the retained model_best checkpoint.

### Additional test: seed42 leakfree datamap

Datamap: `Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree/test_datamap.pkl`.
The datamap supplies the fixed test source tiles. Evaluation uses 29,952 dense 128×128 crops at stride 8 over 117 source tiles, matching the original fixed-grid convention (origins 0, 8, …, 120; endpoint 128 excluded on 256×256 tiles). Original stride-8 and Random-16 retain their training normalization. Derived spectral indices, unknown masking and FP32 are preserved for all models; model 69 input preprocessing is described below.
Original stride-8 and Random-16 checkpoints are selected by minimum validation loss (epochs 1 and 1).

| Metric | Original stride-8 | Random-16 | Model 69 (.pt) | Difference (Random-16 - original) |
| --- | ---: | ---: | ---: | ---: |
| Focal loss | 0.112829 | 0.111321 | 0.198877 | -0.001508 |
| Accuracy | 0.789477 | 0.795423 | 0.807983 | +0.005945 |
| Forest precision | 0.626968 | 0.643340 | 0.713349 | +0.016372 |
| Forest recall | 0.685793 | 0.669100 | 0.570497 | -0.016694 |
| Forest F1 / Dice | 0.655063 | 0.655967 | 0.633975 | +0.000904 |
| Forest IoU | 0.487058 | 0.488059 | 0.464102 | +0.001001 |
| mIoU | 0.611969 | 0.616958 | 0.616893 | +0.004989 |
| Forest Boundary IoU | 0.095852 | 0.099065 | 0.104915 | +0.003213 |
| Mean Boundary IoU | 0.093441 | 0.095565 | 0.101697 | +0.002125 |

Labelled pixels: 356,923,628.
Source filename overlap with the original protocol: train 0, validation 0, test 17. Filename checks do not establish geographic independence.
This table replaces the earlier single-crop evaluation. Metrics aggregate overlapping crops rather than stitched source tiles.
This table uses a different source collection from the first table; both now use the same dense stride-8 sampling.

### Historical model 69 evaluation notes

Checkpoint: `Data/models/model_69_topologyENC_4_DEC_4_lr1e-06_bands18.pt`. Weights load strictly into the 18-band ENC_4_DEC_4 UNet with two output classes.
Model 69 uses raw bands and spectral indices, as in the historical loader; the two v3 models use their fitted training normalization. All three use identical stride-8 crop coordinates within each table, FP32, masked unknown labels, and the same global metrics and corrected focal loss.
This weights-only file contains no epoch, training config, split, or checkpoint-selection metadata. The filename does not verify the training epoch. Its results cannot establish performance on independent held-out data because its original training split is unknown.

### Non-overlapping full-tile test

The same 117 source tiles from `Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree/test_datamap.pkl` are each divided into four disjoint 128×128 quadrants: origins (0,0), (0,128), (128,0), (128,128). Total: 468 crops, covering all 256×256 pixels in every tile.
Original stride-8 and Random-16 use their fitted v3 normalization. Model 69 uses raw inputs from its historical loader; its original training split is unknown. All use the same crop coordinates, FP32 evaluation, masked unknown labels, and aggregate metric implementation.

| Metric | Original stride-8 | Random-16 | Model 69 (.pt) |
| --- | ---: | ---: | ---: |
| Focal loss ↓ | 0.111119 | 0.109361 | 0.197539 |
| Accuracy | 0.801188 | 0.806761 | 0.809672 |
| Forest precision | 0.644794 | 0.661676 | 0.708301 |
| Forest recall | 0.701363 | 0.683870 | 0.585253 |
| Forest F1 / Dice | 0.671890 | 0.672590 | 0.640925 |
| Forest IoU | 0.505899 | 0.506694 | 0.471589 |
| mIoU | 0.628137 | 0.632801 | 0.621158 |
| Forest Boundary IoU | 0.092813 | 0.094315 | 0.103610 |
| Mean Boundary IoU | 0.090071 | 0.090474 | 0.098535 |

Labelled pixels: 5,633,002. Metrics aggregate the four separate crops per tile; crop-edge pixels are excluded from Boundary IoU per the shared metric implementation.
Because this uses non-overlapping quadrants, it differs from the dense stride-8 tables above. Model 69 results are descriptive; its checkpoint has no training provenance, so data leakage cannot be ruled out.
