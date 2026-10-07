# Random-16 versus original stride-8: test evaluation

Both retained checkpoints selected by minimum validation loss (epoch 1).
Identical frozen test split and dense stride-8 sampling; FP32, masked unknown labels, corrected focal loss.

| Metric | Original stride-8 | Random-16 | Difference (Random-16 - original) |
| --- | ---: | ---: | ---: |
| Focal loss | 0.097332 | 0.097565 | +0.000233 |
| Accuracy | 0.841827 | 0.841603 | -0.000224 |
| Forest precision | 0.713717 | 0.714807 | +0.001089 |
| Forest recall | 0.777009 | 0.772992 | -0.004017 |
| Forest F1 / Dice | 0.744020 | 0.742762 | -0.001258 |
| Forest IoU | 0.592382 | 0.590788 | -0.001594 |
| mIoU | 0.693498 | 0.692715 | -0.000784 |
| Forest Boundary IoU | 0.103481 | 0.095477 | -0.008003 |
| Mean Boundary IoU | 0.099066 | 0.091358 | -0.007708 |

Test crops: 9,472; labelled crop-pixels: 102,841,470.
Overlapping test crops count repeated source pixels; these are crop-level aggregate results, not stitched source-tile metrics.
The peak-validation-F1 epoch is not the retained model_best checkpoint.

## Additional test: seed42 leakfree datamap

Datamap: `Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree/test_datamap.pkl`.
Exact saved coordinates: 117 crops, one top-left 128×128 crop per source tile. Training normalization, derived spectral indices, unknown masking and FP32 are preserved.
Both checkpoints are selected by minimum validation loss (epochs 1 and 1).

| Metric | Original stride-8 | Random-16 | Difference (Random-16 - original) |
| --- | ---: | ---: | ---: |
| Focal loss | 0.105184 | 0.104239 | -0.000945 |
| Accuracy | 0.807016 | 0.813552 | +0.006535 |
| Forest precision | 0.647281 | 0.666175 | +0.018895 |
| Forest recall | 0.712754 | 0.696015 | -0.016739 |
| Forest F1 / Dice | 0.678441 | 0.680768 | +0.002327 |
| Forest IoU | 0.513365 | 0.516034 | +0.002669 |
| mIoU | 0.635525 | 0.641661 | +0.006136 |
| Forest Boundary IoU | 0.095193 | 0.094194 | -0.000999 |
| Mean Boundary IoU | 0.090799 | 0.091754 | +0.000956 |

Labelled pixels: 1,377,267.
Source filename overlap with the original protocol: train 0, validation 0, test 17. Filename checks do not establish geographic independence.
This table uses a different source collection and crop sampling from the first table; differences between tables cannot be attributed to model changes alone.
