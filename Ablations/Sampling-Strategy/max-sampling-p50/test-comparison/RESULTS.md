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
