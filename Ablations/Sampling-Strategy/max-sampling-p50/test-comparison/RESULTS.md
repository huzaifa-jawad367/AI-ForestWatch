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
The datamap supplies the fixed test source tiles. Evaluation uses 29,952 dense 128×128 crops at stride 8 over 117 source tiles, matching the original fixed-grid convention (origins 0, 8, …, 120; endpoint 128 excluded on 256×256 tiles). Training normalization, derived spectral indices, unknown masking and FP32 are preserved.
Both checkpoints are selected by minimum validation loss (epochs 1 and 1).

| Metric | Original stride-8 | Random-16 | Difference (Random-16 - original) |
| --- | ---: | ---: | ---: |
| Focal loss | 0.112829 | 0.111321 | -0.001508 |
| Accuracy | 0.789477 | 0.795423 | +0.005945 |
| Forest precision | 0.626968 | 0.643340 | +0.016372 |
| Forest recall | 0.685793 | 0.669100 | -0.016694 |
| Forest F1 / Dice | 0.655063 | 0.655967 | +0.000904 |
| Forest IoU | 0.487058 | 0.488059 | +0.001001 |
| mIoU | 0.611969 | 0.616958 | +0.004989 |
| Forest Boundary IoU | 0.095852 | 0.099065 | +0.003213 |
| Mean Boundary IoU | 0.093441 | 0.095565 | +0.002125 |

Labelled pixels: 356,923,628.
Source filename overlap with the original protocol: train 0, validation 0, test 17. Filename checks do not establish geographic independence.
This table replaces the earlier single-crop evaluation. Metrics aggregate overlapping crops rather than stitched source tiles.
This table uses a different source collection from the first table; both now use the same dense stride-8 sampling.
