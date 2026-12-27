# 55. Eight-model latest-protocol retraining — live results

[Pinned recipes and run policy](54-eight-model-latest-retraining-plan.md)

Eight fresh seed-42 jobs, sequential GPU use, full 60 reporting epochs/27,900 updates each; no early stopping. Test reporting begins only after all training finishes. Best accuracy means maximum **validation** accuracy; test never chooses an epoch.

| Job | Completed epochs | Min-loss epoch | Val accuracy there (%) | Max-accuracy epoch | Max val accuracy (%) | Updates |
| --- | --- | --- | --- | --- | --- | --- |
| unet-ms-s42 | 60 | 28 | 82.90 | 15 | 83.98 | 27900 |
| unet-se-ms-s42 | 60 | 13 | 83.26 | 36 | 83.94 | 27900 |
| unet-mff-se-ms-s42 | 60 | 13 | 83.50 | 31 | 84.18 | 27900 |
| segformer-b3-ms-s42 | 60 | 3 | 83.39 | 50 | 83.75 | 27900 |
| unet-rgb-s42 | 60 | 39 | 82.50 | 16 | 83.32 | 27900 |
| unet-se-rgb-s42 | 60 | 39 | 82.95 | 37 | 83.42 | 27900 |
| unet-mff-se-rgb-s42 | 60 | 31 | 82.76 | 42 | 83.05 | 27900 |
| segformer-b3-rgb-s42 | 60 | 3 | 82.79 | 18 | 83.76 | 27900 |

## Test: best_val_loss

| Job | Epoch | Accuracy % | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unet-ms-s42 | 28.0 | 80.98 | 64.90 | 75.08 | 69.62 | 53.40 | 89.11 | 83.40 | 86.16 | 75.68 | 64.54 |
| unet-se-ms-s42 | 13.0 | 80.94 | 65.53 | 72.43 | 68.81 | 52.45 | 88.22 | 84.42 | 86.28 | 75.87 | 64.16 |
| unet-mff-se-ms-s42 | 13.0 | 81.51 | 67.74 | 69.32 | 68.52 | 52.12 | 87.33 | 86.50 | 86.91 | 76.86 | 64.49 |
| segformer-b3-ms-s42 | 3.0 | 80.87 | 66.85 | 67.60 | 67.22 | 50.63 | 86.69 | 86.29 | 86.49 | 76.20 | 63.41 |
| unet-rgb-s42 | 39.0 | 80.19 | 63.85 | 73.17 | 68.19 | 51.74 | 88.33 | 83.06 | 85.62 | 74.85 | 63.29 |
| unet-se-rgb-s42 | 39.0 | 80.89 | 66.12 | 70.08 | 68.04 | 51.56 | 87.46 | 85.32 | 86.37 | 76.01 | 63.79 |
| unet-mff-se-rgb-s42 | 31.0 | 80.34 | 65.07 | 69.63 | 67.28 | 50.69 | 87.22 | 84.72 | 85.95 | 75.36 | 63.02 |
| segformer-b3-rgb-s42 | 3.0 | 79.95 | 64.46 | 68.89 | 66.60 | 49.92 | 86.91 | 84.47 | 85.67 | 74.93 | 62.43 |

## Test: best_val_accuracy

| Job | Epoch | Accuracy % | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unet-ms-s42 | 15.0 | 81.50 | 69.70 | 64.12 | 66.79 | 50.14 | 85.79 | 88.60 | 87.17 | 77.27 | 63.70 |
| unet-se-ms-s42 | 36.0 | 81.36 | 67.39 | 69.32 | 68.34 | 51.90 | 87.30 | 86.28 | 86.79 | 76.66 | 64.28 |
| unet-mff-se-ms-s42 | 31.0 | 81.78 | 71.48 | 61.96 | 66.38 | 49.67 | 85.25 | 89.89 | 87.51 | 77.79 | 63.73 |
| segformer-b3-ms-s42 | 50.0 | 81.30 | 70.92 | 60.28 | 65.17 | 48.33 | 84.70 | 89.89 | 87.22 | 77.33 | 62.83 |
| unet-rgb-s42 | 16.0 | 80.70 | 69.88 | 58.87 | 63.91 | 46.96 | 84.20 | 89.63 | 86.83 | 76.72 | 61.84 |
| unet-se-rgb-s42 | 37.0 | 81.35 | 68.45 | 66.28 | 67.35 | 50.77 | 86.39 | 87.51 | 86.95 | 76.91 | 63.84 |
| unet-mff-se-rgb-s42 | 42.0 | 80.69 | 65.88 | 69.42 | 67.61 | 51.06 | 87.21 | 85.30 | 86.25 | 75.82 | 63.44 |
| segformer-b3-rgb-s42 | 18.0 | 81.19 | 70.57 | 60.38 | 65.08 | 48.23 | 84.70 | 89.70 | 87.13 | 77.20 | 62.71 |

[Queue status](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/suite_status.json) · [Run artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107)
