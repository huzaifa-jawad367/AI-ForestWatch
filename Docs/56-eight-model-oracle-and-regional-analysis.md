# 56. Eight-model oracle and regional analysis

[Retraining plan](54-eight-model-latest-retraining-plan.md) · [Training and individual test results](55-eight-model-latest-retraining-results.md)

**Scheduled 2026-11-07.** Runs after all eight models complete 60 epochs and their validation-selected checkpoint probability maps are available.

Models: `unet-ms-s42`, `unet-se-ms-s42`, `unet-mff-se-ms-s42`, `segformer-b3-ms-s42`, `unet-rgb-s42`, `unet-se-rgb-s42`, `unet-mff-se-rgb-s42`, `segformer-b3-rgb-s42`.

## Fixed analysis protocol

- Evaluate all eight together, separately for minimum-validation-loss and maximum-validation-accuracy checkpoint policies. Do not mix policies or select epochs using test results.
- Compute validation first (116 sources / 464 crops), then test (117 sources / 468 crops), with four nonoverlapping 128×128 quadrants per 256×256 source. Pool valid pixels once; source label 0 remains ignored.
- The perfect-selector oracle uses the provided label to choose a correct model at each pixel when one exists. It is an **unrealizable upper-bound diagnostic**, including on test. It is not an inference-time model or an achieved deployment result.
- Also report every individual model, fixed majority vote (4/8 ties predict nonforest), and fixed uniform probability average at threshold 0.5. No model weights or thresholds are learned.
- Report accuracy; Forest/nonforest precision, recall, F1/Dice and IoU; mIoU; confusion counts; valid pixels and source support globally, per region and per tile. Undefined class metrics are NaN/—. Regions are filename prefixes, not verified geographic holdouts.
- Individual-model regional maxima are retrospective comparison references, not selected regional deployment policies. Small regional supports and previously inspected test data limit interpretation. Test results do not choose a model group, recipe, checkpoint policy or future gate.

[Analysis status](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/status.json) · [Pinned follow-up plan](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/plan.json)

## VAL — best_val_loss

| Method / model | Sources | Accuracy % | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unet-ms-s42 | 116 | 82.90 | 64.62 | 77.75 | 70.58 | 54.53 | 91.40 | 84.75 | 87.95 | 78.50 | 66.51 |
| unet-se-ms-s42 | 116 | 83.26 | 66.04 | 75.20 | 70.32 | 54.23 | 90.65 | 86.15 | 88.34 | 79.12 | 66.68 |
| unet-mff-se-ms-s42 | 116 | 83.50 | 67.30 | 72.79 | 69.94 | 53.77 | 89.96 | 87.33 | 88.63 | 79.58 | 66.67 |
| segformer-b3-ms-s42 | 116 | 83.39 | 67.36 | 71.83 | 69.53 | 53.29 | 89.66 | 87.53 | 88.59 | 79.51 | 66.40 |
| unet-rgb-s42 | 116 | 82.50 | 64.07 | 76.57 | 69.77 | 53.57 | 90.98 | 84.62 | 87.68 | 78.07 | 65.82 |
| unet-se-rgb-s42 | 116 | 82.95 | 65.76 | 73.81 | 69.55 | 53.32 | 90.19 | 86.23 | 88.16 | 78.83 | 66.08 |
| unet-mff-se-rgb-s42 | 116 | 82.76 | 65.13 | 74.56 | 69.53 | 53.29 | 90.39 | 85.70 | 87.98 | 78.54 | 65.92 |
| segformer-b3-rgb-s42 | 116 | 82.79 | 65.05 | 75.07 | 69.70 | 53.49 | 90.55 | 85.55 | 87.98 | 78.54 | 66.01 |
| oracle_perfect_selector | 116 | 90.78 | 80.48 | 85.88 | 83.10 | 71.08 | 94.82 | 92.54 | 93.67 | 88.08 | 79.58 |
| majority_vote_ties_nonforest | 116 | 83.88 | 67.80 | 74.03 | 70.78 | 54.77 | 90.38 | 87.41 | 88.87 | 79.97 | 67.37 |
| mean_probability_0p5 | 116 | 83.71 | 67.08 | 75.07 | 70.85 | 54.86 | 90.67 | 86.80 | 88.69 | 79.69 | 67.27 |

### Regional accuracy and oracle headroom

| Region | Tiles | Valid pixels | Best individual model by regional accuracy | Individual accuracy % | Majority % | Mean probability % | Oracle % | Oracle minus individual (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abbottabad | 6 | 233643 | segformer-b3-ms-s42 | 76.42 | 76.07 | 76.02 | 86.47 | 10.05 |
| battagram | 3 | 147192 | unet-mff-se-rgb-s42 | 86.75 | 86.35 | 86.10 | 95.18 | 8.43 |
| buner | 1 | 59831 | unet-se-rgb-s42 | 85.22 | 84.74 | 84.07 | 89.98 | 4.76 |
| chitral | 2 | 45975 | unet-ms-s42 | 97.62 | 97.62 | 97.62 | 98.14 | 0.51 |
| hangu | 6 | 258628 | segformer-b3-ms-s42 | 94.24 | 92.85 | 92.64 | 96.82 | 2.58 |
| haripur | 2 | 129895 | unet-mff-se-ms-s42 | 77.00 | 76.53 | 76.51 | 86.55 | 9.55 |
| karak | 6 | 309180 | unet-se-rgb-s42 | 90.25 | 90.06 | 89.92 | 94.72 | 4.47 |
| kohat | 10 | 459959 | unet-mff-se-ms-s42 | 85.81 | 85.96 | 85.85 | 91.98 | 6.17 |
| kohistan | 21 | 1173959 | unet-ms-s42 | 86.31 | 86.40 | 86.36 | 91.67 | 5.36 |
| lower_dir | 4 | 237451 | unet-mff-se-ms-s42 | 87.85 | 88.50 | 88.04 | 95.29 | 7.44 |
| malakand | 3 | 165967 | unet-mff-se-rgb-s42 | 74.12 | 71.48 | 70.49 | 86.22 | 12.10 |
| mansehra | 12 | 674433 | unet-se-ms-s42 | 79.38 | 79.48 | 79.42 | 85.61 | 6.23 |
| nowshehra | 1 | 21753 | unet-mff-se-ms-s42 | 99.16 | 99.16 | 99.16 | 99.16 | 0.00 |
| shangla | 5 | 183159 | unet-mff-se-ms-s42 | 74.81 | 73.55 | 73.12 | 86.77 | 11.96 |
| swat | 22 | 1018207 | unet-se-ms-s42 | 84.74 | 85.30 | 85.22 | 92.36 | 7.62 |
| tor_ghar | 2 | 84772 | segformer-b3-rgb-s42 | 80.42 | 77.45 | 77.40 | 89.41 | 8.99 |
| upper_dir | 10 | 503714 | unet-ms-s42 | 80.43 | 80.25 | 79.81 | 87.81 | 7.38 |

### Regional oracle segmentation metrics

| Region | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abbottabad | 84.00 | 85.53 | 84.76 | 73.55 | 88.47 | 87.20 | 87.83 | 78.30 | 75.93 |
| battagram | 83.24 | 80.02 | 81.60 | 68.92 | 96.94 | 97.51 | 97.22 | 94.60 | 81.76 |
| buner | 89.96 | 30.98 | 46.09 | 29.95 | 89.98 | 99.45 | 94.48 | 89.53 | 59.74 |
| chitral | 100.00 | 21.59 | 35.52 | 21.59 | 98.13 | 100.00 | 99.05 | 98.13 | 59.86 |
| hangu | 67.83 | 56.96 | 61.92 | 44.85 | 97.97 | 98.71 | 98.34 | 96.73 | 70.79 |
| haripur | 88.99 | 61.38 | 72.65 | 57.05 | 85.94 | 96.88 | 91.08 | 83.62 | 70.34 |
| karak | 98.40 | 52.23 | 68.24 | 51.79 | 94.49 | 99.90 | 97.12 | 94.40 | 73.09 |
| kohat | 77.37 | 59.09 | 67.01 | 50.38 | 93.70 | 97.24 | 95.43 | 91.27 | 70.83 |
| kohistan | 83.42 | 94.51 | 88.62 | 79.57 | 96.91 | 90.18 | 93.42 | 87.66 | 83.61 |
| lower_dir | 92.61 | 76.16 | 83.58 | 71.80 | 95.69 | 98.86 | 97.25 | 94.64 | 83.22 |
| malakand | 68.69 | 88.23 | 77.24 | 62.92 | 95.27 | 85.50 | 90.12 | 82.02 | 72.47 |
| mansehra | 70.59 | 71.81 | 71.20 | 55.27 | 90.66 | 90.15 | 90.41 | 82.49 | 68.88 |
| nowshehra | — | 0.00 | 0.00 | 0.00 | 99.16 | 100.00 | 99.58 | 99.16 | 49.58 |
| shangla | 82.06 | 91.76 | 86.64 | 76.43 | 91.93 | 82.39 | 86.90 | 76.83 | 76.63 |
| swat | 81.07 | 87.61 | 84.21 | 72.73 | 96.15 | 93.80 | 94.96 | 90.41 | 81.57 |
| tor_ghar | 82.96 | 99.00 | 90.28 | 82.28 | 98.78 | 79.94 | 88.37 | 79.16 | 80.72 |
| upper_dir | 78.53 | 97.53 | 87.00 | 77.00 | 97.85 | 80.82 | 88.52 | 79.41 | 78.20 |

![Region-by-model accuracy and Forest IoU](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_loss/val/regional_comparison.png)

[All per-region model metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_loss/val/per_region_metrics.csv) · [Per-source counts and metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_loss/val/per_tile_metrics.csv) · [Checkpoint/cache hashes](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_loss/val/input_manifest.json)

## VAL — best_val_accuracy

| Method / model | Sources | Accuracy % | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unet-ms-s42 | 116 | 83.98 | 69.84 | 69.10 | 69.47 | 53.22 | 88.97 | 89.31 | 89.14 | 80.41 | 66.81 |
| unet-se-ms-s42 | 116 | 83.94 | 68.40 | 72.68 | 70.48 | 54.41 | 89.99 | 87.97 | 88.97 | 80.13 | 67.27 |
| unet-mff-se-ms-s42 | 116 | 84.18 | 71.57 | 66.40 | 68.89 | 52.54 | 88.27 | 90.55 | 89.39 | 80.82 | 66.68 |
| segformer-b3-ms-s42 | 116 | 83.75 | 70.67 | 65.60 | 68.04 | 51.56 | 87.99 | 90.25 | 89.10 | 80.35 | 65.96 |
| unet-rgb-s42 | 116 | 83.32 | 70.17 | 63.95 | 66.92 | 50.28 | 87.48 | 90.26 | 88.85 | 79.94 | 65.11 |
| unet-se-rgb-s42 | 116 | 83.42 | 68.07 | 69.92 | 68.98 | 52.65 | 89.12 | 88.25 | 88.68 | 79.67 | 66.16 |
| unet-mff-se-rgb-s42 | 116 | 83.05 | 65.89 | 74.07 | 69.74 | 53.54 | 90.28 | 86.26 | 88.23 | 78.93 | 66.23 |
| segformer-b3-rgb-s42 | 116 | 83.76 | 71.10 | 64.77 | 67.79 | 51.27 | 87.77 | 90.57 | 89.15 | 80.42 | 65.84 |
| oracle_perfect_selector | 116 | 92.81 | 87.96 | 84.26 | 86.07 | 75.55 | 94.45 | 95.87 | 95.15 | 90.75 | 83.15 |
| majority_vote_ties_nonforest | 116 | 84.74 | 72.55 | 67.82 | 70.10 | 53.97 | 88.73 | 90.81 | 89.76 | 81.42 | 67.69 |
| mean_probability_0p5 | 116 | 84.87 | 72.26 | 69.21 | 70.70 | 54.68 | 89.13 | 90.48 | 89.80 | 81.49 | 68.09 |

### Regional accuracy and oracle headroom

| Region | Tiles | Valid pixels | Best individual model by regional accuracy | Individual accuracy % | Majority % | Mean probability % | Oracle % | Oracle minus individual (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abbottabad | 6 | 233643 | unet-se-ms-s42 | 76.34 | 76.87 | 76.60 | 88.58 | 12.25 |
| battagram | 3 | 147192 | unet-mff-se-rgb-s42 | 87.64 | 87.86 | 87.57 | 95.85 | 8.21 |
| buner | 1 | 59831 | unet-rgb-s42 | 86.04 | 84.95 | 85.10 | 90.76 | 4.72 |
| chitral | 2 | 45975 | unet-se-rgb-s42 | 97.63 | 97.62 | 97.62 | 98.50 | 0.87 |
| hangu | 6 | 258628 | unet-rgb-s42 | 95.18 | 94.16 | 93.65 | 97.49 | 2.31 |
| haripur | 2 | 129895 | unet-mff-se-ms-s42 | 76.50 | 75.45 | 75.73 | 87.19 | 10.69 |
| karak | 6 | 309180 | segformer-b3-rgb-s42 | 90.79 | 89.56 | 89.98 | 93.70 | 2.91 |
| kohat | 10 | 459959 | unet-ms-s42 | 87.88 | 86.81 | 86.75 | 92.52 | 4.64 |
| kohistan | 21 | 1173959 | unet-se-ms-s42 | 86.56 | 86.83 | 87.01 | 93.68 | 7.12 |
| lower_dir | 4 | 237451 | unet-ms-s42 | 89.05 | 87.39 | 87.20 | 94.50 | 5.45 |
| malakand | 3 | 165967 | unet-ms-s42 | 78.17 | 78.20 | 76.79 | 91.09 | 12.92 |
| mansehra | 12 | 674433 | segformer-b3-rgb-s42 | 80.71 | 79.70 | 80.12 | 89.03 | 8.32 |
| nowshehra | 1 | 21753 | unet-ms-s42 | 99.16 | 99.16 | 99.16 | 99.17 | 0.00 |
| shangla | 5 | 183159 | segformer-b3-ms-s42 | 76.48 | 76.01 | 76.91 | 91.20 | 14.72 |
| swat | 22 | 1018207 | segformer-b3-ms-s42 | 85.75 | 86.19 | 86.46 | 94.45 | 8.70 |
| tor_ghar | 2 | 84772 | unet-se-ms-s42 | 82.23 | 82.27 | 82.52 | 94.71 | 12.48 |
| upper_dir | 10 | 503714 | unet-mff-se-ms-s42 | 81.26 | 81.84 | 82.13 | 91.83 | 10.56 |

### Regional oracle segmentation metrics

| Region | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abbottabad | 89.76 | 83.58 | 86.56 | 76.30 | 87.76 | 92.51 | 90.07 | 81.94 | 79.12 |
| battagram | 92.66 | 74.91 | 82.85 | 70.72 | 96.24 | 99.08 | 97.64 | 95.39 | 83.05 |
| buner | 99.96 | 33.18 | 49.82 | 33.18 | 90.32 | 100.00 | 94.91 | 90.31 | 61.75 |
| chitral | 100.00 | 36.96 | 53.97 | 36.96 | 98.49 | 100.00 | 99.24 | 98.49 | 67.73 |
| hangu | 88.96 | 51.01 | 64.84 | 47.97 | 97.72 | 99.70 | 98.70 | 97.43 | 72.70 |
| haripur | 95.67 | 58.66 | 72.73 | 57.14 | 85.35 | 98.91 | 91.63 | 84.56 | 70.85 |
| karak | 98.44 | 42.68 | 59.54 | 42.39 | 93.46 | 99.92 | 96.58 | 93.39 | 67.89 |
| kohat | 91.53 | 50.43 | 65.03 | 48.18 | 92.60 | 99.25 | 95.81 | 91.96 | 70.07 |
| kohistan | 87.85 | 94.69 | 91.14 | 83.73 | 97.11 | 93.15 | 95.09 | 90.63 | 87.18 |
| lower_dir | 96.96 | 67.20 | 79.38 | 65.81 | 94.20 | 99.61 | 96.83 | 93.85 | 79.83 |
| malakand | 85.03 | 80.56 | 82.74 | 70.55 | 93.12 | 94.89 | 94.00 | 88.67 | 79.61 |
| mansehra | 81.42 | 72.18 | 76.52 | 61.97 | 91.17 | 94.57 | 92.84 | 86.64 | 74.31 |
| nowshehra | 100.00 | 0.55 | 1.09 | 0.55 | 99.17 | 100.00 | 99.58 | 99.17 | 49.86 |
| shangla | 90.84 | 90.28 | 90.56 | 82.75 | 91.51 | 92.01 | 91.76 | 84.77 | 83.76 |
| swat | 89.31 | 86.51 | 87.88 | 78.39 | 95.95 | 96.86 | 96.40 | 93.06 | 85.72 |
| tor_ghar | 91.19 | 98.91 | 94.89 | 90.28 | 98.83 | 90.57 | 94.52 | 89.61 | 89.94 |
| upper_dir | 85.70 | 96.58 | 90.82 | 83.18 | 97.29 | 88.41 | 92.64 | 86.29 | 84.73 |

![Region-by-model accuracy and Forest IoU](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_accuracy/val/regional_comparison.png)

[All per-region model metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_accuracy/val/per_region_metrics.csv) · [Per-source counts and metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_accuracy/val/per_tile_metrics.csv) · [Checkpoint/cache hashes](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_accuracy/val/input_manifest.json)

## TEST — best_val_loss

| Method / model | Sources | Accuracy % | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unet-ms-s42 | 117 | 80.98 | 64.90 | 75.08 | 69.62 | 53.40 | 89.11 | 83.40 | 86.16 | 75.68 | 64.54 |
| unet-se-ms-s42 | 117 | 80.94 | 65.53 | 72.43 | 68.81 | 52.45 | 88.22 | 84.42 | 86.28 | 75.87 | 64.16 |
| unet-mff-se-ms-s42 | 117 | 81.51 | 67.74 | 69.32 | 68.52 | 52.12 | 87.33 | 86.50 | 86.91 | 76.86 | 64.49 |
| segformer-b3-ms-s42 | 117 | 80.87 | 66.85 | 67.60 | 67.22 | 50.63 | 86.69 | 86.29 | 86.49 | 76.20 | 63.41 |
| unet-rgb-s42 | 117 | 80.19 | 63.85 | 73.17 | 68.19 | 51.74 | 88.33 | 83.06 | 85.62 | 74.85 | 63.29 |
| unet-se-rgb-s42 | 117 | 80.89 | 66.12 | 70.08 | 68.04 | 51.56 | 87.46 | 85.32 | 86.37 | 76.01 | 63.79 |
| unet-mff-se-rgb-s42 | 117 | 80.34 | 65.07 | 69.63 | 67.28 | 50.69 | 87.22 | 84.72 | 85.95 | 75.36 | 63.02 |
| segformer-b3-rgb-s42 | 117 | 79.95 | 64.46 | 68.89 | 66.60 | 49.92 | 86.91 | 84.47 | 85.67 | 74.93 | 62.43 |
| oracle_perfect_selector | 117 | 90.32 | 82.28 | 84.95 | 83.60 | 71.82 | 93.76 | 92.52 | 93.14 | 87.16 | 79.49 |
| majority_vote_ties_nonforest | 117 | 81.76 | 68.26 | 69.46 | 68.85 | 52.50 | 87.42 | 86.79 | 87.10 | 77.16 | 64.83 |
| mean_probability_0p5 | 117 | 81.65 | 67.52 | 70.85 | 69.14 | 52.84 | 87.83 | 86.06 | 86.94 | 76.90 | 64.87 |

### Regional accuracy and oracle headroom

| Region | Tiles | Valid pixels | Best individual model by regional accuracy | Individual accuracy % | Majority % | Mean probability % | Oracle % | Oracle minus individual (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abbottabad | 2 | 53722 | segformer-b3-ms-s42 | 73.04 | 72.63 | 72.65 | 82.03 | 8.99 |
| battagram | 5 | 252033 | unet-ms-s42 | 81.89 | 81.77 | 81.10 | 90.14 | 8.25 |
| buner | 5 | 180138 | unet-rgb-s42 | 79.33 | 76.31 | 75.77 | 89.58 | 10.25 |
| chitral | 10 | 590828 | unet-ms-s42 | 84.69 | 84.18 | 84.22 | 90.38 | 5.69 |
| hangu | 3 | 67021 | unet-mff-se-ms-s42 | 91.83 | 82.81 | 81.74 | 94.95 | 3.12 |
| haripur | 4 | 240691 | unet-se-ms-s42 | 89.14 | 88.93 | 88.85 | 93.92 | 4.78 |
| karak | 8 | 446010 | unet-mff-se-ms-s42 | 91.43 | 91.32 | 91.10 | 96.82 | 5.39 |
| kohat | 10 | 442637 | unet-se-rgb-s42 | 80.39 | 79.94 | 80.08 | 90.54 | 10.15 |
| kohistan | 17 | 885962 | unet-mff-se-ms-s42 | 85.11 | 84.79 | 84.82 | 91.63 | 6.52 |
| lower_dir | 3 | 102770 | unet-ms-s42 | 89.69 | 89.15 | 89.09 | 92.45 | 2.77 |
| malakand | 3 | 129185 | unet-ms-s42 | 92.89 | 92.41 | 92.13 | 95.74 | 2.85 |
| mansehra | 14 | 684223 | unet-mff-se-ms-s42 | 77.75 | 77.59 | 77.49 | 88.37 | 10.62 |
| nowshehra | 3 | 119800 | unet-rgb-s42 | 76.80 | 76.54 | 77.02 | 89.78 | 12.99 |
| shangla | 2 | 114212 | unet-mff-se-ms-s42 | 84.97 | 81.77 | 80.92 | 91.27 | 6.30 |
| swat | 10 | 482192 | unet-mff-se-ms-s42 | 83.42 | 83.21 | 83.17 | 90.16 | 6.74 |
| upper_dir | 18 | 841578 | unet-ms-s42 | 73.71 | 73.15 | 72.99 | 85.24 | 11.53 |

### Regional oracle segmentation metrics

| Region | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abbottabad | 98.77 | 33.37 | 49.88 | 33.23 | 80.36 | 99.85 | 89.05 | 80.26 | 56.74 |
| battagram | 80.14 | 89.13 | 84.39 | 73.00 | 95.13 | 90.57 | 92.79 | 86.56 | 79.78 |
| buner | 96.40 | 72.05 | 82.46 | 70.16 | 87.26 | 98.61 | 92.59 | 86.20 | 78.18 |
| chitral | 82.06 | 87.80 | 84.83 | 73.66 | 94.44 | 91.52 | 92.96 | 86.85 | 80.25 |
| hangu | 45.71 | 69.51 | 55.15 | 38.07 | 98.54 | 96.14 | 97.32 | 94.79 | 66.43 |
| haripur | 95.42 | 65.21 | 77.47 | 63.23 | 93.73 | 99.40 | 96.48 | 93.21 | 78.22 |
| karak | 88.14 | 88.91 | 88.52 | 79.41 | 98.22 | 98.09 | 98.15 | 96.38 | 87.89 |
| kohat | 94.37 | 60.83 | 73.98 | 58.70 | 89.90 | 98.97 | 94.22 | 89.07 | 73.88 |
| kohistan | 82.72 | 90.58 | 86.47 | 76.17 | 95.89 | 92.07 | 93.94 | 88.57 | 82.37 |
| lower_dir | 94.74 | 41.16 | 57.39 | 40.24 | 92.33 | 99.68 | 95.86 | 92.05 | 66.15 |
| malakand | 94.95 | 72.29 | 82.08 | 69.61 | 95.83 | 99.40 | 97.58 | 95.28 | 82.45 |
| mansehra | 80.65 | 86.36 | 83.41 | 71.54 | 92.76 | 89.39 | 91.04 | 83.56 | 77.55 |
| nowshehra | 77.57 | 92.24 | 84.27 | 72.82 | 96.44 | 88.75 | 92.43 | 85.93 | 79.38 |
| shangla | 66.83 | 87.97 | 75.95 | 61.23 | 97.63 | 91.89 | 94.67 | 89.88 | 75.55 |
| swat | 79.81 | 89.02 | 84.16 | 72.65 | 95.21 | 90.64 | 92.86 | 86.68 | 79.67 |
| upper_dir | 80.38 | 89.43 | 84.67 | 73.41 | 90.24 | 81.74 | 85.78 | 75.10 | 74.25 |

![Region-by-model accuracy and Forest IoU](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_loss/test/regional_comparison.png)

[All per-region model metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_loss/test/per_region_metrics.csv) · [Per-source counts and metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_loss/test/per_tile_metrics.csv) · [Checkpoint/cache hashes](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_loss/test/input_manifest.json)

## TEST — best_val_accuracy

| Method / model | Sources | Accuracy % | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unet-ms-s42 | 117 | 81.50 | 69.70 | 64.12 | 66.79 | 50.14 | 85.79 | 88.60 | 87.17 | 77.27 | 63.70 |
| unet-se-ms-s42 | 117 | 81.36 | 67.39 | 69.32 | 68.34 | 51.90 | 87.30 | 86.28 | 86.79 | 76.66 | 64.28 |
| unet-mff-se-ms-s42 | 117 | 81.78 | 71.48 | 61.96 | 66.38 | 49.67 | 85.25 | 89.89 | 87.51 | 77.79 | 63.73 |
| segformer-b3-ms-s42 | 117 | 81.30 | 70.92 | 60.28 | 65.17 | 48.33 | 84.70 | 89.89 | 87.22 | 77.33 | 62.83 |
| unet-rgb-s42 | 117 | 80.70 | 69.88 | 58.87 | 63.91 | 46.96 | 84.20 | 89.63 | 86.83 | 76.72 | 61.84 |
| unet-se-rgb-s42 | 117 | 81.35 | 68.45 | 66.28 | 67.35 | 50.77 | 86.39 | 87.51 | 86.95 | 76.91 | 63.84 |
| unet-mff-se-rgb-s42 | 117 | 80.69 | 65.88 | 69.42 | 67.61 | 51.06 | 87.21 | 85.30 | 86.25 | 75.82 | 63.44 |
| segformer-b3-rgb-s42 | 117 | 81.19 | 70.57 | 60.38 | 65.08 | 48.23 | 84.70 | 89.70 | 87.13 | 77.20 | 62.71 |
| oracle_perfect_selector | 117 | 92.03 | 89.27 | 82.43 | 85.72 | 75.00 | 93.03 | 95.95 | 94.47 | 89.52 | 82.26 |
| majority_vote_ties_nonforest | 117 | 82.37 | 72.81 | 62.66 | 67.36 | 50.78 | 85.56 | 90.43 | 87.93 | 78.45 | 64.62 |
| mean_probability_0p5 | 117 | 82.51 | 72.35 | 64.32 | 68.10 | 51.63 | 86.04 | 89.95 | 87.95 | 78.49 | 65.06 |

### Regional accuracy and oracle headroom

| Region | Tiles | Valid pixels | Best individual model by regional accuracy | Individual accuracy % | Majority % | Mean probability % | Oracle % | Oracle minus individual (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abbottabad | 2 | 53722 | unet-mff-se-ms-s42 | 73.70 | 72.92 | 73.02 | 81.17 | 7.47 |
| battagram | 5 | 252033 | unet-mff-se-ms-s42 | 83.55 | 83.29 | 83.42 | 94.06 | 10.51 |
| buner | 5 | 180138 | segformer-b3-rgb-s42 | 78.00 | 74.16 | 75.47 | 90.13 | 12.13 |
| chitral | 10 | 590828 | unet-se-rgb-s42 | 84.97 | 85.00 | 85.08 | 91.28 | 6.31 |
| hangu | 3 | 67021 | segformer-b3-ms-s42 | 94.62 | 91.18 | 91.73 | 98.08 | 3.46 |
| haripur | 4 | 240691 | unet-se-rgb-s42 | 88.64 | 88.49 | 88.57 | 94.27 | 5.63 |
| karak | 8 | 446010 | unet-rgb-s42 | 91.63 | 91.52 | 91.71 | 96.86 | 5.23 |
| kohat | 10 | 442637 | unet-se-rgb-s42 | 80.96 | 78.90 | 79.30 | 88.01 | 7.05 |
| kohistan | 17 | 885962 | unet-mff-se-ms-s42 | 85.35 | 85.30 | 85.50 | 94.15 | 8.81 |
| lower_dir | 3 | 102770 | unet-mff-se-ms-s42 | 90.22 | 89.91 | 89.86 | 92.59 | 2.37 |
| malakand | 3 | 129185 | unet-se-ms-s42 | 92.29 | 92.65 | 92.86 | 96.75 | 4.46 |
| mansehra | 14 | 684223 | unet-mff-se-ms-s42 | 77.73 | 78.10 | 78.26 | 90.98 | 13.25 |
| nowshehra | 3 | 119800 | unet-rgb-s42 | 78.72 | 76.58 | 76.92 | 91.11 | 12.40 |
| shangla | 2 | 114212 | unet-mff-se-ms-s42 | 86.16 | 84.13 | 83.98 | 93.30 | 7.14 |
| swat | 10 | 482192 | unet-mff-se-ms-s42 | 84.81 | 85.07 | 84.85 | 93.13 | 8.31 |
| upper_dir | 18 | 841578 | unet-ms-s42 | 73.92 | 74.07 | 73.96 | 88.61 | 14.68 |

### Regional oracle segmentation metrics

| Region | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abbottabad | 98.22 | 30.29 | 46.30 | 30.12 | 79.63 | 99.80 | 88.58 | 79.50 | 54.81 |
| battagram | 89.95 | 90.24 | 90.09 | 81.98 | 95.83 | 95.70 | 95.76 | 91.87 | 86.92 |
| buner | 98.63 | 71.97 | 83.22 | 71.26 | 87.33 | 99.49 | 93.01 | 86.93 | 79.10 |
| chitral | 86.00 | 85.44 | 85.72 | 75.00 | 93.59 | 93.86 | 93.72 | 88.19 | 81.59 |
| hangu | 92.45 | 62.12 | 74.31 | 59.12 | 98.26 | 99.76 | 99.00 | 98.03 | 78.57 |
| haripur | 95.84 | 67.21 | 79.01 | 65.31 | 94.07 | 99.44 | 96.68 | 93.58 | 79.44 |
| karak | 98.19 | 78.69 | 87.37 | 77.57 | 96.70 | 99.77 | 98.21 | 96.48 | 87.02 |
| kohat | 99.78 | 45.87 | 62.84 | 45.82 | 86.68 | 99.97 | 92.85 | 86.65 | 66.24 |
| kohistan | 89.61 | 90.72 | 90.16 | 82.09 | 96.09 | 95.59 | 95.84 | 92.01 | 87.05 |
| lower_dir | 99.98 | 39.97 | 57.11 | 39.97 | 92.21 | 100.00 | 95.94 | 92.20 | 66.09 |
| malakand | 99.63 | 76.18 | 86.34 | 75.96 | 96.41 | 99.96 | 98.15 | 96.37 | 86.17 |
| mansehra | 88.73 | 84.05 | 86.33 | 75.94 | 92.05 | 94.54 | 93.28 | 87.40 | 81.67 |
| nowshehra | 86.95 | 82.43 | 84.63 | 73.35 | 92.74 | 94.78 | 93.75 | 88.24 | 80.80 |
| shangla | 76.04 | 83.58 | 79.63 | 66.16 | 96.89 | 95.11 | 95.99 | 92.29 | 79.23 |
| swat | 88.48 | 88.04 | 88.26 | 78.99 | 95.04 | 95.24 | 95.14 | 90.73 | 84.86 |
| upper_dir | 87.36 | 87.67 | 87.52 | 77.80 | 89.66 | 89.39 | 89.52 | 81.03 | 79.42 |

![Region-by-model accuracy and Forest IoU](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_accuracy/test/regional_comparison.png)

[All per-region model metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_accuracy/test/per_region_metrics.csv) · [Per-source counts and metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_accuracy/test/per_tile_metrics.csv) · [Checkpoint/cache hashes](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/best_val_accuracy/test/input_manifest.json)
