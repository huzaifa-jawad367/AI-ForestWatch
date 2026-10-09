# Vanilla UNet-MS learning-rate and weighting ablations

Seed 42; fixed dense stride-8 sampling; existing A1; patience 10; maximum 60 epochs. Best checkpoints minimize their own validation focal loss.
LR selection uses validation loss. Weight selection compares Forest F1 at the loss-selected checkpoints; weighted loss values across W0/W1 are not directly comparable. Common unweighted focal loss and per-class contributions are logged. Test results do not enter selection.

| job | status | lr | best_epoch | best_step | val_loss | val_common_unweighted_focal_loss | val_precision_forest | val_recall_forest | val_f1_forest | val_iou_forest | val_mean_iou | val_precision_non_forest | val_recall_non_forest | val_f1_non_forest | val_iou_non_forest | gap_f1_forest | gap_loss | total_steps | runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr-3e-4 | running | 0.0003 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| lr-1e-4 | pending | 0.0001 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| lr-5e-5 | pending | 5e-05 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

W0 reuses the selected LR run with the identical full training configuration. W1 starts fresh from the same seed-42 initialization.
Convergence plots: `curves.png`; class contributions: `loss-contributions.png`. Full checkpoint metrics and last-epoch metrics are in `comparison.csv`.
