# UNet-MS sampling ablation — seed 42

Live results; pending/running rows are not final conclusions. Best means minimum validation focal loss.

Budget epoch = one reference epoch's optimizer updates. Loss gap = val − train; F1/IoU gaps = train − val.

| strategy | status | best_epoch | best_step | best_val_loss | best_val_f1_forest | best_val_iou_forest | best_val_mean_iou | best_val_boundary_iou_forest | best_gap_f1_forest | total_optimizer_steps | crop_exposures | runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | not scheduled | — | — | — | — | — | — | — | — | — | — | — |
| random-32 | running | — | — | — | — | — | — | — | — | — | — | — |
| random-16 | pending | — | — | — | — | — | — | — | — | — | — | — |
| random-8 | pending | — | — | — | — | — | — | — | — | — | — | — |
