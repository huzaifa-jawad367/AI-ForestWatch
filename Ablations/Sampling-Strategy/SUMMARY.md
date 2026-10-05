# UNet-MS sampling ablation — seed 42

Live results; pending/running rows are not final conclusions. Best means minimum validation focal loss.

Budget epoch = one reference epoch's optimizer updates. Loss gap = val − train; F1/IoU gaps = train − val.

| strategy | status | best_epoch | best_step | best_val_loss | best_val_f1_forest | best_val_iou_forest | best_val_mean_iou | best_val_boundary_iou_forest | best_gap_f1_forest | total_optimizer_steps | crop_exposures | runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | running | 1 | 2360 | 0.0979 | 0.5452 | 0.3747 | 0.5831 | 0.1038 | 0.0821 | 2360 | 75520 | 475.8185 |
| random-32 | pending | — | — | — | — | — | — | — | — | — | — | — |
| random-16 | pending | — | — | — | — | — | — | — | — | — | — | — |
| random-8 | pending | — | — | — | — | — | — | — | — | — | — | — |

Latest shared observed update budget: 2,360 steps (among 1 started strategies).

| strategy | step | train loss | val loss | train Forest F1 | val Forest F1 | val Forest IoU | val mIoU | val Forest Boundary IoU | F1 gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 2360 | 0.1063 | 0.0979 | 0.6273 | 0.5452 | 0.3747 | 0.5831 | 0.1038 | 0.0821 |
