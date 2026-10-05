# UNet-MS sampling ablation — seed 42

**Active suite:** [Random-32 → Random-16 → Random-8, maximum sampling budgets, patience 50](max-sampling-p50/SUMMARY.md).
This earlier suite was interrupted and its baseline checkpoints were preserved.

Live results; pending/running rows are not final conclusions. Best means minimum validation focal loss.

Budget epoch = one reference epoch's optimizer updates. Loss gap = val − train; F1/IoU gaps = train − val.

| strategy | status | best_epoch | best_step | best_val_loss | best_val_f1_forest | best_val_iou_forest | best_val_mean_iou | best_val_boundary_iou_forest | best_gap_f1_forest | total_optimizer_steps | crop_exposures | runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | interrupted | 1 | 2360 | 0.0979 | 0.5452 | 0.3747 | 0.5831 | 0.1038 | 0.0821 | 7080 | 226560 | 1412.0810 |
| random-32 | pending | — | — | — | — | — | — | — | — | — | — | — |
| random-16 | pending | — | — | — | — | — | — | — | — | — | — | — |
| random-8 | pending | — | — | — | — | — | — | — | — | — | — | — |

Latest shared observed update budget: 7,080 steps (among 1 started strategies).

| strategy | step | train loss | val loss | train Forest F1 | val Forest F1 | val Forest IoU | val mIoU | val Forest Boundary IoU | F1 gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 7080 | 0.0926 | 0.1060 | 0.6979 | 0.5203 | 0.3516 | 0.5771 | 0.1059 | 0.1776 |
