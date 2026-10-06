# UNet-MS sampling ablation — seed 42

Suite interrupted at user request. Random-8 has complete validation through budget epoch 46; its resumable last checkpoint is epoch 46. Best means minimum validation focal loss.

Budget epoch = one reference epoch's optimizer updates. Loss gap = val − train; F1/IoU gaps = train − val.

| strategy | status | best_epoch | best_step | best_val_loss | best_val_f1_forest | best_val_iou_forest | best_val_mean_iou | best_val_boundary_iou_forest | best_gap_f1_forest | total_optimizer_steps | crop_exposures | runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | not scheduled | — | — | — | — | — | — | — | — | — | — | — |
| random-32 | completed | 1 | 2360 | 0.0975 | 0.5262 | 0.3570 | 0.5804 | 0.1027 | 0.1067 | 120360 | 3851520 | 23912.6076 |
| random-16 | completed | 1 | 2360 | 0.0973 | 0.5532 | 0.3823 | 0.5938 | 0.1054 | 0.0760 | 120360 | 3851520 | 11502.6550 |
| random-8 | interrupted | 4 | 9440 | 0.0990 | 0.5237 | 0.3547 | 0.5811 | 0.1304 | 0.1929 | 108560 | 3473920 | 22538.7774 |

Latest shared observed update budget: 108,560 steps (among 3 started strategies).

| strategy | step | train loss | val loss | train Forest F1 | val Forest F1 | val Forest IoU | val mIoU | val Forest Boundary IoU | F1 gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random-32 | 108560 | 0.0393 | 0.1719 | 0.8876 | 0.4881 | 0.3228 | 0.5593 | 0.1407 | 0.3995 |
| random-16 | 108560 | 0.0387 | 0.1868 | 0.8892 | 0.4761 | 0.3124 | 0.5521 | 0.1454 | 0.4131 |
| random-8 | 108560 | 0.0384 | 0.1764 | 0.8900 | 0.4947 | 0.3287 | 0.5609 | 0.1476 | 0.3953 |
