# 9. Learning-rate and class-weighting results

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](8-learning-rate-and-weighting-protocol.md) · [Next](10-first-frozen-unet-recipe.md)

**Experiment period:** 2026-10-08–09. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/protocol-lr-weighting-p10/SUMMARY.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/protocol-lr-weighting-p10). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/protocol-lr-weighting-p10/SUMMARY.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Lower LRs did not improve the prespecified small-data validation-loss selection. LR 3e-4 was retained. W1 increased Forest recall by 0.151685 and F1 by 0.033880 versus W0, while reducing Forest precision by 0.058519 and slightly reducing mIoU. Weighting changed the operating trade-off rather than solving generalization.

The first UNet-family matrix used LR 3e-4 and W1 weights [10, 16.015226643744583], with dense stride 8 and A1. Larger-data runs later changed sampling and epoch accounting explicitly.

## Recorded protocol, results and evidence

## Vanilla UNet-MS learning-rate and weighting ablations

Seed 42; fixed dense stride-8 sampling; existing A1; patience 10; maximum 60 epochs. Best checkpoints minimize their own validation focal loss.
LR selection uses validation loss. Weight selection compares Forest F1 at the loss-selected checkpoints; weighted loss values across W0/W1 are not directly comparable. Common unweighted focal loss and per-class contributions are logged. Test results do not enter selection.

| job | status | lr | best_epoch | best_step | val_loss | val_common_unweighted_focal_loss | val_precision_forest | val_recall_forest | val_f1_forest | val_iou_forest | val_mean_iou | val_precision_non_forest | val_recall_non_forest | val_f1_non_forest | val_iou_non_forest | gap_f1_forest | gap_loss | total_steps | runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr-3e-4 | completed | 0.0003 | 1 | 2360 | 0.097919 | 0.097919 | 0.562344 | 0.529051 | 0.54519 | 0.37475 | 0.583111 | 0.876755 | 0.890553 | 0.8836 | 0.791473 | 0.0821432 | -0.0083795 | 25960 | 5192.41 |
| lr-1e-4 | completed | 0.0001 | 1 | 2360 | 0.0992034 | 0.0992034 | 0.637742 | 0.38377 | 0.479184 | 0.315084 | 0.562273 | 0.851878 | 0.942055 | 0.8947 | 0.809463 | 0.153194 | -0.00653947 | 25960 | 5177.43 |
| lr-5e-5 | completed | 5e-05 | 1 | 2360 | 0.101777 | 0.101777 | 0.678978 | 0.325018 | 0.439604 | 0.281726 | 0.547484 | 0.842418 | 0.959153 | 0.897003 | 0.813242 | 0.189595 | -0.00452759 | 25960 | 5163.02 |
| weighting-W1 | completed | 0.0003 | 1 | 2360 | 0.107823 | 0.102763 | 0.503825 | 0.680735 | 0.57907 | 0.407529 | 0.582521 | 0.906399 | 0.8218 | 0.862029 | 0.757514 | 0.0850352 | -0.00807962 | 25960 | 5172.17 |

lr selection: `{"job": "lr-3e-4", "lr": 0.0003, "rule": "Lowest minimum validation focal loss (W0); ties by higher Forest F1 at that loss-selected checkpoint", "test_used": false, "best_validation": {"strategy": "baseline", "budget_epoch": 1, "sampling_epoch": 1.0, "total_optimizer_steps": 2360, "crop_exposures": 75520, "crops_this_epoch": 75520, "optimizer_steps_this_epoch": 2360, "learning_rate": 0.0003, "runtime_seconds": 492.050385, "train_loss": 0.10629855277059753, "train_accuracy": 0.8035366526485948, "train_f1_score": 0.6273329386105807, "train_precision": 0.6834558785727225, "train_recall": 0.579727777446469, "train_compute_iou": 0.610815409064298, "train_precision_non_forest": 0.8418624660421395, "train_precision_forest": 0.6834558785727225, "train_recall_non_forest": 0.8928505870852845, "train_recall_forest": 0.579727777446469, "train_f1_non_forest": 0.8666071840477197, "train_f1_forest": 0.6273329386105807, "train_iou_non_forest": 0.7646132672189153, "train_iou_forest": 0.4570175509096807, "train_mean_iou": 0.610815409064298, "train_dice_non_forest": 0.8666071840477197, "train_dice_forest": 0.6273329386105807, "train_mean_dice": 0.7469700613291502, "train_boundary_iou_non_forest": 0.09160513419961973, "train_boundary_iou_forest": 0.10586230480564873, "train_mean_boundary_iou": 0.09873371950263424, "train_labelled_pixels": 918506487, "train_epoch_seconds": 464.12288690000014, "train_ignored_pixels": 318813193, "train_all_ignored_batches": 0, "train_optimizer_steps": 2360, "train_max_cuda_memory_gib": 3.7761974334716797, "val_loss": 0.09791904986146462, "val_accuracy": 0.8146399680132794, "val_f1_score": 0.5451897554339459, "val_precision": 0.5623444681342892, "val_recall": 0.5290506927209158, "val_compute_iou": 0.5831114688138541, "val_precision_non_forest": 0.8767552660639708, "val_precision_forest": 0.5623444681342892, "val_recall_non_forest": 0.8905532204856766, "val_recall_forest": 0.5290506927209158, "val_f1_non_forest": 0.8836003807070625, "val_f1_forest": 0.5451897554339459, "val_iou_non_forest": 0.7914732013852562, "val_iou_forest": 0.374749736242452, "val_mean_iou": 0.5831114688138541, "val_dice_non_forest": 0.8836003807070625, "val_dice_forest": 0.5451897554339459, "val_mean_dice": 0.7143950680705042, "val_boundary_iou_non_forest": 0.08715572773368585, "val_boundary_iou_forest": 0.1037624401205268, "val_mean_boundary_iou": 0.09545908392710632, "val_labelled_pixels": 125427050, "val_ignored_pixels": 29762198, "val_all_ignored_batches": 7, "val_common_unweighted_focal_loss": 0.09791904962205208, "val_global_weighted_focal_loss": 0.09791904962205207, "val_focal_mean_non_forest": 0.059655950443065826, "val_focal_unweighted_contribution_non_forest": 0.04712857682975544, "val_focal_weighted_contribution_non_forest": 0.047128576829755436, "val_focal_pixels_non_forest": 99088160, "val_focal_mean_forest": 0.24186665309141847, "val_focal_unweighted_contribution_forest": 0.05079047279229665, "val_focal_weighted_contribution_forest": 0.05079047279229664, "val_focal_pixels_forest": 26338890, "gap_loss": -0.008379502909132919, "gap_f1_forest": 0.08214318317663483, "gap_iou_forest": 0.08226781466722871, "gap_mean_iou": 0.02770394025044387, "train_common_unweighted_focal_loss": 0.10629855151521002, "train_global_weighted_focal_loss": 0.10629855151521014, "train_focal_mean_non_forest": 0.06789797165033028, "train_focal_unweighted_contribution_non_forest": 0.048531017849178376, "train_focal_weighted_contribution_non_forest": 0.04853101784917857, "train_focal_pixels_non_forest": 656515263, "train_focal_mean_forest": 0.2025253121083207, "train_focal_unweighted_contribution_forest": 0.05776753366603165, "train_focal_weighted_contribution_forest": 0.05776753366603157, "train_focal_pixels_forest": 261991224, "gap_common_unweighted_focal_loss": -0.008379501893157934}}`

weighting selection: `{"job": "weighting-W1", "weighting": "W1", "rule": "Higher validation Forest F1 at each objective-loss-selected checkpoint; ties by higher mIoU then lower common unweighted validation focal loss; exact ties retain W0", "test_used": false, "W1_minus_W0_at_loss_selected_checkpoints": {"val_precision_forest": -0.05851909219735518, "val_recall_forest": 0.151684562257559, "val_f1_forest": 0.0338801322559934, "val_iou_forest": 0.032779024442704474, "val_mean_iou": -0.0005902954712249109, "val_precision_non_forest": 0.02964380709408898, "val_recall_non_forest": -0.06875353220808622, "val_f1_non_forest": -0.021571669197508303, "val_iou_non_forest": -0.03395961538515435, "val_common_unweighted_focal_loss": 0.004843753184542762}}`

### Weighting comparison at minimum-objective-loss checkpoints

| policy | val_loss | val_common_unweighted_focal_loss | val_precision_forest | val_recall_forest | val_f1_forest | val_iou_forest | val_mean_iou | val_precision_non_forest | val_recall_non_forest | val_f1_non_forest | val_iou_non_forest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W0 (reused lr-3e-4) | 0.097919 | 0.097919 | 0.562344 | 0.529051 | 0.54519 | 0.37475 | 0.583111 | 0.876755 | 0.890553 | 0.8836 | 0.791473 |
| W1 | 0.107823 | 0.102763 | 0.503825 | 0.680735 | 0.57907 | 0.407529 | 0.582521 | 0.906399 | 0.8218 | 0.862029 | 0.757514 |

W0 reuses the selected LR run with the identical full training configuration. W1 starts fresh from the same seed-42 initialization.
Convergence plots: `curves.png`; class contributions: `loss-contributions.png`. Full checkpoint metrics and last-epoch metrics are in `comparison.csv`.


## Supplementary saved figures

![curves](assets/Ablations/Sampling-Strategy/protocol-lr-weighting-p10/curves.png)
