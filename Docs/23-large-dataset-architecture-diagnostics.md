# 23. Larger-dataset architecture diagnostics

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](22-leakfree-experiment-b-results.md) · [Next](24-shared-error-inspection-notes.md)

**Experiment period:** 2026-10-17. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/REPORT.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/REPORT.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

All 27 checkpoint-policy validation reevaluations reproduced their recorded loss/F1/IoU. Evaluation-mode train measurements avoided conflating dropout/augmentation with generalization gaps. Shared errors identify difficult sources, not verified annotation mistakes.

The targeted dropout comparison was followed by source/mask auditing, tiny-data fitting and validation PR analysis; none of these alone establishes a dataset ceiling.

## Recorded protocol, results and evidence

### Architecture diagnostics and targeted follow-up

RGB reproduction and SegFormer B3 extension: [experiment report and diagnostics](35-rgb-ms-and-segformer-b3-results.md).

The current variants are slightly behind Vanilla UNet under the frozen recipe; this does not establish an architectural or dataset performance ceiling. Across three seeds, mean test Forest IoU is 0.5278 for UNet, 0.5220 for SE, and 0.5206 for MFF+SE. Test results are descriptive and are not used to choose the follow-up.

Implementation findings: MFF compresses every fused skip to 64 channels, whereas Vanilla skips have 64/128/256/512 channels. SE-only uses encoder SE; MFF+SE uses encoder and decoder SE. Consequently, their comparison does not isolate fusion alone. All use dropout 0.6 at several stages. Whether that regularization limits fitting is a hypothesis, not an established cause. Online augmented training metrics cannot directly establish an evaluation-mode train–validation gap.

All diagnostics below preserve the frozen 929/116/117 split and use four nonoverlapping 128x128 quadrants per source tile, threshold 0.50, unknown-label masking, FP32, and pooled valid pixels. Training and validation diagnostics use each model's training preprocessing. No dataset files or checkpoints are edited.

#### Historical model comparison

Model 69 is evaluated on the same 117 complete test tiles (468 crops), retaining raw 18-channel float32 input with no standardization/clipping. Its training source membership is unknown, so contamination cannot be excluded; this is a descriptive reference, not a controlled architecture comparison. All losses below use the common Experiment B W1 focal evaluation objective. Historical training loss and epoch cannot be recovered from a bare state dict.

| Model | Forest P | Forest R | Forest F1 | Forest IoU | Nonforest P | Nonforest R | Nonforest F1 | Nonforest IoU | mIoU | Accuracy | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical model 69 | 0.7083 | 0.5853 | 0.6409 | 0.4716 | 0.8417 | 0.9014 | 0.8705 | 0.7707 | 0.6212 | 0.8097 | 0.2458 |
| UNet, mean of 3 seeds | 0.6619 | 0.7230 | 0.6909 | 0.5278 | 0.8823 | 0.8488 | 0.8652 | 0.7624 | 0.6451 | 0.8123 | 0.1124 |
| UNetSE, mean of 3 seeds | 0.6506 | 0.7254 | 0.6859 | 0.5220 | 0.8822 | 0.8407 | 0.8609 | 0.7558 | 0.6389 | 0.8072 | 0.1143 |
| UNetMFFSE, mean of 3 seeds | 0.6614 | 0.7104 | 0.6847 | 0.5206 | 0.8780 | 0.8511 | 0.8642 | 0.7609 | 0.6408 | 0.8102 | 0.1137 |

Model 69 checkpoint SHA-256: `0f7d4353e1507e93ee8b835c0da4a734c99288a4abdf43164369adf5be3aecd8`. Detailed metrics, common unweighted focal loss, and confusion counts: [legacy_comparison.csv](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/legacy_comparison.csv).

#### Training performance with dropout and augmentation disabled

All 929 training sources (3,716 quadrants) are evaluated with `model.eval()` and deterministic input. Both selected and final checkpoints are evaluated. Validation columns use the recorded full validation at the exact same optimizer step. Positive F1/IoU gap means train exceeds validation; positive loss gap means validation loss exceeds train.

| Run | Checkpoint | Epoch | Train loss | Val loss | Train Forest F1 | Val Forest F1 | F1 gap | Train Forest IoU | Val Forest IoU | IoU gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vanilla-unet-ms-s42 | best_val_loss | 24.0000 | 0.0996 | 0.1009 | 0.7099 | 0.7069 | 0.0030 | 0.5503 | 0.5467 | 0.0036 |
| vanilla-unet-ms-s42 | last | 34.0000 | 0.0976 | 0.1028 | 0.7156 | 0.7050 | 0.0106 | 0.5572 | 0.5444 | 0.0128 |
| vanilla-unet-ms-s123 | best_val_loss | 32.0000 | 0.0984 | 0.1011 | 0.7104 | 0.7035 | 0.0068 | 0.5508 | 0.5427 | 0.0082 |
| vanilla-unet-ms-s123 | last | 42.0000 | 0.0958 | 0.1045 | 0.7224 | 0.7031 | 0.0193 | 0.5654 | 0.5422 | 0.0233 |
| vanilla-unet-ms-s2024 | best_val_loss | 29.0000 | 0.0981 | 0.1003 | 0.7135 | 0.7067 | 0.0068 | 0.5546 | 0.5464 | 0.0082 |
| vanilla-unet-ms-s2024 | last | 39.0000 | 0.0957 | 0.1012 | 0.7244 | 0.7071 | 0.0173 | 0.5679 | 0.5469 | 0.0210 |
| unet-se-ms-s42 | best_val_loss | 13.0000 | 0.1017 | 0.1017 | 0.6994 | 0.7040 | -0.0046 | 0.5378 | 0.5432 | -0.0054 |
| unet-se-ms-s42 | last | 23.0000 | 0.0987 | 0.1036 | 0.7149 | 0.6988 | 0.0161 | 0.5563 | 0.5371 | 0.0192 |
| unet-se-ms-s123 | best_val_loss | 16.0000 | 0.1007 | 0.1010 | 0.7066 | 0.7035 | 0.0031 | 0.5463 | 0.5426 | 0.0037 |
| unet-se-ms-s123 | last | 26.0000 | 0.0977 | 0.1026 | 0.7181 | 0.7039 | 0.0143 | 0.5602 | 0.5431 | 0.0172 |
| unet-se-ms-s2024 | best_val_loss | 14.0000 | 0.1015 | 0.1013 | 0.7022 | 0.7056 | -0.0034 | 0.5410 | 0.5451 | -0.0041 |
| unet-se-ms-s2024 | last | 24.0000 | 0.0982 | 0.1037 | 0.7168 | 0.6992 | 0.0177 | 0.5586 | 0.5375 | 0.0211 |
| unet-mff-se-ms-s42 | best_val_loss | 8.0000 | 0.1033 | 0.1014 | 0.6954 | 0.7037 | -0.0084 | 0.5330 | 0.5429 | -0.0099 |
| unet-mff-se-ms-s42 | last | 18.0000 | 0.1006 | 0.1046 | 0.7049 | 0.6929 | 0.0119 | 0.5442 | 0.5301 | 0.0141 |
| unet-mff-se-ms-s123 | best_val_loss | 14.0000 | 0.1019 | 0.1009 | 0.7026 | 0.7068 | -0.0042 | 0.5416 | 0.5466 | -0.0050 |
| unet-mff-se-ms-s123 | last | 24.0000 | 0.0985 | 0.1036 | 0.7154 | 0.7034 | 0.0120 | 0.5568 | 0.5425 | 0.0144 |
| unet-mff-se-ms-s2024 | best_val_loss | 10.0000 | 0.1022 | 0.1025 | 0.6984 | 0.6999 | -0.0015 | 0.5366 | 0.5384 | -0.0017 |
| unet-mff-se-ms-s2024 | last | 20.0000 | 0.0994 | 0.1049 | 0.7150 | 0.7021 | 0.0129 | 0.5564 | 0.5410 | 0.0154 |

Per-class precision, recall, IoU, common unweighted loss, and focal contributions: [train_eval.csv](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/train_eval.csv).

#### Saved checkpoint policies on validation

All three already-saved policies are reloaded and evaluated on all 116 validation sources (464 quadrants). These comparisons do not change the original minimum-loss selection rule, and no alternative-policy test evaluation is used for selection.

| Run | Policy | Epoch | Step | Val loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vanilla-unet-ms-s42 | best_val_loss | 24.0000 | 11160.0000 | 0.1009 | 0.6465 | 0.7798 | 0.7069 | 0.5467 | 0.6660 |
| vanilla-unet-ms-s42 | best_val_forest_iou | 32.0000 | 14880.0000 | 0.1015 | 0.6696 | 0.7531 | 0.7089 | 0.5490 | 0.6727 |
| vanilla-unet-ms-s42 | best_val_miou | 32.0000 | 14880.0000 | 0.1015 | 0.6696 | 0.7531 | 0.7089 | 0.5490 | 0.6727 |
| vanilla-unet-ms-s123 | best_val_loss | 32.0000 | 14880.0000 | 0.1011 | 0.6767 | 0.7326 | 0.7035 | 0.5427 | 0.6704 |
| vanilla-unet-ms-s123 | best_val_forest_iou | 36.0000 | 16740.0000 | 0.1028 | 0.6478 | 0.7786 | 0.7072 | 0.5470 | 0.6665 |
| vanilla-unet-ms-s123 | best_val_miou | 32.0000 | 14880.0000 | 0.1011 | 0.6767 | 0.7326 | 0.7035 | 0.5427 | 0.6704 |
| vanilla-unet-ms-s2024 | best_val_loss | 29.0000 | 13485.0000 | 0.1003 | 0.6636 | 0.7556 | 0.7067 | 0.5464 | 0.6699 |
| vanilla-unet-ms-s2024 | best_val_forest_iou | 34.0000 | 15810.0000 | 0.1016 | 0.6748 | 0.7448 | 0.7081 | 0.5481 | 0.6733 |
| vanilla-unet-ms-s2024 | best_val_miou | 34.0000 | 15810.0000 | 0.1016 | 0.6748 | 0.7448 | 0.7081 | 0.5481 | 0.6733 |
| unet-se-ms-s42 | best_val_loss | 13.0000 | 6045.0000 | 0.1017 | 0.6527 | 0.7640 | 0.7040 | 0.5432 | 0.6655 |
| unet-se-ms-s42 | best_val_forest_iou | 13.0000 | 6045.0000 | 0.1017 | 0.6527 | 0.7640 | 0.7040 | 0.5432 | 0.6655 |
| unet-se-ms-s42 | best_val_miou | 15.0000 | 6975.0000 | 0.1024 | 0.6757 | 0.7285 | 0.7011 | 0.5398 | 0.6685 |
| unet-se-ms-s123 | best_val_loss | 16.0000 | 7440.0000 | 0.1010 | 0.6458 | 0.7725 | 0.7035 | 0.5426 | 0.6635 |
| unet-se-ms-s123 | best_val_forest_iou | 12.0000 | 5580.0000 | 0.1022 | 0.6303 | 0.7975 | 0.7042 | 0.5434 | 0.6598 |
| unet-se-ms-s123 | best_val_miou | 24.0000 | 11160.0000 | 0.1026 | 0.6611 | 0.7476 | 0.7017 | 0.5405 | 0.6658 |
| unet-se-ms-s2024 | best_val_loss | 14.0000 | 6510.0000 | 0.1013 | 0.6495 | 0.7724 | 0.7056 | 0.5451 | 0.6658 |
| unet-se-ms-s2024 | best_val_forest_iou | 19.0000 | 8835.0000 | 0.1038 | 0.6322 | 0.7983 | 0.7056 | 0.5452 | 0.6613 |
| unet-se-ms-s2024 | best_val_miou | 12.0000 | 5580.0000 | 0.1037 | 0.6768 | 0.7260 | 0.7005 | 0.5391 | 0.6683 |
| unet-mff-se-ms-s42 | best_val_loss | 8.0000 | 3720.0000 | 0.1014 | 0.6625 | 0.7504 | 0.7037 | 0.5429 | 0.6676 |
| unet-mff-se-ms-s42 | best_val_forest_iou | 17.0000 | 7905.0000 | 0.1020 | 0.6587 | 0.7579 | 0.7048 | 0.5442 | 0.6675 |
| unet-mff-se-ms-s42 | best_val_miou | 8.0000 | 3720.0000 | 0.1014 | 0.6625 | 0.7504 | 0.7037 | 0.5429 | 0.6676 |
| unet-mff-se-ms-s123 | best_val_loss | 14.0000 | 6510.0000 | 0.1009 | 0.6434 | 0.7840 | 0.7068 | 0.5466 | 0.6651 |
| unet-mff-se-ms-s123 | best_val_forest_iou | 22.0000 | 10230.0000 | 0.1016 | 0.6635 | 0.7639 | 0.7102 | 0.5506 | 0.6723 |
| unet-mff-se-ms-s123 | best_val_miou | 23.0000 | 10695.0000 | 0.1036 | 0.7063 | 0.6974 | 0.7018 | 0.5406 | 0.6745 |
| unet-mff-se-ms-s2024 | best_val_loss | 10.0000 | 4650.0000 | 0.1025 | 0.6700 | 0.7326 | 0.6999 | 0.5384 | 0.6665 |
| unet-mff-se-ms-s2024 | best_val_forest_iou | 13.0000 | 6045.0000 | 0.1027 | 0.6554 | 0.7625 | 0.7049 | 0.5443 | 0.6668 |
| unet-mff-se-ms-s2024 | best_val_miou | 13.0000 | 6045.0000 | 0.1027 | 0.6554 | 0.7625 | 0.7049 | 0.5443 | 0.6668 |

Full metrics and fixed-bin validation precision–recall curves: [checkpoint_policy_validation.csv](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/checkpoint_policy_validation.csv), [curves](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/curves).

#### Shared validation errors

Across all nine selected checkpoints, 225,703 forest pixels are missed by every model and 369,144 nonforest pixels are called forest by every model. These common errors cover 10.42% of labelled validation pixels and 42.07% of pixels that any model misclassifies. Of the common errors, 57.30% lie within three pixels of an adjacent known forest/nonforest boundary (unknown-mask edges excluded).

Examples are selected by largest shared FN/FP pixel counts on validation, not randomly; they illustrate failure modes rather than prevalence. Shared mistakes alone cannot establish label errors or a learning ceiling.

![Shared validation errors, page 1](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/visuals/shared_errors_1.png)

![Shared validation errors, page 2](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/visuals/shared_errors_2.png)

Blue = false negative forest; red = false positive forest; green = correct forest; gray = nonforest; black = unknown. Individual overlays show seed 42; the final column shows errors shared across all nine runs. RGB uses stored Landsat bands 4/3/2 with per-tile display stretch.

#### Interpretation of the completed diagnostics

All 27 checkpoint-policy reevaluations exactly reproduce the saved validation loss, Forest F1, and Forest IoU values (maximum absolute difference zero). This check found no checkpoint-loading or validation-reproduction discrepancy. See [checkpoint_reproduction_audit.json](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/checkpoint_reproduction_audit.json).

Evaluation-mode training results do not show severe memorization in these larger-dataset runs. At the selected checkpoints, mean Forest F1 is 0.7113 train / 0.7057 validation for Vanilla, 0.7027 / 0.7044 for SE, and 0.6988 / 0.7035 for MFF+SE. At the final checkpoints the corresponding means are 0.7208 / 0.7051, 0.7166 / 0.7006, and 0.7117 / 0.6995. Some later overfitting is present, but its magnitude is much smaller than the earlier small-dataset memorization. These are complete-source quadrant evaluations, rather than reevaluations of the exact randomly sampled training crops.

Changing the selected policy to best validation Forest IoU increases validation Forest IoU by an average 0.00229 (0.23 percentage points), ranging from 0 to 0.00598 (0.60 percentage points). Forest recall changes in both directions, so an IoU checkpoint does not automatically solve recall. The original minimum-validation-loss policy remains in effect; alternative policies are not evaluated on test for selection.

The six validation panels were visually inspected. Observations and limits:

- `karak_2015_10.pkl` contains recognizable text-shaped unknown areas in the mask. Unknown pixels are already excluded from all supervised losses and metrics, so the ignored text itself is not counted as a model error. Its presence makes the source map and rasterization process worth auditing.
- `kohistan_2015_128.pkl` and `kohistan_2015_144.pkl` have regular or circular nonforest cutouts amid forest-labelled areas. All architectures predict forest across many of these cutouts. These patterns warrant comparison with the original annotation/map; the panels alone cannot establish that the supervised labels are incorrect.
- Large shared forest omissions in `mansehra_2015_21.pkl`, `karak_2015_10.pkl`, and `kohat_2015_42.pkl` overlap bright, mountainous, or apparently snow-covered imagery. A forest land-cover target can legitimately remain forest under seasonal snow. Imagery date, snow conditions, label date, and the intended definition of forest therefore need checking before calling these label errors.
- The common errors include substantial interiors: 42.70% fall outside the three-iteration, four-connected dilation around adjacent known forest/nonforest boundaries. Boundary uncertainty alone cannot account for all shared errors under this measurement.

These findings support a possible fitting/regularization limit and a shared data/target difficulty. They do not establish an irreducible ceiling, nor do they show that adding architecture modules must help. A separate source-label audit is recommended before a broad new architecture search.

#### Choice of one targeted follow-up

Use MFF+SE seed 42 and change only dropout from 0.6 to 0.2. Its selected checkpoint has evaluation-mode training Forest F1 0.6954 versus validation 0.7037, and its final checkpoint reaches only 0.7049 training F1. This gives a concrete reason to test whether strong regularization limits fitting. Preserve the architecture graph, SE placement, split, preprocessing, sampling, augmentation, loss, LR, optimizer, scheduler, weight decay, batch size, clipping, checkpoint rule, maximum 60 sampling epochs, and patience 10. Train from scratch with seed 42; use validation for the comparison and leave test unused for this follow-up. This single pilot cannot settle label quality, establish a global recipe, or prove an architectural advantage.


#### Targeted follow-up: dropout 0.6 versus 0.2

Status: completed. One exploratory UNetMFFSE seed-42 run, trained from the same initialization procedure. Only dropout changes from 0.6 to 0.2; the frozen split, Random-16/A1, W1 loss, batch 32, LR 3e-4, optimizer, scheduler, weight decay, clipping, precision, patience 10, and maximum 60 epochs are retained. Primary selection remains minimum validation loss. No test inference is run for this follow-up.

Stopped at epoch 23, step 10,695, reason `early_stopping_patience_10`. Selected epoch 13. Recorded runtime: 55.7 minutes.

| Configuration | Split | Loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dropout 0.6 (baseline) | train | 0.1033 | 0.6651 | 0.7285 | 0.6954 | 0.5330 | 0.6590 |
| Dropout 0.6 (baseline) | val | 0.1014 | 0.6625 | 0.7504 | 0.7037 | 0.5429 | 0.6676 |
| Dropout 0.2 | train | 0.1008 | 0.6779 | 0.7326 | 0.7042 | 0.5434 | 0.6679 |
| Dropout 0.2 | val | 0.1008 | 0.6612 | 0.7440 | 0.7001 | 0.5386 | 0.6648 |

At the minimum-loss checkpoint, dropout 0.2 changes validation loss by -0.000575, Forest IoU by -0.0043, and Forest recall by -0.0064. This is one seed and does not establish a global recipe or an architecture ranking.

![Controlled dropout validation curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup-dropout02/validation_curves.png)

Artifacts: [prespecified plan](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup-dropout02/plan.json), [evaluation metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup-dropout02/eval_mode_results.csv), [run directory](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup-dropout02). TensorBoard validation metrics are explicitly logged for this follow-up.
