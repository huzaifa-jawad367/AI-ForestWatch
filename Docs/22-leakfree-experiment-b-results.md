# 22. Larger leak-free Experiment B results

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](21-leakfree-experiment-b-preflight.md) · [Next](23-large-dataset-architecture-diagnostics.md)

**Experiment period:** 2026-10-12–17. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/experiment_B_summary.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/experiment_B_summary.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

On the larger split, useful validation checkpoints occurred well beyond epoch 1. Across three seeds, descriptive test Forest IoU averaged about 0.5278 (Vanilla), 0.5220 (SE), and 0.5206 (MFF+SE). This did not establish an advantage for the added blocks.

This motivated evaluation-mode training measurements, checkpoint-policy checks, shared-error inspection and a targeted dropout follow-up. The later membership audit corrects the earlier old-test mapping to 7 large-train / 13 large-val / 17 large-test sources.

## Recorded protocol, results and evidence

## Experiment B — larger-dataset architecture comparison

Status: completed. RGB reproduction and SegFormer B3 extension: [new experiment report](35-rgb-ms-and-segformer-b3-results.md).

### Preflight and scope

The experiment uses the 1,162 source-tile inventory and deterministic seed-42 source split: 929 train, 116 validation, and 117 test. The split and train-only normalization hashes and detailed data audit are in [experiment_B_preflight.md](21-leakfree-experiment-b-preflight.md). The split has zero source overlap; no geographic holdout is claimed.

All 369 source tiles from the earlier small dataset are exact array matches within the large inventory (same 11 raw bands and masks). The later exact-content membership audit corrects the earlier mapping: of the 37 old small-test tiles, **7 map to large training, 13 to large validation, and 17 to large test**. Small-test evaluation of larger-trained models therefore had leakage. The original 28/5/4 statement is superseded. All such cross-collection scores are descriptive; see the corrected provenance document in this collection. See `preflight_audit.json`.

### Frozen training protocol

All models use 18 channels, Random-16 crops, A1 paired flips, W1 corrected focal loss (gamma 2, class weights [10.0, 16.015226643744583]), AdamW at 3e-4 with weight decay 1e-4, batch size 32, dropout 0.6, gradient clipping 0.5, FP32, cosine T_max 60 / eta_min 1e-6, maximum 60 budget epochs, and patience 10. The primary checkpoint is minimum full-validation focal loss at threshold 0.50. A budget epoch is 465 optimizer updates (14,864 planned crops / batch 32 rounded up); each run's exact step and crop exposure counts are in `run_status.csv`.

### Run status

| Architecture | Seed | Role | Status | Steps | Stopped epoch | Best val-loss epoch | Best val-loss step | Best val loss | Loss gap (val−train) | Forest F1 gap (train−val) | Forest IoU gap (train−val) | Runtime (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UNet | 42 | pilot | completed | 15810 | 34.0000 | 24.0000 | 11160 | 0.1009 | 0.0011 | -0.0006 | -0.0007 | 3858.0 |
| UNet | 123 | replication | completed | 19530 | 42.0000 | 32.0000 | 14880 | 0.1011 | 0.0043 | 0.0134 | 0.0161 | 4619.4 |
| UNet | 2024 | replication | completed | 18135 | 39.0000 | 29.0000 | 13485 | 0.1003 | 0.0024 | 0.0064 | 0.0077 | 4283.2 |
| UNetSE | 42 | pilot | completed | 10695 | 23.0000 | 13.0000 | 6045 | 0.1017 | -0.0013 | -0.0078 | -0.0092 | 2636.2 |
| UNetSE | 123 | replication | completed | 12090 | 26.0000 | 16.0000 | 7440 | 0.1010 | -0.0000 | -0.0004 | -0.0005 | 2956.3 |
| UNetSE | 2024 | replication | completed | 11160 | 24.0000 | 14.0000 | 6510 | 0.1013 | -0.0006 | -0.0058 | -0.0069 | 2737.7 |
| UNetMFFSE | 42 | pilot | completed | 8370 | 18.0000 | 8.0000 | 3720 | 0.1014 | -0.0038 | -0.0155 | -0.0182 | 2616.1 |
| UNetMFFSE | 123 | replication | completed | 11160 | 24.0000 | 14.0000 | 6510 | 0.1009 | -0.0016 | -0.0107 | -0.0127 | 3477.2 |
| UNetMFFSE | 2024 | replication | completed | 9300 | 20.0000 | 10.0000 | 4650 | 0.1025 | -0.0012 | -0.0046 | -0.0054 | 2890.3 |

### Final test, primary validation-loss checkpoint

Each row uses the best validation-loss checkpoint and fixed threshold 0.50. Global metrics pool unique labelled pixels across all 117 test tiles. Macro summaries average tile metrics; undefined class scores are excluded. Test PR curves are descriptive only.

| Architecture | Seed | Test loss | Forest P | Forest R | Forest F1 | Forest IoU | Nonforest P | Nonforest R | Nonforest F1 | Nonforest IoU | mIoU | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UNet | 42 | 0.1128 | 0.6509 | 0.7423 | 0.6936 | 0.5310 | 0.8882 | 0.8372 | 0.8620 | 0.7574 | 0.6442 | 0.8097 |
| UNet | 123 | 0.1117 | 0.6719 | 0.7041 | 0.6876 | 0.5240 | 0.8766 | 0.8594 | 0.8679 | 0.7667 | 0.6453 | 0.8143 |
| UNet | 2024 | 0.1127 | 0.6629 | 0.7226 | 0.6914 | 0.5284 | 0.8822 | 0.8497 | 0.8657 | 0.7632 | 0.6458 | 0.8128 |
| UNetSE | 42 | 0.1131 | 0.6478 | 0.7249 | 0.6842 | 0.5200 | 0.8817 | 0.8389 | 0.8598 | 0.7540 | 0.6370 | 0.8058 |
| UNetSE | 123 | 0.1157 | 0.6511 | 0.7253 | 0.6862 | 0.5223 | 0.8822 | 0.8411 | 0.8611 | 0.7561 | 0.6392 | 0.8075 |
| UNetSE | 2024 | 0.1141 | 0.6527 | 0.7260 | 0.6874 | 0.5237 | 0.8826 | 0.8420 | 0.8618 | 0.7572 | 0.6404 | 0.8084 |
| UNetMFFSE | 42 | 0.1140 | 0.6670 | 0.6965 | 0.6814 | 0.5168 | 0.8736 | 0.8578 | 0.8656 | 0.7631 | 0.6400 | 0.8110 |
| UNetMFFSE | 123 | 0.1138 | 0.6493 | 0.7389 | 0.6912 | 0.5281 | 0.8869 | 0.8368 | 0.8611 | 0.7561 | 0.6421 | 0.8084 |
| UNetMFFSE | 2024 | 0.1133 | 0.6680 | 0.6956 | 0.6815 | 0.5169 | 0.8734 | 0.8586 | 0.8659 | 0.7636 | 0.6402 | 0.8113 |

### Paired architecture deltas

Deltas are architecture minus vanilla on the same fixed 117 test tiles, reported by seed and summarized as descriptive mean ± SD; this is not a significance test.

| Comparison | Metric | Mean delta | SD across seeds | Seed deltas |
| --- | --- | ---: | ---: | --- |
| UNetSE-minus-UNet | precision_forest | -0.0114 | 0.0089 | 42:-0.0031;123:-0.0208;2024:-0.0102 |
| UNetSE-minus-UNet | recall_forest | 0.0024 | 0.0193 | 42:-0.0174;123:0.0212;2024:0.0034 |
| UNetSE-minus-UNet | f1_forest | -0.0050 | 0.0041 | 42:-0.0094;123:-0.0014;2024:-0.0041 |
| UNetSE-minus-UNet | iou_forest | -0.0058 | 0.0048 | 42:-0.0110;123:-0.0017;2024:-0.0047 |
| UNetSE-minus-UNet | precision_nonforest | -0.0002 | 0.0060 | 42:-0.0065;123:0.0056;2024:0.0003 |
| UNetSE-minus-UNet | recall_nonforest | -0.0081 | 0.0100 | 42:0.0016;123:-0.0183;2024:-0.0077 |
| UNetSE-minus-UNet | f1_nonforest | -0.0043 | 0.0023 | 42:-0.0022;123:-0.0068;2024:-0.0038 |
| UNetSE-minus-UNet | iou_nonforest | -0.0066 | 0.0036 | 42:-0.0034;123:-0.0105;2024:-0.0060 |
| UNetSE-minus-UNet | miou | -0.0062 | 0.0009 | 42:-0.0072;123:-0.0061;2024:-0.0053 |
| UNetSE-minus-UNet | accuracy | -0.0051 | 0.0016 | 42:-0.0039;123:-0.0069;2024:-0.0045 |
| UNetSE-minus-UNet | test_loss | 0.0019 | 0.0019 | 42:0.0003;123:0.0040;2024:0.0014 |
| UNetMFFSE-minus-UNet | precision_forest | -0.0005 | 0.0199 | 42:0.0160;123:-0.0227;2024:0.0051 |
| UNetMFFSE-minus-UNet | recall_forest | -0.0126 | 0.0422 | 42:-0.0458;123:0.0348;2024:-0.0270 |
| UNetMFFSE-minus-UNet | f1_forest | -0.0062 | 0.0085 | 42:-0.0122;123:0.0036;2024:-0.0099 |
| UNetMFFSE-minus-UNet | iou_forest | -0.0072 | 0.0099 | 42:-0.0142;123:0.0042;2024:-0.0115 |
| UNetMFFSE-minus-UNet | precision_nonforest | -0.0044 | 0.0130 | 42:-0.0146;123:0.0103;2024:-0.0088 |
| UNetMFFSE-minus-UNet | recall_nonforest | 0.0023 | 0.0224 | 42:0.0206;123:-0.0226;2024:0.0089 |
| UNetMFFSE-minus-UNet | f1_nonforest | -0.0010 | 0.0054 | 42:0.0037;123:-0.0068;2024:0.0003 |
| UNetMFFSE-minus-UNet | iou_nonforest | -0.0015 | 0.0083 | 42:0.0057;123:-0.0106;2024:0.0004 |
| UNetMFFSE-minus-UNet | miou | -0.0043 | 0.0012 | 42:-0.0042;123:-0.0032;2024:-0.0055 |
| UNetMFFSE-minus-UNet | accuracy | -0.0021 | 0.0037 | 42:0.0013;123:-0.0060;2024:-0.0015 |
| UNetMFFSE-minus-UNet | test_loss | 0.0013 | 0.0008 | 42:0.0012;123:0.0021;2024:0.0006 |

### Artifacts

- `experiment_B_validation_results.csv`: full-validation curve and train minibatch metrics.
- `checkpoint_selection.csv`: best validation loss, Forest IoU, and mIoU checkpoint paths/hashes.
- `experiment_B_final_test_results.csv` and `experiment_B_test_per_tile.csv`: pooled and source-level test results.
- `experiment_B_test_by_filename_prefix.csv`: supplementary grouped metrics by the district-like filename prefix; not a geographic holdout analysis.
- `experiment_B_seed_comparison.csv` and `experiment_B_seed_comparison_summary.csv`: same-tile paired seed deltas.
- `curves/`: validation loss, Forest IoU and mIoU curves.
- `resource_metrics.csv`: parameter counts, profiler MAC estimates, latency and GPU memory.
- `qualitative_manifest.json` and `qualitative/`: shared preselected per-prefix test examples across models.
- Each run directory contains resolved config, manifest, logs, optimizer steps, validation rows, checkpoints and TensorBoard events.

### Interpretation

The mean and seed-to-seed spread above describe the observed comparison; differences are not evidence of statistical significance by themselves. 
The result does not isolate dataset-size causality because the split, test population and source distribution differ from the smaller experiment. A nested train-size ablation on a fixed validation/test split remains a separate study.

### Architecture diagnostics and targeted follow-up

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



### Architecture improvement investigation

[Open the serial audit, fitting diagnostics, and iterative MFF+SE experiments](34-mff-se-complete-investigation.md).



## Supplementary saved figures

![forest iou curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/curves/forest_iou_curves.png)

![loss curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/curves/loss_curves.png)

![miou curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/curves/miou_curves.png)

![test pr curves descriptive](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/final-test/test_pr_curves_descriptive.png)
