# 35. RGB/MS UNet-family and SegFormer B3 results

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](34-mff-se-complete-investigation.md) · [Next](36-rgb-ms-shared-error-diagnostics.md)

**Experiment period:** 2026-10-18. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/REPORT.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/REPORT.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The RGB/MS extension was only partially completed before training was stopped for the unified investigation. Its scope paragraph describes the planned matrix, not a claim that every listed seed/architecture finished. SegFormer used an ImageNet-pretrained encoder and a fresh decoder.

The incomplete matrix and similar errors motivated a matched-source, cross-model audit. Architecture-specific optimizers/pretraining prevent treating all models as trained with an identical recipe.

## Recorded protocol, results and evidence

## Experiment B: RGB reproduction and SegFormer B3

Scope: UNet, UNet+SE, UNet+MFF+SE and SegFormer B3 in RGB and 18-channel MS, seeds 42/123/2024. Reuse the nine original MS UNet-family runs; train 15 additional runs sequentially. SegFormer RGB seed 42 is first after the existing architecture-improvement queue finishes.

Frozen sources: 929 train / 116 validation / 117 test from `temp_split_seed42_leakfree`. RGB is bands 4/3/2 in that order; MS is bands 1–18. Use the existing train-only normalization statistics, subselected by channel. All models retain Random-16/A1 paired flips, batch 32, corrected W1 focal gamma 2, unknown masking, clipping 0.5, FP32, maximum 60 full training epochs (27,900 updates), patience 10, validation every 465 updates, and minimum validation-loss checkpoint selection. Evaluation covers each complete source tile once through four non-overlapping 128×128 quadrants at threshold 0.5.

Architecture-specific recipe: UNets retain AdamW 3e-4 / weight decay 1e-4 / cosine decay / dropout 0.6. SegFormer uses the repository’s predefined AdamW 6e-5 / weight decay 0.01 / 5% warmup + linear polynomial decay per optimizer update, pretrained ImageNet MiT-B3 and its native regularization. This compares architecture-specific training recipes, not an architecture-only causal ablation. SegFormer’s RGB input projection retains pretrained weights; its 18-channel projection is reinitialized by the existing model wrapper. Decoder starts from scratch in both modalities. Pretrained revision and file hashes are pinned in [pretrained.json](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/pretrained.json).

Test reporting occurs only after a run has stopped and its validation-selected checkpoint is locked. Test metrics never choose LR, augmentation, architecture variants, thresholds or checkpoint policies. F1 and Dice coincide for binary classwise hard predictions. All accuracy figures below are test accuracy.

New runs completed: 6/15. Live process information: [status.json](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/status.json).

### Test comparison by seed

| Input | Model | Seed | Accuracy % | Forest P | Forest R | Forest F1/Dice | Forest IoU | Nonforest P | Nonforest R | Nonforest F1/Dice | Nonforest IoU | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MS | SegFormerB3 | 42 | 79.07 | 0.6136 | 0.7536 | 0.6764 | 0.5111 | 0.8889 | 0.8059 | 0.8454 | 0.7322 | 0.6216 |
| MS | UNet | 42 | 80.97 | 0.6509 | 0.7423 | 0.6936 | 0.5310 | 0.8882 | 0.8372 | 0.8620 | 0.7574 | 0.6442 |
| MS | UNet | 123 | 81.43 | 0.6719 | 0.7041 | 0.6876 | 0.5240 | 0.8766 | 0.8594 | 0.8679 | 0.7667 | 0.6453 |
| MS | UNet | 2024 | 81.28 | 0.6629 | 0.7226 | 0.6914 | 0.5284 | 0.8822 | 0.8497 | 0.8657 | 0.7632 | 0.6458 |
| MS | UNetMFFSE | 42 | 81.10 | 0.6670 | 0.6965 | 0.6814 | 0.5168 | 0.8736 | 0.8578 | 0.8656 | 0.7631 | 0.6400 |
| MS | UNetMFFSE | 123 | 80.84 | 0.6493 | 0.7389 | 0.6912 | 0.5281 | 0.8869 | 0.8368 | 0.8611 | 0.7561 | 0.6421 |
| MS | UNetMFFSE | 2024 | 81.13 | 0.6680 | 0.6956 | 0.6815 | 0.5169 | 0.8734 | 0.8586 | 0.8659 | 0.7636 | 0.6402 |
| MS | UNetSE | 42 | 80.58 | 0.6478 | 0.7249 | 0.6842 | 0.5200 | 0.8817 | 0.8389 | 0.8598 | 0.7540 | 0.6370 |
| MS | UNetSE | 123 | 80.75 | 0.6511 | 0.7253 | 0.6862 | 0.5223 | 0.8822 | 0.8411 | 0.8611 | 0.7561 | 0.6392 |
| MS | UNetSE | 2024 | 80.84 | 0.6527 | 0.7260 | 0.6874 | 0.5237 | 0.8826 | 0.8420 | 0.8618 | 0.7572 | 0.6404 |
| RGB | SegFormerB3 | 42 | 80.19 | 0.6481 | 0.6947 | 0.6706 | 0.5044 | 0.8714 | 0.8457 | 0.8584 | 0.7519 | 0.6281 |
| RGB | SegFormerB3 | 123 | 79.40 | 0.6206 | 0.7463 | 0.6777 | 0.5125 | 0.8869 | 0.8134 | 0.8486 | 0.7370 | 0.6247 |
| RGB | UNet | 42 | 80.92 | 0.6718 | 0.6701 | 0.6709 | 0.5048 | 0.8652 | 0.8661 | 0.8657 | 0.7632 | 0.6340 |
| RGB | UNetMFFSE | 42 | 80.38 | 0.6510 | 0.6988 | 0.6740 | 0.5083 | 0.8730 | 0.8468 | 0.8597 | 0.7539 | 0.6311 |
| RGB | UNetSE | 42 | 79.60 | 0.6269 | 0.7339 | 0.6762 | 0.5108 | 0.8830 | 0.8214 | 0.8511 | 0.7408 | 0.6258 |

### Test mean ± sample standard deviation

| Input | Model | Seeds complete | Accuracy % | Forest F1 | Forest IoU | Forest recall | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MS | SegFormerB3 | 1/3 | 79.0746 (one seed) | 0.6764 (one seed) | 0.5111 (one seed) | 0.7536 (one seed) | 0.6216 (one seed) |
| MS | UNet | 3/3 | 81.2282 ± 0.2375 | 0.6909 ± 0.0030 | 0.5278 ± 0.0035 | 0.7230 ± 0.0191 | 0.6451 ± 0.0008 |
| MS | UNetMFFSE | 3/3 | 81.0224 ± 0.1609 | 0.6847 ± 0.0056 | 0.5206 ± 0.0065 | 0.7104 ± 0.0247 | 0.6408 ± 0.0012 |
| MS | UNetSE | 3/3 | 80.7203 ± 0.1311 | 0.6859 ± 0.0016 | 0.5220 ± 0.0019 | 0.7254 ± 0.0005 | 0.6389 ± 0.0017 |
| RGB | SegFormerB3 | 2/3 | 79.7925 ± 0.5615 | 0.6741 ± 0.0050 | 0.5085 ± 0.0057 | 0.7205 ± 0.0365 | 0.6264 ± 0.0024 |
| RGB | UNet | 1/3 | 80.9227 (one seed) | 0.6709 (one seed) | 0.5048 (one seed) | 0.6701 (one seed) | 0.6340 (one seed) |
| RGB | UNetMFFSE | 1/3 | 80.3831 (one seed) | 0.6740 (one seed) | 0.5083 (one seed) | 0.6988 (one seed) | 0.6311 (one seed) |
| RGB | UNetSE | 1/3 | 79.6021 (one seed) | 0.6762 (one seed) | 0.5108 (one seed) | 0.7339 (one seed) | 0.6258 (one seed) |

### Evaluation-mode train/validation diagnostics

| Input | Model | Seed | Selected epoch | Train loss | Val loss | Train Forest F1 | Val Forest F1 | F1 gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MS | UNet | 42 | 24 | 0.09958 | 0.10087 | 0.7099 | 0.7069 | 0.0030 |
| MS | UNet | 123 | 32 | 0.09843 | 0.10114 | 0.7104 | 0.7035 | 0.0068 |
| MS | UNet | 2024 | 29 | 0.09810 | 0.10033 | 0.7135 | 0.7067 | 0.0068 |
| MS | UNetSE | 42 | 13 | 0.10166 | 0.10172 | 0.6994 | 0.7040 | -0.0046 |
| MS | UNetSE | 123 | 16 | 0.10074 | 0.10100 | 0.7066 | 0.7035 | 0.0031 |
| MS | UNetSE | 2024 | 14 | 0.10146 | 0.10131 | 0.7022 | 0.7056 | -0.0034 |
| MS | UNetMFFSE | 42 | 8 | 0.10333 | 0.10137 | 0.6954 | 0.7037 | -0.0084 |
| MS | UNetMFFSE | 123 | 14 | 0.10194 | 0.10090 | 0.7026 | 0.7068 | -0.0042 |
| MS | UNetMFFSE | 2024 | 10 | 0.10220 | 0.10248 | 0.6984 | 0.6999 | -0.0015 |
| MS | SegFormerB3 | 42 | 5 | 0.09974 | 0.10531 | 0.7110 | 0.6977 | 0.0132 |
| RGB | SegFormerB3 | 123 | 4 | 0.09895 | 0.10515 | 0.7149 | 0.7016 | 0.0132 |
| RGB | SegFormerB3 | 42 | 2 | 0.10607 | 0.10479 | 0.6847 | 0.6944 | -0.0098 |
| RGB | UNet | 42 | 20 | 0.10779 | 0.10426 | 0.6736 | 0.6921 | -0.0185 |
| RGB | UNetMFFSE | 42 | 26 | 0.10306 | 0.10391 | 0.6978 | 0.6970 | 0.0008 |
| RGB | UNetSE | 42 | 40 | 0.10282 | 0.10348 | 0.6970 | 0.6950 | 0.0020 |

### Saved checkpoint policies on validation

Exploratory comparisons only; primary selection remains minimum validation loss. No alternative checkpoint is evaluated on test.

| Input | Model | Seed | Policy | Epoch | Val loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MS | SegFormerB3 | 42 | best_val_loss | 5 | 0.1053 | 0.6268 | 0.7868 | 0.6977 | 0.5358 | 0.6545 |
| MS | SegFormerB3 | 42 | best_val_forest_iou | 3 | 0.1058 | 0.6579 | 0.7488 | 0.7004 | 0.5390 | 0.6642 |
| MS | SegFormerB3 | 42 | best_val_miou | 9 | 0.1134 | 0.6830 | 0.7057 | 0.6942 | 0.5316 | 0.6650 |
| MS | SegFormerB3 | 42 | last | 15 | 0.1312 | 0.6441 | 0.7436 | 0.6903 | 0.5271 | 0.6541 |
| RGB | SegFormerB3 | 123 | best_val_loss | 4 | 0.1051 | 0.6260 | 0.7981 | 0.7016 | 0.5404 | 0.6568 |
| RGB | SegFormerB3 | 123 | best_val_forest_iou | 7 | 0.1172 | 0.6739 | 0.7324 | 0.7019 | 0.5407 | 0.6687 |
| RGB | SegFormerB3 | 123 | best_val_miou | 7 | 0.1172 | 0.6739 | 0.7324 | 0.7019 | 0.5407 | 0.6687 |
| RGB | SegFormerB3 | 123 | last | 14 | 0.1281 | 0.6673 | 0.7276 | 0.6962 | 0.5339 | 0.6633 |
| RGB | SegFormerB3 | 42 | best_val_loss | 2 | 0.1048 | 0.6473 | 0.7491 | 0.6944 | 0.5319 | 0.6576 |
| RGB | SegFormerB3 | 42 | best_val_forest_iou | 10 | 0.1197 | 0.6706 | 0.7325 | 0.7002 | 0.5387 | 0.6668 |
| RGB | SegFormerB3 | 42 | best_val_miou | 10 | 0.1197 | 0.6706 | 0.7325 | 0.7002 | 0.5387 | 0.6668 |
| RGB | SegFormerB3 | 42 | last | 12 | 0.1263 | 0.6730 | 0.7248 | 0.6979 | 0.5360 | 0.6657 |
| RGB | UNet | 42 | best_val_loss | 20 | 0.1043 | 0.6722 | 0.7132 | 0.6921 | 0.5292 | 0.6615 |
| RGB | UNet | 42 | best_val_forest_iou | 30 | 0.1048 | 0.6215 | 0.7831 | 0.6930 | 0.5303 | 0.6498 |
| RGB | UNet | 42 | best_val_miou | 20 | 0.1043 | 0.6722 | 0.7132 | 0.6921 | 0.5292 | 0.6615 |
| RGB | UNet | 42 | last | 30 | 0.1048 | 0.6215 | 0.7831 | 0.6930 | 0.5303 | 0.6498 |
| RGB | UNetMFFSE | 42 | best_val_loss | 26 | 0.1039 | 0.6597 | 0.7389 | 0.6970 | 0.5350 | 0.6623 |
| RGB | UNetMFFSE | 42 | best_val_forest_iou | 26 | 0.1039 | 0.6597 | 0.7389 | 0.6970 | 0.5350 | 0.6623 |
| RGB | UNetMFFSE | 42 | best_val_miou | 26 | 0.1039 | 0.6597 | 0.7389 | 0.6970 | 0.5350 | 0.6623 |
| RGB | UNetMFFSE | 42 | last | 36 | 0.1039 | 0.6602 | 0.7359 | 0.6960 | 0.5337 | 0.6617 |
| RGB | UNetSE | 42 | best_val_loss | 40 | 0.1035 | 0.6367 | 0.7650 | 0.6950 | 0.5326 | 0.6553 |
| RGB | UNetSE | 42 | best_val_forest_iou | 48 | 0.1053 | 0.6285 | 0.7835 | 0.6975 | 0.5355 | 0.6548 |
| RGB | UNetSE | 42 | best_val_miou | 46 | 0.1037 | 0.6606 | 0.7357 | 0.6961 | 0.5339 | 0.6618 |
| RGB | UNetSE | 42 | last | 50 | 0.1045 | 0.6523 | 0.7410 | 0.6939 | 0.5312 | 0.6584 |

### Run duration and selected checkpoint

| Input | Model | Seed | Best epoch | Best step | Stop epoch | Total updates | Runtime minutes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MS | SegFormerB3 | 42 | 5 | 2325 | 15 | 6975 | 29.8 |
| RGB | SegFormerB3 | 123 | 4 | 1860 | 14 | 6510 | 20.9 |
| RGB | SegFormerB3 | 42 | 2 | 930 | 12 | 5580 | 17.8 |
| RGB | UNet | 42 | 20 | 9300 | 30 | 13950 | 40.4 |
| RGB | UNetMFFSE | 42 | 26 | 12090 | 36 | 16740 | 68.1 |
| RGB | UNetSE | 42 | 40 | 18600 | 50 | 23250 | 72.5 |

### Artifacts and diagnostics

Each new run saves its resolved config, initialization hash, checkpoints, TensorBoard train/validation metrics, training step logs, source exposure history, convergence figure, evaluation-mode train/val/test metrics, validation checkpoint-policy comparison, per-tile metrics and descriptive PR curves. [Shared validation errors and PR figures](36-rgb-ms-shared-error-diagnostics.md) update as models complete. The original [MS diagnostics](23-large-dataset-architecture-diagnostics.md) remain intact.

#### segformerb3-ms-s42

[Metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-ms-s42/metrics.csv) · [Validation checkpoint policies](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-ms-s42/checkpoint_policies.csv) · [Config](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-ms-s42/config.json)

![Validation convergence](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-ms-s42/convergence.png)

#### segformerb3-rgb-s123

[Metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-rgb-s123/metrics.csv) · [Validation checkpoint policies](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-rgb-s123/checkpoint_policies.csv) · [Config](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-rgb-s123/config.json)

![Validation convergence](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-rgb-s123/convergence.png)

#### segformerb3-rgb-s42

[Metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-rgb-s42/metrics.csv) · [Validation checkpoint policies](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-rgb-s42/checkpoint_policies.csv) · [Config](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-rgb-s42/config.json)

![Validation convergence](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/segformerb3-rgb-s42/convergence.png)

#### unet-rgb-s42

[Metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unet-rgb-s42/metrics.csv) · [Validation checkpoint policies](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unet-rgb-s42/checkpoint_policies.csv) · [Config](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unet-rgb-s42/config.json)

![Validation convergence](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unet-rgb-s42/convergence.png)

#### unetmffse-rgb-s42

[Metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unetmffse-rgb-s42/metrics.csv) · [Validation checkpoint policies](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unetmffse-rgb-s42/checkpoint_policies.csv) · [Config](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unetmffse-rgb-s42/config.json)

![Validation convergence](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unetmffse-rgb-s42/convergence.png)

#### unetse-rgb-s42

[Metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unetse-rgb-s42/metrics.csv) · [Validation checkpoint policies](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unetse-rgb-s42/checkpoint_policies.csv) · [Config](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unetse-rgb-s42/config.json)

![Validation convergence](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/jobs/unetse-rgb-s42/convergence.png)
