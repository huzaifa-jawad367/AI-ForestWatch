# Phase 13 · Three-seed downstream transfer comparisons

U-Net + SE, U-Net + MFF + SE, SegFormer B3 and frozen ImageNet-pretrained VMamba-Tiny each use seeds 42, 123 and 2024. Each seed covers pooled KP, pooled Nepal and the five KP exclusions, with 84 source training tiles per fit. Pooled KP and Nepal each score both fixed targets. Each excluded-region checkpoint scores its held region.

The matrix includes 84 checkpoint fits and 108 evaluations. Seven VMamba seed-42 checkpoints were verified and reused. The 21 historical seed-42 checkpoints for the other downstream systems did not match the reconstructed recipe fingerprint. Their seed-42 runs were repeated alongside seeds 123 and 2024, bringing the number of fresh fits to 77. The original checkpoints are separate historical results.

The models retain their individual seed-42 training designs. The two U-Net variants and SegFormer update their segmentation models, while VMamba applies a trained head to its frozen encoder. Source validation selects the checkpoint and all evaluations use cutoff 0.50. These are comparisons between fitted pipelines on a common test cohort.

## Results

| System | KP held-out IoU (%) | Nepal → KP IoU (%) | Nepal local IoU (%) | KP → Nepal IoU (%) |
| --- | ---: | ---: | ---: | ---: |
| VMamba-Tiny, frozen | 33.55 ± 0.90 | 19.96 ± 1.29 | 78.71 ± 0.16 | 63.37 ± 0.51 |
| SegFormer B3 | 31.99 ± 2.29 | 19.06 ± 4.05 | 85.74 ± 0.38 | 71.13 ± 1.81 |
| U-Net + SE | 31.90 ± 0.67 | 7.19 ± 4.78 | 87.94 ± 0.25 | 71.43 ± 4.63 |
| U-Net + MFF + SE | 31.29 ± 0.75 | 12.90 ± 11.49 | 87.98 ± 0.26 | 66.85 ± 2.64 |

U-Net + SE and SegFormer led mean KP-to-Nepal forest IoU across the eight-system comparison. The 0.30-point margin was small relative to training-seed spread. Prithvi remained the strongest on mean held-out KP IoU at 36.14%, and DOFA led Nepal-to-KP at 23.98% at the fixed cutoff. The best mean therefore depends on the transfer direction and target cohort.

## Evidence

[Four-system report](../../../output/igarss_2027/downstream-three-seed-matrix/MATRIX_REPORT.md) · [Combined eight-system report](../../../output/igarss_2027/downstream-three-seed-matrix/COMBINED_REPORT.md) · [Per-seed and per-region scores](../../../output/igarss_2027/downstream-three-seed-matrix/combined-results.json) · [Completion and checkpoint records](../../../output/igarss_2027/downstream-three-seed-matrix/queue-status.json)
