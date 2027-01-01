# Phase 1 · Seed-42 transfer baselines

The initial paired transfer matrix evaluated U-Net, Prithvi, U-Net + SE, U-Net + MFF + SE, and SegFormer B3. There were 35 model-by-setup fits, including two Nepal pilot fits reused by the queue. Each fit used 84 source training tiles, source-validation checkpoint selection, and a fixed 0.50 forest cutoff. The five KP exclusions remove filename-region labels from training and validation. The pooled KP comparison scores the same held tiles with a checkpoint that had training labels from the region.

The KP test cohort contains 70 archived 2015 tiles across 15 districts. Groups A–E contain 15, 8, 16, 21, and 10 test tiles. Western Nepal uses 75 spatially reserved 2022 HLS/NLCMS tiles across nine districts. KP geographic footprints remain unverified. The country-transfer directions combine geography, imagery year and processing, and reference-map changes.

## Regional exclusions

| System | Within IoU | Held-out IoU | Exclusion drop (pp) | A held | B held | C held | D held | E held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net | 32.78% | 31.97% | +0.81 | 7.76% | 28.82% | 36.01% | 53.82% | 33.44% |
| Prithvi-EO-2.0-300M | 38.02% | 35.77% | +2.26 | 13.21% | 33.98% | 29.78% | 61.27% | 40.59% |
| U-Net + SE | 33.75% | 32.50% | +1.24 | 6.44% | 30.18% | 37.32% | 54.56% | 34.02% |
| U-Net + MFF + SE | 36.67% | 32.82% | +3.85 | 2.91% | 33.76% | 40.47% | 55.01% | 31.95% |
| SegFormer B3 | 34.43% | 34.22% | +0.21 | 17.82% | 31.62% | 34.96% | 53.95% | 32.75% |

## Fixed-target local and foreign comparisons

| System | KP local | Nepal → KP | Nepal local | KP → Nepal |
| --- | --- | --- | --- | --- |
| U-Net | 32.26% | 7.28% | 87.99% | 66.89% |
| Prithvi-EO-2.0-300M | 37.12% | 7.66% | 80.93% | 65.08% |
| U-Net + SE | 33.29% | 0.83% | 87.96% | 71.51% |
| U-Net + MFF + SE | 36.60% | 25.64% | 87.77% | 65.34% |
| SegFormer B3 | 33.70% | 22.33% | 85.32% | 75.51% |

Prithvi exceeded U-Net by 3.80 percentage points in mean held-out KP Forest IoU and lost 1.44 points more when local supervision was removed. The original hypothesis required both a higher held-out score and a smaller drop. This seed-42 result supports only the first condition. The three-seed extension revisits both quantities.

## Evidence

[Matrix report](../../../output/igarss_2027/archive-transfer-matrix/MORNING_REPORT.md) · [Run status](../../../output/igarss_2027/archive-transfer-matrix/queue-status.json) · [Metrics](../../../output/igarss_2027/archive-transfer-matrix/matrix-results.json) · [Frozen manifest](../../../output/igarss_2027/archive-transfer-matrix/manifest.json) · [Nepal pilot and district results](../../../output/igarss_2027/nepal-2022-training/MORNING_REPORT.md)
