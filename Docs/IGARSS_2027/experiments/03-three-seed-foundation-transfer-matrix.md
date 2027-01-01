# Phase 3 · Three-seed foundation-model transfer matrix

**84 fits and 108 evaluations.** Four systems ran seven setups at seeds 42, 123, and 2024. The matrix includes 14 reused seed-42 U-Net and Prithvi fits and 70 new fits. The seven setups are pooled KP, five KP region exclusions, and western Nepal. Pooled KP and Nepal checkpoints each score both countries. Each excluded-region checkpoint scores its held region.

All fits used 84 source training tiles and matched the six optical input bands and fixed target tiles from Phase 1. Prithvi-EO-2.0-300M, DOFA-Base, and TerraMind 1.0 Base each used a frozen encoder and a trained segmentation head. U-Net was trained as the supervised comparator. Source validation selected the checkpoints. Reported hard-mask scores use a 0.50 cutoff. Seeds reuse the same geographic support.

## Mean ± sample standard deviation across three seeds

| System | KP held-out IoU (%) | KP exclusion drop (pp) | KP local IoU (%) | Nepal → KP IoU (%) | Nepal local IoU (%) | KP → Nepal IoU (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Prithvi-EO-2.0-300M | 36.14 ± 0.33 | 1.07 ± 1.15 | 36.35 ± 0.89 | 6.46 ± 1.06 | 80.99 ± 0.10 | 66.36 ± 1.26 |
| TerraMind 1.0 Base | 33.54 ± 1.01 | 1.94 ± 1.43 | 35.02 ± 0.90 | 7.70 ± 0.67 | 80.91 ± 0.14 | 69.72 ± 0.44 |
| DOFA-Base | 28.69 ± 0.37 | -4.54 ± 1.63 | 23.70 ± 1.48 | 23.98 ± 0.97 | 73.62 ± 0.55 | 45.27 ± 7.89 |
| U-Net | 32.70 ± 1.56 | 0.18 ± 1.85 | 32.40 ± 0.47 | 7.98 ± 4.95 | 87.88 ± 0.19 | 69.52 ± 4.37 |

## Held-out results by region

| System | Group A IoU (%) | Group B IoU (%) | Group C IoU (%) | Group D IoU (%) | Group E IoU (%) |
| --- | --- | --- | --- | --- | --- |
| Prithvi-EO-2.0-300M | 17.96 ± 4.16 | 33.38 ± 0.52 | 29.83 ± 0.05 | 60.61 ± 0.61 | 38.92 ± 1.44 |
| TerraMind 1.0 Base | 11.09 ± 3.62 | 31.98 ± 0.36 | 32.36 ± 2.20 | 55.76 ± 0.54 | 36.52 ± 0.48 |
| DOFA-Base | 12.05 ± 2.45 | 26.46 ± 1.08 | 24.80 ± 0.72 | 47.66 ± 0.56 | 32.51 ± 0.90 |
| U-Net | 10.69 ± 5.18 | 30.00 ± 2.39 | 35.46 ± 1.82 | 54.24 ± 2.01 | 33.09 ± 0.38 |

## Per-seed results

| System | Seed | KP held-out IoU (%) | KP exclusion drop (pp) | KP local IoU (%) | Nepal → KP IoU (%) | Nepal local IoU (%) | KP → Nepal IoU (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Prithvi-EO-2.0-300M | 42 | 35.77 | 2.26 | 37.12 | 7.66 | 80.93 | 65.08 |
| Prithvi-EO-2.0-300M | 123 | 36.26 | 0.99 | 36.54 | 5.69 | 80.94 | 67.60 |
| Prithvi-EO-2.0-300M | 2024 | 36.40 | -0.04 | 35.37 | 6.02 | 81.10 | 66.40 |
| TerraMind 1.0 Base | 42 | 34.68 | 0.43 | 34.57 | 7.16 | 80.87 | 69.86 |
| TerraMind 1.0 Base | 123 | 33.20 | 3.29 | 36.07 | 7.49 | 81.07 | 70.08 |
| TerraMind 1.0 Base | 2024 | 32.75 | 2.10 | 34.44 | 8.45 | 80.78 | 69.24 |
| DOFA-Base | 42 | 28.55 | -5.89 | 22.27 | 22.96 | 73.02 | 36.66 |
| DOFA-Base | 123 | 29.11 | -5.01 | 23.59 | 24.07 | 73.75 | 52.17 |
| DOFA-Base | 2024 | 28.42 | -2.72 | 25.24 | 24.90 | 74.08 | 46.97 |
| U-Net | 42 | 31.97 | 0.81 | 32.26 | 7.28 | 87.99 | 66.89 |
| U-Net | 123 | 31.63 | 1.64 | 32.92 | 3.41 | 88.00 | 74.57 |
| U-Net | 2024 | 34.49 | -1.89 | 32.02 | 13.24 | 87.67 | 67.10 |

Prithvi led mean held-out KP IoU and lost more from removing local supervision than U-Net. DOFA led Nepal → KP at the fixed cutoff. TerraMind and U-Net were 0.20 points apart on KP → Nepal. The source-selected threshold and test-tile sensitivity comparisons appear in [Phase 6](06-threshold-selection-and-leverage-audits.md).

## Evidence

[Matrix report](../../../output/igarss_2027/foundation-three-seed-matrix/MATRIX_REPORT.md) · [Per-seed and per-region metrics](../../../output/igarss_2027/foundation-three-seed-matrix/results.json) · [New-fit status](../../../output/igarss_2027/foundation-three-seed-matrix/queue-status.json)
