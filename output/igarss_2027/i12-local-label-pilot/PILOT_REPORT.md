# I12 pilot results · western Nepal

The 24 fitted checkpoints and all 40 evaluations were verified on the same 75 test tiles. Each model and budget used the same three nested draws from distinct Nepal training blocks. All trained arms used 60 AdamW steps, batch size four, and the 0.50 cutoff. The means and sample standard deviations describe the three draws. Evaluation measures agreement with NLCMS 2022.

| Model | Local tiles | Arm | Forest IoU (%) | Precision (%) | Recall (%) | FPR (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| prithvi | 0 | source-only-fixed | 65.08 | 84.36 | 74.98 | 22.14 |
| prithvi | 0 | source-only-kp-calibrated | 71.28 | 79.85 | 87.95 | 37.08 |
| prithvi | 4 | threshold-only | 69.62 ± 3.90 | 72.75 | 95.47 | 61.78 |
| prithvi | 4 | adapted | 73.52 ± 1.00 | 82.45 | 87.48 | 32.91 |
| prithvi | 4 | local-only | 74.65 ± 0.72 | 82.70 | 88.74 | 30.80 |
| prithvi | 16 | threshold-only | 71.64 ± 0.22 | 74.23 | 96.18 | 57.69 |
| prithvi | 16 | adapted | 75.43 ± 0.77 | 79.82 | 93.33 | 40.14 |
| prithvi | 16 | local-only | 78.36 ± 0.60 | 86.13 | 89.39 | 26.48 |
| unet | 0 | source-only-fixed | 66.89 | 67.35 | 99.07 | 75.93 |
| unet | 0 | source-only-kp-calibrated | 62.00 | 62.01 | 99.98 | 96.39 |
| unet | 4 | threshold-only | 69.12 ± 1.03 | 74.62 | 91.39 | 49.96 |
| unet | 4 | adapted | 84.47 ± 1.32 | 90.03 | 93.12 | 15.65 |
| unet | 4 | local-only | 84.88 ± 2.29 | 89.50 | 94.62 | 16.20 |
| unet | 16 | threshold-only | 69.75 ± 0.31 | 72.29 | 95.52 | 58.06 |
| unet | 16 | adapted | 84.16 ± 0.55 | 91.94 | 90.69 | 12.18 |
| unet | 16 | local-only | 85.99 ± 1.26 | 91.24 | 93.74 | 13.36 |

## Paired adaptation gain over threshold adjustment

| Model | Local tiles | IoU gain (pp), one per draw |
| --- | ---: | --- |
| prithvi | 4 | +0.43, +8.85, +2.42 |
| prithvi | 16 | +4.42, +4.31, +2.65 |
| unet | 4 | +17.56, +14.57, +13.92 |
| unet | 16 | +14.70, +14.41, +14.12 |
