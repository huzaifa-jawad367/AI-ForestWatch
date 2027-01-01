# I12 from zero to 32 local tiles

Metrics are district-macro on the fixed 75-tile Nepal test cohort. Means and sample SDs use five draws for nonzero budgets.

| Model | Tiles | Arm | Rate | Steps | IoU mean | IoU SD | FPR mean | Recall mean |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prithvi | 0 | source-only-fixed | -- | -- | 65.08 | -- | 22.14 | 74.98 |
| prithvi | 0 | source-only-kp-calibrated | -- | -- | 71.28 | -- | 37.08 | 87.95 |
| prithvi | 4 | adapted | 0.0001 | 60 | 74.10 | 1.10 | 34.80 | 89.08 |
| prithvi | 4 | adapted | 0.001 | 60 | 76.55 | 1.45 | 30.61 | 90.68 |
| prithvi | 4 | local-only | 0.0001 | 60 | 70.29 | 5.26 | 56.09 | 92.98 |
| prithvi | 4 | local-only | 0.001 | 60 | 75.33 | 1.24 | 32.78 | 90.47 |
| prithvi | 4 | threshold-only | -- | -- | 70.58 | 3.06 | 56.00 | 94.36 |
| prithvi | 16 | adapted | 0.0001 | 60 | 75.20 | 0.56 | 35.60 | 91.08 |
| prithvi | 16 | adapted | 0.001 | 60 | 79.36 | 0.32 | 28.59 | 91.24 |
| prithvi | 16 | local-only | 0.0001 | 60 | 72.24 | 6.21 | 52.57 | 93.87 |
| prithvi | 16 | local-only | 0.001 | 60 | 78.93 | 0.73 | 31.57 | 91.94 |
| prithvi | 16 | threshold-only | -- | -- | 71.55 | 0.46 | 50.31 | 93.28 |
| prithvi | 32 | adapted | 0.0001 | 60 | 75.47 | 0.27 | 34.62 | 90.94 |
| prithvi | 32 | adapted | 0.0001 | 120 | 77.40 | 0.25 | 32.91 | 91.47 |
| prithvi | 32 | adapted | 0.001 | 60 | 79.87 | 0.26 | 29.11 | 91.54 |
| prithvi | 32 | adapted | 0.001 | 120 | 80.38 | 0.46 | 27.12 | 91.33 |
| prithvi | 32 | local-only | 0.0001 | 60 | 75.02 | 1.74 | 47.80 | 95.45 |
| prithvi | 32 | local-only | 0.0001 | 120 | 77.48 | 0.32 | 34.90 | 91.51 |
| prithvi | 32 | local-only | 0.001 | 60 | 79.39 | 0.66 | 31.87 | 92.02 |
| prithvi | 32 | local-only | 0.001 | 120 | 80.27 | 0.18 | 25.94 | 90.62 |
| prithvi | 32 | threshold-only | -- | -- | 70.24 | 3.57 | 48.24 | 90.96 |
| unet | 0 | source-only-fixed | -- | -- | 66.89 | -- | 75.93 | 99.07 |
| unet | 0 | source-only-kp-calibrated | -- | -- | 62.00 | -- | 96.39 | 99.98 |
| unet | 4 | adapted | 3e-05 | 60 | 84.74 | 1.10 | 16.44 | 93.76 |
| unet | 4 | adapted | 0.0003 | 60 | 85.12 | 3.77 | 16.20 | 94.63 |
| unet | 4 | local-only | 3e-05 | 60 | 83.94 | 1.05 | 18.57 | 94.39 |
| unet | 4 | local-only | 0.0003 | 60 | 85.40 | 2.34 | 16.00 | 94.86 |
| unet | 4 | threshold-only | -- | -- | 69.45 | 0.87 | 52.08 | 92.68 |
| unet | 16 | adapted | 3e-05 | 60 | 84.59 | 0.79 | 13.78 | 91.88 |
| unet | 16 | adapted | 0.0003 | 60 | 86.44 | 1.60 | 13.16 | 93.95 |
| unet | 16 | local-only | 3e-05 | 60 | 84.64 | 0.65 | 14.34 | 92.96 |
| unet | 16 | local-only | 0.0003 | 60 | 86.97 | 0.56 | 14.07 | 95.19 |
| unet | 16 | threshold-only | -- | -- | 69.83 | 0.30 | 56.54 | 94.99 |
| unet | 32 | adapted | 3e-05 | 60 | 84.30 | 0.56 | 12.19 | 90.67 |
| unet | 32 | adapted | 3e-05 | 120 | 85.88 | 0.27 | 13.56 | 93.18 |
| unet | 32 | adapted | 0.0003 | 60 | 86.41 | 0.56 | 11.62 | 93.32 |
| unet | 32 | adapted | 0.0003 | 120 | 86.41 | 1.32 | 13.33 | 93.89 |
| unet | 32 | local-only | 3e-05 | 60 | 84.67 | 0.53 | 14.16 | 93.04 |
| unet | 32 | local-only | 3e-05 | 120 | 85.81 | 0.55 | 13.09 | 93.11 |
| unet | 32 | local-only | 0.0003 | 60 | 86.25 | 0.59 | 11.68 | 93.37 |
| unet | 32 | local-only | 0.0003 | 120 | 86.46 | 0.89 | 11.85 | 93.15 |
| unet | 32 | threshold-only | -- | -- | 69.80 | 0.33 | 57.21 | 95.24 |
