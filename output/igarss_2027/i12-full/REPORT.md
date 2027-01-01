# I12 Nepal local-label experiment

District-macro forest IoU (%), mean ± sample SD across five paired draws. All cells use the same 75 Nepal test tiles. Controls are single evaluations.

| Model | Local tiles | KP threshold adaptation | KP head adaptation | Nepal-only fit |
| --- | ---: | ---: | ---: | ---: |
| prithvi | 2 | 65.23 ± 10.35 | 69.39 ± 6.07 | 71.51 ± 2.16 |
| prithvi | 4 | 70.58 ± 3.06 | 74.10 ± 1.10 | 75.31 ± 1.25 |
| prithvi | 8 | 70.19 ± 2.51 | 74.75 ± 0.79 | 77.28 ± 2.81 |
| prithvi | 16 | 71.55 ± 0.46 | 75.24 ± 0.61 | 78.83 ± 0.78 |
| unet | 2 | 69.08 ± 1.86 | 82.73 ± 3.84 | 81.35 ± 5.43 |
| unet | 4 | 69.45 ± 0.87 | 84.76 ± 1.10 | 85.44 ± 1.92 |
| unet | 8 | 69.90 ± 0.41 | 84.15 ± 1.23 | 85.97 ± 1.49 |
| unet | 16 | 69.83 ± 0.30 | 84.58 ± 0.75 | 86.47 ± 1.15 |
| dofa | 2 | 63.03 ± 2.25 | 63.34 ± 4.99 | 60.65 ± 8.09 |
| dofa | 4 | 63.00 ± 2.47 | 62.92 ± 6.45 | 64.34 ± 4.89 |
| dofa | 8 | 63.91 ± 0.95 | 61.76 ± 6.16 | 61.78 ± 8.55 |
| dofa | 16 | 64.67 ± 0.49 | 64.88 ± 3.18 | 66.17 ± 4.07 |
| terramind | 2 | 72.17 ± 1.73 | 73.23 ± 3.62 | 73.17 ± 2.96 |
| terramind | 4 | 73.44 ± 0.15 | 75.44 ± 3.46 | 77.24 ± 2.53 |
| terramind | 8 | 73.10 ± 0.38 | 75.89 ± 1.70 | 78.10 ± 2.53 |
| terramind | 16 | 73.32 ± 0.31 | 76.88 ± 0.58 | 79.49 ± 0.53 |

| Model | KP-only at 0.50 | KP-only at source-validation cutoff |
| --- | ---: | ---: |
| prithvi | 65.08 | 71.28 |
| unet | 66.89 | 62.00 |
| dofa | 36.66 | 64.63 |
| terramind | 69.86 | 65.56 |
