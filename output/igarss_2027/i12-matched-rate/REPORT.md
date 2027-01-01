# I12 matched learning rates

All numbers are district-macro scores on the same 75 western Nepal test tiles.
The paired difference is local-only minus KP-adapted IoU across five draws.

| Model | Tiles | Rate | KP-adapted IoU | Local-only IoU | Paired difference ± SD (pp) | Local wins | KP-adapted FPR | Local-only FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prithvi | 4 | 0.0001 | 74.10 | 70.29 | -3.80 ± 5.55 | 2/5 | 34.80 | 56.09 |
| prithvi | 4 | 0.001 | 76.55 | 75.33 | -1.23 ± 1.33 | 2/5 | 30.61 | 32.78 |
| prithvi | 16 | 0.0001 | 75.20 | 72.24 | -2.96 ± 5.85 | 1/5 | 35.60 | 52.57 |
| prithvi | 16 | 0.001 | 79.36 | 78.93 | -0.43 ± 0.43 | 0/5 | 28.59 | 31.57 |
| unet | 4 | 3e-05 | 84.74 | 83.94 | -0.81 ± 1.46 | 2/5 | 16.44 | 18.57 |
| unet | 4 | 0.0003 | 85.12 | 85.40 | +0.28 ± 1.66 | 2/5 | 16.20 | 16.00 |
| unet | 16 | 3e-05 | 84.59 | 84.64 | +0.05 ± 0.71 | 2/5 | 13.78 | 14.34 |
| unet | 16 | 0.0003 | 86.44 | 86.97 | +0.53 ± 1.21 | 4/5 | 13.16 | 14.07 |

## Existing controls

| Model | KP at 0.50 | KP source-validation cutoff | 4 Nepal tiles for cutoff | 16 Nepal tiles for cutoff |
| --- | ---: | ---: | ---: | ---: |
| prithvi | 65.08 | 71.28 | 70.58 | 71.55 |
| unet | 66.89 | 62.00 | 69.45 | 69.83 |
