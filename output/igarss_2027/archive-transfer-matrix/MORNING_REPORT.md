# Morning report · KP 2015 and Nepal 2022

Generated 2026-12-26 21:14 Pacific Standard Time.

**Primary matrix:** 14/14 complete, including 2 reused Nepal fits.
**Architecture extension:** 21/21 complete.

The queue used 84 training tiles per fit, seed 42, source-validation checkpoint selection, and a fixed 0.5 Forest threshold. KP uses archived 2015 top-of-atmosphere imagery and filename-district holdouts. Nepal uses 2022 HLS and NLCMS labels on spatially reserved blocks. The KP tile locations cannot confirm the proposed spatial buffers.

## Five KP regional exclusions

| Group | Test tiles | U-Net within | U-Net held | Prithvi within | Prithvi held | Prithvi transfer advantage (pp) | Prithvi held-out advantage (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 15 | 7.87% | 7.76% | 22.27% | 13.21% | -8.96 | +5.44 |
| B | 8 | 27.43% | 28.82% | 32.82% | 33.98% | -0.23 | +5.16 |
| C | 16 | 36.86% | 36.01% | 27.53% | 29.78% | +3.10 | -6.23 |
| D | 21 | 56.51% | 53.82% | 61.18% | 61.27% | +2.77 | +7.45 |
| E | 10 | 35.23% | 33.44% | 46.29% | 40.59% | -3.90 | +7.15 |
| mean | 70 | 32.78% | 31.97% | 38.02% | 35.77% | -1.44 | +3.80 |

Prithvi lost 1.44 points more on average and had 3.80 points higher held-out IoU. The two-part Prithvi hypothesis is not supported in this pilot.
Prithvi had a smaller drop in 2/5 regions and higher held-out IoU in 4/5. The transfer advantage ranged from -8.96 to +3.10 points.

## Regional summary by architecture

| Architecture | Within IoU | Held-out IoU | Drop (pp) |
|---|---:|---:|---:|
| U-Net | 32.78% | 31.97% | +0.81 |
| Prithvi | 38.02% | 35.77% | +2.26 |
| U-Net+SE | 33.75% | 32.50% | +1.24 |
| U-Net+MFF+SE | 36.67% | 32.82% | +3.85 |
| SegFormer B3 | 34.43% | 34.22% | +0.21 |

## Bidirectional transfer on fixed target tiles

| Architecture | KP local | Nepal→KP | Nepal local | KP→Nepal |
|---|---:|---:|---:|---:|
| U-Net | 32.26% | 7.28% | 87.99% | 66.89% |
| Prithvi | 37.12% | 7.66% | 80.93% | 65.08% |
| U-Net+SE | 33.29% | 0.83% | 87.96% | 71.51% |
| U-Net+MFF+SE | 36.60% | 25.64% | 87.77% | 65.34% |
| SegFormer B3 | 33.70% | 22.33% | 85.32% | 75.51% |

Cross-country transfer combines changes in geography, year, imagery processing, and reference map. The numbers describe agreement with the target reference.

## Nepal label sensitivity

Removing Other Wooded Land changes the Prithvi minus U-Net margin as follows.

| Training source | All valid pixels (pp) | Other Wooded Land masked (pp) |
|---|---:|---:|
| Nepal | -7.06 | -7.42 |
| KP | -1.81 | -1.98 |

## Run counts

| Model | Completed or reused | Total epochs | Epoch time (min) |
|---|---:|---:|---:|
| U-Net | 7/7 | 113 | 1.8 |
| Prithvi | 7/7 | 104 | 0.1 |
| U-Net+SE | 7/7 | 116 | 1.9 |
| U-Net+MFF+SE | 7/7 | 120 | 2.9 |
| SegFormer B3 | 7/7 | 81 | 1.3 |
