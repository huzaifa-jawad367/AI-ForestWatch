# VMamba-Tiny · seven-fit geographic transfer matrix

Seven fits are complete. The pooled KP, KP excluding Group A, and Nepal fits were reused from the pilot. The four new fits exclude Groups B, C, D, and E.
Each fit used 84 fixed training tiles, seed 42, and source-validation checkpoint selection. The ImageNet-pretrained VMamba-Tiny encoder stayed frozen with its fixed six-band input adaptation. Only the 258,305-parameter segmentation head was trained.

## Paired KP results

| Group | Test tiles | Within KP IoU | Held-out IoU | Drop (pp) |
|---|---:|---:|---:|---:|
| A | 15 | 22.38% | 15.81% | +6.57 |
| B | 8 | 30.87% | 25.15% | +5.72 |
| C | 16 | 31.69% | 34.73% | -3.05 |
| D | 21 | 54.18% | 49.90% | +4.29 |
| E | 10 | 39.54% | 37.43% | +2.11 |
| Mean | 70 | 35.73% | 32.60% | +3.13 |

## Architecture comparison

| Architecture | A held out | B held out | C held out | D held out | E held out | Mean held out | Mean drop (pp) | KP local | Nepal → KP | Nepal local | KP → Nepal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net | 7.76% | 28.82% | 36.01% | 53.82% | 33.44% | 31.97% | +0.81 | 32.26% | 7.28% | 87.99% | 66.89% |
| Prithvi | 13.21% | 33.98% | 29.78% | 61.27% | 40.59% | 35.77% | +2.26 | 37.12% | 7.66% | 80.93% | 65.08% |
| U-Net+SE | 6.44% | 30.18% | 37.32% | 54.56% | 34.02% | 32.50% | +1.24 | 33.29% | 0.83% | 87.96% | 71.51% |
| U-Net+MFF+SE | 2.91% | 33.76% | 40.47% | 55.01% | 31.95% | 32.82% | +3.85 | 36.60% | 25.64% | 87.77% | 65.34% |
| SegFormer B3 | 17.82% | 31.62% | 34.96% | 53.95% | 32.75% | 34.22% | +0.21 | 33.70% | 22.33% | 85.32% | 75.51% |
| VMamba-Tiny | 15.81% | 25.15% | 34.73% | 49.90% | 37.43% | 32.60% | +3.13 | 35.15% | 21.42% | 78.75% | 63.24% |

With Other Wooded Land masked, VMamba reached 80.48% on local Nepal and 64.86% on KP → Nepal.

IoU is district-macro Forest IoU. The KP mean gives each of the five holdouts equal weight. Model comparisons include differences in backbone, initialization, and decoder. Cross-country tests also change imagery year, processing, and reference product.
