# Forest segmentation diagnostic probes

Six frozen systems, paired test pixels, and source-selected checkpoints.

## Proposal metrics for Prithvi versus U-Net

| KP group | Prithvi loss (pp) | U-Net loss (pp) | Transfer advantage A (pp) | Deployment advantage B (pp) |
|---|---:|---:|---:|---:|
| A | +9.07 | +0.11 | -8.96 | +5.44 |
| B | -1.16 | -1.39 | -0.23 | +5.16 |
| C | -2.25 | +0.85 | +3.10 | -6.23 |
| D | -0.08 | +2.69 | +2.77 | +7.45 |
| E | +5.70 | +1.80 | -3.90 | +7.15 |
| Mean | +2.26 | +0.81 | -1.44 | +3.80 |

Prithvi lost less in 2/5 groups (A range -8.96 to +3.10 pp) and scored higher when held out in 4/5 (B range -6.23 to +7.45 pp). The joint hypothesis required positive means for both.

## KP test target

| Model | Training | IoU at 0.5 | Recall | False-positive rate | AUROC | Brier | Target oracle IoU | Oracle threshold | Edge IoU | Interior IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net | Local | 32.26% | 44.62% | 12.27% | 79.21% | 0.145 | 37.42% | 0.25 | 24.15% | 36.83% |
| U-Net | Foreign | 7.28% | 10.67% | 6.69% | 66.29% | 0.221 | 25.34% | 0.05 | 7.14% | 7.13% |
| U-Net | Held | 31.66% | 48.61% | 17.06% | 78.28% | 0.157 | 36.44% | 0.23 | 25.83% | 34.12% |
| Prithvi | Local | 37.12% | 49.94% | 10.22% | 80.51% | 0.139 | 39.15% | 0.22 | 24.80% | 44.21% |
| Prithvi | Foreign | 7.66% | 8.30% | 1.03% | 69.30% | 0.207 | 22.32% | 0.05 | 3.24% | 10.26% |
| Prithvi | Held | 35.32% | 50.99% | 12.67% | 81.37% | 0.142 | 39.00% | 0.21 | 25.24% | 40.94% |
| U-Net+SE | Local | 33.29% | 47.05% | 13.53% | 79.41% | 0.148 | 38.11% | 0.24 | 25.03% | 37.93% |
| U-Net+SE | Foreign | 0.83% | 0.88% | 0.46% | 66.70% | 0.227 | 18.15% | 0.05 | 0.45% | 1.16% |
| U-Net+SE | Held | 32.25% | 47.62% | 15.45% | 77.36% | 0.153 | 34.49% | 0.31 | 25.25% | 35.98% |
| U-Net+MFF+SE | Local | 36.60% | 58.98% | 21.64% | 79.46% | 0.162 | 38.00% | 0.38 | 30.41% | 39.21% |
| U-Net+MFF+SE | Foreign | 25.64% | 57.41% | 37.40% | 64.43% | 0.310 | 26.75% | 0.15 | 30.64% | 23.26% |
| U-Net+MFF+SE | Held | 32.94% | 50.33% | 17.32% | 77.70% | 0.156 | 34.08% | 0.40 | 26.22% | 36.38% |
| SegFormer B3 | Local | 33.70% | 45.94% | 10.89% | 79.35% | 0.153 | 36.99% | 0.16 | 23.15% | 39.74% |
| SegFormer B3 | Foreign | 22.33% | 31.10% | 9.32% | 70.21% | 0.195 | 28.18% | 0.05 | 16.54% | 25.52% |
| SegFormer B3 | Held | 34.14% | 51.63% | 18.99% | 75.57% | 0.164 | 35.36% | 0.31 | 26.95% | 37.24% |
| VMamba-Tiny | Local | 35.15% | 59.34% | 24.85% | 76.84% | 0.176 | 35.96% | 0.36 | 31.46% | 37.24% |
| VMamba-Tiny | Foreign | 21.42% | 30.37% | 11.71% | 70.05% | 0.191 | 30.42% | 0.05 | 17.30% | 23.53% |
| VMamba-Tiny | Held | 31.78% | 49.00% | 18.45% | 76.50% | 0.167 | 34.93% | 0.21 | 26.43% | 34.92% |

Edge support: 277,804 forest and 340,672 non-forest pixels. Interior support: 552,226 forest and 1,902,635 non-forest pixels.

## Nepal test target

| Model | Training | IoU at 0.5 | Recall | False-positive rate | AUROC | Brier | Target oracle IoU | Oracle threshold | Edge IoU | Interior IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net | Local | 87.99% | 95.48% | 12.38% | 97.73% | 0.054 | 87.99% | 0.49 | 71.05% | 97.22% |
| U-Net | Foreign | 66.89% | 99.07% | 75.93% | 83.61% | 0.211 | 70.19% | 0.73 | 56.28% | 72.98% |
| Prithvi | Local | 80.93% | 90.90% | 25.05% | 92.74% | 0.090 | 81.28% | 0.39 | 54.87% | 96.27% |
| Prithvi | Foreign | 65.08% | 74.98% | 22.14% | 85.34% | 0.164 | 72.09% | 0.21 | 40.31% | 76.84% |
| U-Net+SE | Local | 87.96% | 94.30% | 10.99% | 97.70% | 0.053 | 88.07% | 0.42 | 70.46% | 97.43% |
| U-Net+SE | Foreign | 71.51% | 99.59% | 62.80% | 91.20% | 0.165 | 77.57% | 0.80 | 57.29% | 79.26% |
| U-Net+MFF+SE | Local | 87.77% | 96.86% | 16.01% | 97.70% | 0.056 | 88.02% | 0.58 | 71.72% | 96.92% |
| U-Net+MFF+SE | Foreign | 65.34% | 99.61% | 82.03% | 90.21% | 0.205 | 75.37% | 0.85 | 56.35% | 69.93% |
| SegFormer B3 | Local | 85.32% | 93.27% | 16.19% | 96.29% | 0.068 | 85.47% | 0.42 | 63.52% | 97.40% |
| SegFormer B3 | Foreign | 75.51% | 93.02% | 36.78% | 88.49% | 0.131 | 75.52% | 0.52 | 55.27% | 86.44% |
| VMamba-Tiny | Local | 78.75% | 91.80% | 30.82% | 90.86% | 0.106 | 78.80% | 0.46 | 54.28% | 92.40% |
| VMamba-Tiny | Foreign | 63.24% | 88.24% | 66.42% | 73.06% | 0.222 | 66.19% | 0.19 | 51.10% | 68.34% |

Edge support: 645,536 forest and 513,371 non-forest pixels. Interior support: 1,466,384 forest and 772,899 non-forest pixels.

## Reading the probes

- The diagnostic tables weight districts equally. The stitched KP holdouts in this table use district weights, and the primary proposal table weights each region equally.
- The target oracle fits one threshold per model and condition over 0.05–0.95 using target labels. Treat its headroom as exploratory. Select deployment thresholds using source validation.
- AUROC uses 0.001 probability bins. Brier is the mean squared probability error. Each metric averages districts where it is defined.
- Edge slices use known four-neighbour reference transitions expanded by two grid steps. Transitions into ignored pixels do not count as forest edges. Edge and interior also differ in class mix.
- SRTM elevation and Copernicus forest context require verified spatial alignment. KP archive tile footprints are still unavailable.
