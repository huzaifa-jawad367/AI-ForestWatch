# Morning report · Nepal 2022 forest segmentation

Generated 2026-12-26 13:22 Pacific Standard Time.

Both models trained on the same 84 HLS tiles and selected checkpoints
on the same 30 validation tiles. Forest IoU was measured once on
the same 75 reserved spatial tiles across 9 districts
using the 2022 Nepal NLCMS reference and a fixed probability threshold of 0.5.
The nearest reserved test tile was 6.72 km from training.

## Training and test results

| Model | Epochs | Best epoch | Validation loss | Pooled Forest IoU | Equal-district Forest IoU |
|---|---:|---:|---:|---:|---:|
| U-Net | 23 | 18 | 0.3104 | 88.88% | 87.99% |
| Prithvi | 28 | 23 | 0.5581 | 81.27% | 80.93% |

## District results

| District | Test tiles | Forest pixels | U-Net IoU | Prithvi IoU |
|---|---:|---:|---:|---:|
| Achham | 2 | 44,807 | 91.55% | 87.26% |
| Baitadi | 10 | 266,424 | 82.40% | 66.23% |
| Bajhang | 8 | 129,537 | 78.02% | 69.65% |
| Bajura | 4 | 83,151 | 85.63% | 81.91% |
| Dadeldhura | 12 | 482,693 | 94.86% | 90.40% |
| Darchula | 10 | 255,484 | 79.35% | 71.67% |
| Doti | 11 | 394,602 | 92.78% | 84.57% |
| Kailali | 10 | 299,810 | 94.00% | 88.50% |
| Kanchanpur | 8 | 155,412 | 93.31% | 88.19% |

## Other Wooded Land sensitivity

Masked 79,316 Other Wooded Land pixels in the saved predictions.

| Model | Pooled Forest IoU | Equal-district Forest IoU |
|---|---:|---:|
| U-Net | 90.83% | 90.04% |
| Prithvi | 82.85% | 82.62% |

Prithvi minus U-Net equal-district IoU was -7.06 percentage points before masking and -7.42 points after masking.

## Interpretation

This one-seed 2022 Nepal pilot measures agreement with the NLCMS map on spatially reserved tiles.
The paired regional-exclusion and Nepal–KP experiments are separate from this pilot.

Runtime, source validation history, model initialization fingerprints, checkpoint hashes,
and tile-level confusion counts are available in the run directory.
