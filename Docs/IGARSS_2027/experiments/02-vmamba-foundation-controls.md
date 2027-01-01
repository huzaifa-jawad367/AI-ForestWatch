# Phase 2 · VMamba architecture and training controls

The seven-fit VMamba-Tiny matrix uses the original seed-42 84-tile protocol with an ImageNet-pretrained frozen encoder and a trained segmentation head. The three initial fits were reused in the seven-fit matrix. VMamba serves as a generic pretrained vision comparator.

## Frozen-encoder transfer

| KP group | Within IoU | Held-out IoU | Exclusion drop (pp) |
| --- | --- | --- | --- |
| A | 22.38% | 15.81% | +6.57 |
| B | 30.87% | 25.15% | +5.72 |
| C | 31.69% | 34.73% | -3.05 |
| D | 54.18% | 49.90% | +4.29 |
| E | 39.54% | 37.43% | +2.11 |
| Mean | 35.73% | 32.60% | +3.13 |

The frozen checkpoint scored 35.15% on local KP, 78.75% on local Nepal, 21.42% on Nepal → KP, and 63.24% on KP → Nepal.

## End-to-end checks

| KP training regime | Training tiles | KP Forest IoU | Nepal Forest IoU |
| --- | --- | --- | --- |
| Frozen ImageNet encoder, train head | 84 | 35.15% | 63.24% |
| End-to-end | 84 | 36.89% | 62.92% |
| End-to-end | 639 | 37.52% | 72.71% |

From 84 to 639 training tiles, end-to-end KP IoU increased 0.63 points and Nepal IoU increased 9.80 points on the same test cohorts. The frozen-to-end-to-end comparison also changes learning rate and stochastic-depth behavior. A separate 929-tile, 17-district archive fit at native 256 × 256 achieved 36.90% on 117 original test tiles. Its different split, geometry, and test tiles make it a separate archive benchmark.

## Evidence

[Seven-fit matrix](../../../output/igarss_2027/vmamba-matrix/MATRIX_REPORT.md) · [84-tile end-to-end result](../../../output/igarss_2027/vmamba-end-to-end/FINETUNE_REPORT.md) · [639-tile result](../../../output/igarss_2027/vmamba-full-archive/FINETUNE_REPORT.md) · [929-tile archive result](../../../output/igarss_2027/vmamba-aiforestwatch-complete/FINETUNE_REPORT.md)
