# VMamba-Tiny geographic-transfer pilot

Completed 2026-12-27 02:01 Pacific Standard Time.

Three fits completed: pooled KP, KP excluding Group A, and Nepal. Each used 84 fixed training tiles, seed 42, and source-validation checkpoint selection.

The six-band system used 29,936,592 frozen encoder parameters and 258,305 trainable head parameters. The encoder used the official ImageNet VMamba-Tiny s2l5 weights with a fixed six-band stem adaptation.

| Architecture | A within IoU | A held-out IoU | A drop (pp) | Nepal→KP IoU | KP→Nepal IoU |
|---|---:|---:|---:|---:|---:|
| U-Net | 7.87% | 7.76% | +0.11 | 7.28% | 66.89% |
| Prithvi | 22.27% | 13.21% | +9.07 | 7.66% | 65.08% |
| U-Net+SE | 8.93% | 6.44% | +2.49 | 0.83% | 71.51% |
| U-Net+MFF+SE | 20.19% | 2.91% | +17.28 | 25.64% | 65.34% |
| SegFormer B3 | 19.36% | 17.82% | +1.54 | 22.33% | 75.51% |
| VMamba-Tiny | 22.38% | 15.81% | +6.57 | 21.42% | 63.24% |

VMamba local IoU was 35.15% on KP and 78.75% on Nepal. On Nepal with Other Wooded Land masked, it was 80.48% with Nepal training and 64.86% with KP training.

| VMamba target | Forest precision | Forest recall |
|---|---:|---:|
| Group A, held out | 40.52% | 26.08% |
| Nepal to KP | 49.92% | 30.37% |
| KP to Nepal | 71.57% | 88.24% |
| Nepal local | 84.37% | 91.80% |

Group A is the only regional exclusion in this pilot. The comparison changes backbone, initialization and decoder, so differences are system-level results. Cross-country tests also change year, imagery processing and reference product.
