# Eight-system three-seed transfer comparison

Forest IoU is district-macro. Mean ± sample SD across the three seeds. KP held-out IoU and exclusion drop equally average the five KP groups.

| System | KP local IoU | KP held-out IoU | KP exclusion drop (pp) | Nepal → KP IoU | Nepal local IoU | KP → Nepal IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dofa | 23.70 ± 1.48 | 28.69 ± 0.37 | -4.54 ± 1.63 | 23.98 ± 0.97 | 73.62 ± 0.55 | 45.27 ± 7.89 |
| terramind | 35.02 ± 0.90 | 33.54 ± 1.01 | 1.94 ± 1.43 | 7.70 ± 0.67 | 80.91 ± 0.14 | 69.72 ± 0.44 |
| prithvi | 36.35 ± 0.89 | 36.14 ± 0.33 | 1.07 ± 1.15 | 6.46 ± 1.06 | 80.99 ± 0.10 | 66.36 ± 1.26 |
| unet | 32.40 ± 0.47 | 32.70 ± 1.56 | 0.18 ± 1.85 | 7.98 ± 4.95 | 87.88 ± 0.19 | 69.52 ± 4.37 |
| VMamba-Tiny (frozen) | 35.01 ± 0.35 | 33.55 ± 0.90 | 2.07 ± 1.16 | 19.96 ± 1.29 | 78.71 ± 0.16 | 63.37 ± 0.51 |
| SegFormer B3 | 30.86 ± 3.01 | 31.99 ± 2.29 | -0.10 ± 0.72 | 19.06 ± 4.05 | 85.74 ± 0.38 | 71.13 ± 1.81 |
| U-Net + SE | 34.42 ± 0.29 | 31.90 ± 0.67 | 2.79 ± 0.83 | 7.19 ± 4.78 | 87.94 ± 0.25 | 71.43 ± 4.63 |
| U-Net + MFF + SE | 31.98 ± 4.06 | 31.29 ± 0.75 | 1.26 ± 3.29 | 12.90 ± 11.49 | 87.98 ± 0.26 | 66.85 ± 2.64 |
