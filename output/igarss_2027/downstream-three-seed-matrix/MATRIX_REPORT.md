# Additional three-seed transfer comparisons

Forest IoU is district-macro. Mean ± sample SD across the three seeds. KP held-out IoU and exclusion drop equally average the five KP groups.

| System | KP local IoU | KP held-out IoU | KP exclusion drop (pp) | Nepal → KP IoU | Nepal local IoU | KP → Nepal IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VMamba-Tiny (frozen) | 35.01 ± 0.35 | 33.55 ± 0.90 | 2.07 ± 1.16 | 19.96 ± 1.29 | 78.71 ± 0.16 | 63.37 ± 0.51 |
| SegFormer B3 | 30.86 ± 3.01 | 31.99 ± 2.29 | -0.10 ± 0.72 | 19.06 ± 4.05 | 85.74 ± 0.38 | 71.13 ± 1.81 |
| U-Net + SE | 34.42 ± 0.29 | 31.90 ± 0.67 | 2.79 ± 0.83 | 7.19 ± 4.78 | 87.94 ± 0.25 | 71.43 ± 4.63 |
| U-Net + MFF + SE | 31.98 ± 4.06 | 31.29 ± 0.75 | 1.26 ± 3.29 | 12.90 ± 11.49 | 87.98 ± 0.26 | 66.85 ± 2.64 |
