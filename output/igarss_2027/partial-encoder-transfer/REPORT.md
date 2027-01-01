# Partial encoder training on matched transfer splits

District-macro forest IoU (%). Differences are paired by seed, in percentage points.

| Model | Train | Test | Frozen mean | Partial mean | Paired difference ± SD |
| --- | --- | --- | ---: | ---: | ---: |
| prithvi | K | KP | 36.35 | 37.34 | +0.99 ± 1.22 |
| prithvi | K | NP | 66.36 | 69.05 | +2.68 ± 1.23 |
| prithvi | K-A | KP | 17.96 | 15.28 | -2.68 ± 3.00 |
| dofa | K | KP | 23.70 | 26.08 | +2.38 ± 0.91 |
| dofa | K | NP | 45.27 | 52.21 | +6.94 ± 4.29 |
| dofa | K-A | KP | 12.05 | 10.26 | -1.78 ± 2.30 |
| terramind | K | KP | 35.02 | 35.63 | +0.61 ± 0.82 |
| terramind | K | NP | 69.72 | 68.39 | -1.33 ± 1.52 |
| terramind | K-A | KP | 11.09 | 13.60 | +2.51 ± 7.23 |
