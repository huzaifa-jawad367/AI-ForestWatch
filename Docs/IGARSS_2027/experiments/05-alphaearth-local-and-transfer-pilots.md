# Phase 5 · AlphaEarth local and external pilots

The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind. The 2022 Nepal pilot averages annual 10 m embeddings on the 30 m evaluation grid and normalizes the resulting features. A linear SVM was fitted on 344,064 labeled pixels sampled from the same 84 Nepal training tiles. The 30 source-validation tiles selected C = 1. The test cutoff is zero SVM margin.

## Local western Nepal · 75 fixed test tiles

| Local Nepal model | Forest IoU |
|---|---:|
| AlphaEarth + linear SVM | 88.89% |
| U-Net | 87.99% |
| U-Net+SE | 87.96% |
| U-Net+MFF+SE | 87.77% |
| SegFormer B3 | 85.32% |
| Prithvi | 80.93% |
| VMamba-Tiny | 78.75% |

District-macro Forest precision **92.89%**, recall **95.27%**, accuracy **93.18%**. Forest IoU with Other Wooded Land masked was **90.93%**.

## Nepal → KP 2020 · 60 fixed JRC tiles

The frozen Nepal SVM achieved **31.34% district-macro Forest IoU**, **84.81% precision**, **36.01% recall**, and **4.40% false-positive rate**. The cohort covers 15 districts with four tiles each. The JRC 2020 reference labels a 30 m cell forest when forest covers at least half of its 10 m cells. JRC labels were used only to evaluate the transferred SVM.

The public annual embeddings begin in 2017. The AlphaEarth comparison uses a georeferenced KP-2020 cohort given the 2015 date and missing footprints of the archived KP cohort. [Phase 7](07-kp-2020-common-cohort.md) evaluates the optical pipelines on the same KP-2020 cohort.

## Evidence

[Local benchmark](../../../output/igarss_2027/alphaearth-linear-svm/BENCHMARK.md) · [Local fit and metrics](../../../output/igarss_2027/alphaearth-linear-svm/results.json) · [Transfer report](../../../output/igarss_2027/alphaearth-linear-svm/nepal-to-kp-jrc2020/TRANSFER_REPORT.md) · [Transfer cohort manifest](../../../output/igarss_2027/alphaearth-linear-svm/nepal-to-kp-jrc2020/manifest.json)
