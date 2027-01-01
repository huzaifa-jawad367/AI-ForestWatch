# Phase 7 · Shared KP-2020 georeferenced transfer evaluation

**14 optical checkpoint evaluations and one AlphaEarth evaluation on the same 60 test tiles and common valid-pixel mask.** The cohort spans 15 KP districts and uses JRC Global Forest Cover 2020 v4. The optical systems use newly exported 2020 HLS inputs. AlphaEarth uses annual embeddings and the Nepal-trained linear SVM. All trained systems started from checkpoints already fitted in Nepal. The four core optical systems contribute three seeds each. SegFormer and VMamba contribute one each.

## Shared cohort results

| System | Checkpoints | Forest IoU | Precision | Recall | Average precision |
| --- | --- | --- | --- | --- | --- |
| Prithvi-EO-2.0-300M | 3 | 43.06% | 62.90% | 59.18% | 67.06% |
| TerraMind 1.0 Base | 3 | 36.54% | 61.11% | 51.41% | 61.56% |
| DOFA-Base | 3 | 31.66% | 38.41% | 70.57% | 46.99% |
| U-Net | 3 | 48.16% | 73.21% | 61.46% | 74.91% |
| SegFormer B3 | 1 | 43.58% | 72.25% | 58.14% | 69.82% |
| VMamba-Tiny | 1 | 39.32% | 48.22% | 68.63% | 56.11% |
| AlphaEarth + linear SVM | 1 | 31.34% | 84.81% | 36.01% | 80.40% |

U-Net led fixed-rule Forest IoU at **48.16%**. AlphaEarth scored **31.34%** at its original SVM cutoff and had the highest average precision, **80.40%**. The fixed model rules are 0.50 for optical probability outputs and zero margin for AlphaEarth. The ranking diagnostic uses the respective continuous scores. Model inputs and cutoff policies are properties of each tested pipeline.

## Nepal reference-map agreement

| Comparison on 75 Nepal tiles | Forest IoU | Precision | Recall | Accuracy |
| --- | --- | --- | --- | --- |
| JRC 2020 evaluated against NLCMS 2022 | 83.32% | 86.75% | 95.44% | 88.64% |

The KP-2020 result gives a shared spatially verified target for the optical pipelines and AlphaEarth. The move from KP-2015 changes footprints, year, imagery processing, and reference maps together. Isolating radiometry would require paired TOA and surface-reflectance inputs for the same target tiles and acquisitions. Nepal JRC–NLCMS agreement is an inter-product comparison.

## Evidence

[Per-checkpoint metrics](../../../output/igarss_2027/paper-strengthening-audits/i7/shared-cohort-results.json) · [KP HLS export status](../../../output/igarss_2027/paper-strengthening-audits/i7/kp-export-status.json) · [Nepal reference agreement](../../../output/igarss_2027/paper-strengthening-audits/i7/nepal-reference-agreement.json) · [Frozen KP-2020 cohort](../../../output/igarss_2027/alphaearth-linear-svm/nepal-to-kp-jrc2020/manifest.json)
