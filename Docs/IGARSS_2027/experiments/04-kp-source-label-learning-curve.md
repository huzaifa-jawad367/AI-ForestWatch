# Phase 4 · KP source-label learning curve

**39 new fits and 54 new evaluations.** The results also include 24 evaluations reused from the existing 84-tile checkpoints. At seed 42, six systems were trained at 25% and 50% of each eligible source pool for pooled KP, KP excluding Group A, and KP excluding Group D. Prithvi, DOFA, and TerraMind also trained their heads at 100% of the 639-tile pooled KP pool.

Subsets are nested within each setup. Each larger training set contains the 84 original source tiles and retains the same validation and test cohorts. District-balanced selection adds tiles in a deterministic order. Actual tile counts differ across setups because the eligible pools differ. A dash denotes an endpoint outside the executed matrix.

## District-macro Forest IoU at the fixed 0.50 cutoff

### Pooled KP → KP

| System | 84 tiles | 160 tiles | 320 tiles | 639 tiles |
| --- | --- | --- | --- | --- |
| Prithvi-EO-2.0-300M | 37.12% | 37.44% | 41.74% | 40.10% |
| DOFA-Base | 22.27% | 27.51% | 31.61% | 31.57% |
| TerraMind 1.0 Base | 34.57% | 36.74% | 37.07% | 38.50% |
| U-Net | 32.26% | 34.36% | 38.10% | — |
| U-Net + MFF + SE | 36.60% | 33.32% | 37.00% | — |
| SegFormer B3 | 33.70% | 32.52% | 39.10% | — |

### Pooled KP → western Nepal

| System | 84 tiles | 160 tiles | 320 tiles | 639 tiles |
| --- | --- | --- | --- | --- |
| Prithvi-EO-2.0-300M | 65.08% | 70.95% | 75.75% | 72.54% |
| DOFA-Base | 36.66% | 53.13% | 52.62% | 58.68% |
| TerraMind 1.0 Base | 69.86% | 68.56% | 72.14% | 67.21% |
| U-Net | 66.89% | 65.25% | 70.55% | — |
| U-Net + MFF + SE | 65.34% | 71.46% | 68.81% | — |
| SegFormer B3 | 75.51% | 74.25% | 72.23% | — |

### KP excluding Group A → Group A

| System | 84 tiles | 131 tiles | 261 tiles |
| --- | --- | --- | --- |
| Prithvi-EO-2.0-300M | 13.21% | 11.61% | 17.57% |
| DOFA-Base | 10.15% | 18.76% | 17.90% |
| TerraMind 1.0 Base | 14.96% | 7.45% | 11.35% |
| U-Net | 7.76% | 11.83% | 6.09% |
| U-Net + MFF + SE | 2.91% | 8.91% | 13.73% |
| SegFormer B3 | 17.82% | 4.97% | 9.57% |

### KP excluding Group D → Group D

| System | 84 tiles | 119 tiles | 238 tiles |
| --- | --- | --- | --- |
| Prithvi-EO-2.0-300M | 61.27% | 61.25% | 61.29% |
| DOFA-Base | 47.25% | 47.75% | 47.59% |
| TerraMind 1.0 Base | 56.19% | 56.28% | 58.76% |
| U-Net | 53.82% | 55.59% | 53.71% |
| U-Net + MFF + SE | 55.01% | 55.58% | 53.18% |
| SegFormer B3 | 53.95% | 56.13% | 57.18% |

From 84 to 320 pooled KP training tiles, Prithvi gained 10.67 points on western Nepal. SegFormer gained 5.40 points on KP and lost 3.28 points on Nepal. At 639 pooled tiles, Prithvi and TerraMind scored lower on Nepal than at 320, while DOFA improved. The curves describe one seed and one nested training draw. Only the frozen-encoder systems have a 639-tile endpoint. The design changes training-set size and the composition of added tiles.

## Evidence

[All evaluation metrics, including precision, recall, accuracy and Nepal wooded-land sensitivity](../../../output/igarss_2027/kp-learning-curve-39/results.json) · [Nested tile lists](../../../output/igarss_2027/kp-learning-curve-39/manifest.json) · [Completed run status](../../../output/igarss_2027/kp-learning-curve-39/queue-status.json) · [Paired contrasts and Nepal block intervals](../../../output/igarss_2027/paper-strengthening-audits/i3-paired-contrasts.json)
