# Track A follow-up results

The candidate did not meet the approved overall decision rule. The fitted policies target the same calibration FPR but achieve different FPRs on evaluation. The recall differences below describe operating-point trade-offs. They do not establish an improvement at matched FPR.

Primary setting uses four local tiles and a 5% FPR target. Means are descriptive across the 15 checkpoints and ten draws per district. Each draw pools its three held folds before computing rates.

| District | Pooled recall / FPR | Safeguard recall / FPR | Recall difference at observed FPRs | Joint wins |
| --- | --- | --- | ---: | ---: |
| Hangu | 27.57% / 2.93% | 40.97% / 7.47% | +13.40 pp | 0/150 |
| Karak | 16.58% / 0.53% | 44.92% / 5.19% | +28.34 pp | 0/150 |
| Kohistan | 45.56% / 3.90% | 49.21% / 6.05% | +3.65 pp | 0/150 |

Equal-district recall gain was +15.13 pp. The candidate exceeded the cap in 60.7% of settings, compared with 6.9% for pooling. 0 of three districts met the district mean criterion.

## Baseline performance

| District | Method | Recall | Realized FPR | Cap violations |
| --- | --- | ---: | ---: | ---: |
| Hangu | local | 46.44% | 9.87% | 83.3% |
| Hangu | pooled | 27.57% | 2.93% | 16.0% |
| Hangu | remote | 26.25% | 2.69% | 13.3% |
| Hangu | safeguard | 40.97% | 7.47% | 74.0% |
| Hangu | shrinkage | 36.77% | 5.12% | 46.7% |
| Karak | local | 51.11% | 6.84% | 64.0% |
| Karak | pooled | 16.58% | 0.53% | 0.0% |
| Karak | remote | 14.88% | 0.44% | 0.0% |
| Karak | safeguard | 44.92% | 5.19% | 50.7% |
| Karak | shrinkage | 28.95% | 1.58% | 0.0% |
| Kohistan | local | 58.09% | 8.22% | 79.3% |
| Kohistan | pooled | 45.56% | 3.90% | 4.7% |
| Kohistan | remote | 44.72% | 3.77% | 6.7% |
| Kohistan | safeguard | 49.21% | 6.05% | 57.3% |
| Kohistan | shrinkage | 50.11% | 4.92% | 45.3% |

## Interpretation limits

Identical local draws were shared across recipes and methods. The paired bootstrap samples held tiles with replacement within an existing district, sharing weights across checkpoints and draws and holding fitted cutoffs fixed. Its intervals and the tile-deletion ranges are conditional sensitivity estimates. The archive was previously inspected and acquisition footprints remain unverified.

The ceiling is a fold-specific target-label diagnostic. Summed fold ceilings allow one cutoff per fold. Its difference from policy recall quantifies unused headroom only at feasible realized operating points. All raw results retain cap violations.

[All operating points](operating_points.csv) · [District table](district_summary.csv) · [Architecture table](model_summary.csv) · [Source macro](source_macro.csv) · [Budget sensitivity](budget_sensitivity.csv) · [Paired sensitivity](source_sensitivity.csv) · [Operating points figure](recall_fpr.png)
