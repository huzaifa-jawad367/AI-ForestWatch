# Evaluation methodology review and frozen-score checks

This review compares evaluation designs, not numerical leaderboards across datasets. AI-ForestWatch Track B uses Karak, Hangu and Kohistan as source-disjoint filename-district holdouts, with 66, 40 and 186 test tiles respectively. It excludes the held district from train, checkpoint selection and calibration in its fold. The split is exploratory, without independently verified acquisition dates or footprints. For the split checks and historical leakage, see the [dataset audit](../10_dataset_audit/REPORT.md).

## Papers to compare

| Paper and reading pointer | Data and experiment | Comparison with AI-ForestWatch |
|---|---|---|
| [Zulfiqar et al., AI-ForestWatch, JARS 2021](https://doi.org/10.1117/1.JRS.15.024518) ([full text](https://annuszulfiqar2021.github.io/papers/jars-spie-accepted-work.pdf), §3.2.3 and Tables 4–6) | Multispectral Landsat UNet, random 80/10/10 assignment of 256-pixel patches across study districts, 128-pixel training crops and raster-scan inference. Reports accuracy and class metrics. Annual map inference and change analysis use a 2015 training reference. | Closest task and data lineage. The original split can include separate parts of the same district in train and test. Our leave-district-out experiment tests a different question. Annual predictions should not be read as independently validated temporal segmentation. Keep quadrant evaluation as a geometry sensitivity, because stitched stride 8 is a separate evaluator. |
| [Ploton et al., Nature Communications 2020](https://doi.org/10.1038/s41467-020-18321-y) ([full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486894/), spatial validation and buffered leave-one-out) | Mapping Central African forest biomass with random forests. Compares nonspatial, spatial and distance-buffered validation to expose the effects of proximity. | Strong spatial validation comparator. We do district exclusion and content screening, but cannot yet implement their coordinate-based buffer. Our leave-one-tile-out result is sensitivity of fixed predictions, rather than spatial retraining. |
| [Myroniuk et al., Remote Sensing 2020](https://www.mdpi.com/2072-4292/12/1/187), methods and forest-product comparison | Forest masks in fragmented Ukrainian landscapes using Landsat time series and reference observations, with independent stratified accuracy assessment. Evaluates product-specific canopy-cover thresholds and fragmentation-related errors. | Strong forestry comparator. Their thresholds binarize canopy-cover products and support accuracy assessment. Our thresholds operate on model scores, with an explicit held-out false-positive budget and a separate calibration transfer test. |
| [Tong, Feng and Li, Science Advances 2018](https://doi.org/10.1126/sciadv.aao1659) ([full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/), Algorithm 1 and NP-ROC) | Binary classification with a type-I error cap. Selects an order statistic on held-out negative examples with an explicit probability-of-violation bound under its sampling assumptions. | Closest metric and calibration precedent. Our ceiling is an ordinary empirical ROC operating point. Our transferred cutoff fits a nominal empirical cap on other districts. Pixel dependence and geographic distribution shift preclude treating the NP bound as a guarantee for our protocol. |
| [Marsocci et al., PANGAEA, IEEE](https://ieeexplore.ieee.org/document/11272118) ([open manuscript](https://arxiv.org/abs/2412.04204)) | Benchmark across tasks, sensors and temporal settings. Includes supervised UNet and ViT controls and tests limited-label adaptation. | Use a strong supervised control with the same bands, labels and held support. The benchmark provides an adaptation precedent. A separate control is needed to isolate pretrained weights from backbone, preprocessing and channel changes. |
| [CrossEarth, IEEE TPAMI](https://doi.org/10.1109/TPAMI.2025.3649001) ([open text](https://arxiv.org/html/2410.22629), §V and Tables II–V) | Source-to-unseen-target segmentation across 28 benchmark settings, including region and spectral shifts. Reports class IoU and mIoU under source-only domain generalization. | Our remote threshold is similarly evaluated without target labels. Track A local calibration uses target labels on separate tiles and belongs in its own comparison. The held-label ceiling is diagnostic. Report class IoU alongside low-FPR recall to make the connection clear. |
| [Doerksen and Kerner, EarthShift, 2026 preprint](https://arxiv.org/html/2605.29330v1), §§3.4–3.5 | Pairs in-distribution and out-of-distribution EO evaluations across multiple shift types, including season, year and geography. Compares foundation models with generic and supervised baselines. | Use separate tests to make separate claims about geography and time. Track B compares performance across separate district models and is not a controlled geographic performance-drop estimate against a matched in-distribution baseline. No verified time-transfer test exists here. |
| [Neumann et al., ForTy, Scientific Data 2026](https://doi.org/10.1038/s41597-026-08299-5), Global Validation of Forest Types | Global 10 m forest-type product validated on 8,190 resolved expert-labeled sites with stratified sampling. | Our existing zone-holdout diagnostic reuses ForTy scores. It demonstrates uneven threshold transport on another product, with results sensitive to weighting. It does not test AFW checkpoints or a local adaptation method externally. See the [external protocol](../09_track_b/external-forty-gvft/protocol.md). |

This is targeted methodology triage. The PANGAEA comparison uses publisher and author material for the benchmark-level claims. No exhaustive novelty claim is warranted. Geographic holdouts, forest threshold sensitivity and recall at a constrained FPR all have precedents. The candidate applied contribution is the paired interpretation of **how a separately fitted threshold travels and how much recall the same frozen scores allow at a common cap**, with a stronger controlled training comparison if it replicates.

## Frozen-score audit

Recomputed 45 stitched maps across five recipes, three districts and three seeds. The pooled calculations reproduce archived recall ceilings, transferred recall and realized FPR at 1%, 5% and 10%. Ties are kept together. The equally weighted tile analysis assigns each tile equal total mass over its valid pixels, retaining its within-tile prevalence. It rescales evaluation only and leaves every transferred cutoff fixed. Tile deletion recomputes the ceiling, retains the transferred threshold and removes the same tile across all Vanilla seeds before averaging. Deletion ranges are descriptive sensitivity, not confidence intervals. All 45 evaluations use previously inspected sources.

| Vanilla at the 5% cap | Transferred recall / realized FPR | Transferred precision | Pooled ceiling | Equal-tile ceiling | Ceiling after deleting any one tile |
|---|---:|---:|---:|---:|---:|
| Karak | 13.91% / 0.36% | 87.00% | 46.13% | 44.51% | 44.64–47.89% |
| Hangu | 31.70% / 3.72% | 29.24% | 36.87% | 29.92% | 32.38–38.15% |
| Kohistan | 45.77% / 3.91% | 84.95% | 52.48% | 55.41% | 51.99–53.07% |

The table averages three seeds over shared test tiles. Per-run precision and achieved FPR are available for transferred and retrospective operating points. At 5%, the 15 architecture-by-seed pairings all give Karak a higher ceiling than Hangu, and Karak a larger numerical ceiling-to-transferred recall difference than either other district under pooled weighting. Hangu two of 15 and Kohistan one of 15 transferred operating points exceeded 5%. Those cases must be marked over budget, even when the mean FPR is below the cap. A difference from a transferred point that exceeds the cap is not unused feasible headroom.

| Pooled Vanilla ceiling | 1% FPR | 5% FPR | 10% FPR |
|---|---:|---:|---:|
| Karak | 23.41% | 46.13% | 61.34% |
| Hangu | 19.04% | 36.87% | 49.96% |
| Kohistan | 16.97% | 52.48% | 71.62% |

Hangu is lower than Karak on the three pooled means, but Hangu versus Karak deletion ranges overlap at 1%. Kohistan has the lowest pooled Vanilla ceiling at 1%. Avoid a budget-independent district ranking. At 5%, Hangu's ceiling dropping about 7 points under tile weighting is also worth showing. The available provenance screen found no verified cross-role image matches, so there were no confirmed overlap exclusions to apply.

## Training changes already completed

| District | Balanced sampling, change in 5%-cap recall | Weighted CE, change in 5%-cap recall |
|---|---:|---:|
| Karak | +5.82 pp | +0.15 pp |
| Hangu | +3.04 pp | +8.45 pp |
| Kohistan | +2.57 pp | −2.09 pp |

Balanced sampling passed the seed-42 screen. Its transferred recall and FPR both decreased in all three districts. Weighted CE missed the screen. The six runs support a targeted replication decision. They provide no evidence of a deployed recall gain at matched FPR. [Six-run results](../../../AI-ForestWatch-investigation/research/investigation/runs/presentation.md)

## What to carry into the next experiments

- Compare on identical valid pixels and matched input bands. Report Forest IoU and accuracy alongside low-FPR recall. Name the cutoff or calibration rule used.
- Report a transferred operating point as recall, precision and realized FPR together. For a new calibration rule, use equal-information pooling and a conservative negative-score baseline with source-aware uncertainty. Report cap violations alongside recall.
- Use the 5% low-FPR figure and retain 1% and 10% as sensitivity. Geographic transfer is a claim about these three held filename districts. Seasonal transfer requires dated imagery and valid independent references.
- Present seed spread and tile deletion separately. Source footprint or acquisition grouping remains the missing step for a spatial block uncertainty estimate.

[Low-FPR figure (PDF)](low_fpr_comparison.pdf) · [Operating points](operating_points.csv) · [Tile deletion results](vanilla_leave_one_tile_out.csv) · [Reproduction script](analyze_frozen_scores.py)

Run from the repository root with .venv/Scripts/python.exe research/11_evaluation_review/analyze_frozen_scores.py. The script checks a tied-score example and verifies the pooled rates against the stored evaluation records. No training or checkpoint changes were made.
