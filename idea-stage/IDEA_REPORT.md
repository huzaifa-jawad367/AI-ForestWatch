# Forest mapping with local or transferred supervision

**AI Forest Watch · IGARSS 2027 · December 27, 2026**

## 1. Paper framing and verdict

**Accept with Revisions.** Keep the forestry department’s decision at the center. The operational reader is the GIS or remote-sensing analyst tasked with producing a forest mask where local training labels may be unavailable. The decision is whether to reuse a pipeline trained elsewhere and, if so, what omission and commission errors to expect before investing in local labels.

> We compare forest-mapping systems on the same target pixels under local supervision and source-only transfer, measuring how much map agreement changes and which systems retain useful performance across five KP regional exclusions and two KP–western Nepal transfer directions.

This is a new-setting empirical study of a documented decision. Its strongest scientific result separates **absolute held-out performance** from **the penalty for removing local supervision**. A tentative title is *Training Locally or Transferring a Model for Forest Mapping? Evidence from Pakistan and Western Nepal*.

## 2. Closest literature and claim risks

| Prior work | What it establishes and where this study differs |
| --- | --- |
| Ramos-Pollan, Kalaitzis, and Selvam, *Uncertainty and Generalizability in Foundation Models for Earth Observation* (2024) | The closest decision framing. They compare local and external training over 11 areas with eight foundation models for chip-level cover fractions. This study tests dense forest masks, where missed patches and false mapped forest can be recorded directly. [Paper](https://arxiv.org/html/2409.08744) |
| Doerksen and Kerner, *EarthShift* (2026 preprint) | Multi-model robustness evaluation already exists. Its explicit geographic-shift pairs use agricultural field boundaries. This study adds a forest-mask evaluation with fixed-target local-versus-source comparisons in KP and Nepal. [Geographic shift protocol](https://arxiv.org/html/2605.29330v1#S3.SS5) |
| Ge et al., *Deep Learning Model Transfer in Forest Mapping Using Multi-Source Satellite SAR and Optical Images* (2023) | Transfers a forest-inventory model between two Finnish sites with target-plot fine-tuning. This study evaluates dense binary forest extent under source-only transfer. [Paper](https://doi.org/10.3390/rs15215152) |
| Hiebl et al., *Combining specialized Sentinel-2 time series features with AlphaEarth Foundations for forest type mapping* (2026) | Compares embeddings and spectral-temporal inputs for forest-type and broad-leaved-cover tasks. Model breadth and the use of AlphaEarth are established precedents. [Paper](https://isprs-annals.copernicus.org/articles/XI-3-2026/117/2026/) |
| Paluba et al., *GEM-Forest* (2026 preprint) | AlphaEarth plus linear SVM is already a published preprint workflow for global forest and tree-crop mapping. The local Nepal run is a useful comparison on this split. [Preprint](https://essd.copernicus.org/preprints/essd-2026-495/) |

The search retrieved close precedents for the decision, geography tests, and foundation-model benchmarking. It did not retrieve the exact combination of paired dense forest-mask evaluation on these regional exclusions and bidirectional transfer. CCT.26 explicitly invites common-protocol comparisons and work on reference inconsistency. [IGARSS session](https://2027.ieeeigarss.org/community_contributed_themes.php#:~:text=CCT.26)

| Major risk | Concrete defense |
| --- | --- |
| F1. A general claim that model transfer can fail is already established. | Keep the contribution to matched-target changes in Forest IoU, omission, and commission for these pipelines and target cohorts. Preserve the original Prithvi hypothesis and report its mixed outcome. |
| F6. The proposal’s harmonized imagery and spatially verified KP-buffer design differ from the run that was possible. | Call the primary test source-disjoint filename-region exclusions. The KP archive lacks verified footprints. Treat archived KP 2015 TOA versus Nepal 2022 HLS/NLCMS as compound transfer, and describe scores as agreement with target reference maps. Retain Nepal Other Wooded Land sensitivity. |

## 3. What the runs already establish

- The 42-fit or reuse matrix evaluates six pipelines with 84 training tiles per fit, five fixed KP held-out groups totaling 70 test tiles, and 75 spatially reserved Nepal test tiles. The pooled KP control includes training labels from the target region among its 84 tiles. The Nepal local model trains on western Nepal tiles. All main comparisons use seed 42. [Transfer matrix](../output/igarss_2027/vmamba-matrix/MATRIX_REPORT.md)
- Prithvi led mean held-out KP at 35.77% versus U-Net at 31.97%, but lost 2.26 points from the locally represented condition versus 0.81 for U-Net. The specified joint hypothesis failed. SegFormer B3 had the smallest mean drop at 0.21 points and scored 34.22% held out. The absolute score and the drop answer different questions. [Primary comparison and runs](../output/igarss_2027/archive-transfer-matrix/MORNING_REPORT.md)
- A retrospective read of the saved KP matrix found that the best locally represented model changed under exclusion in two of five groups. Choosing that model would have left 2.01 and 0.22 points on the table in those groups, for a five-group mean of 0.45 points among the six systems. This uses held-cohort references for the within-condition ranking and is descriptive. The cross-country comparison produces larger ranking shifts and IoU penalties. [Machine-readable transfer results](../output/igarss_2027/vmamba-matrix/results.json)
- The strongest Nepal-trained system on KP reached 25.64% (U-Net + MFF + SE), against 36.60% for that same system trained on KP. In the reverse direction, KP-trained SegFormer reached 75.51% on Nepal against 85.32% for Nepal-trained SegFormer. Those are 10.96- and 9.81-point differences within model and target. The directions use different references and forest prevalence. [Transfer matrix](../output/igarss_2027/vmamba-matrix/MATRIX_REPORT.md)
- AlphaEarth + linear SVM scored 88.89% versus 87.99% for U-Net on the fixed Nepal test. This is a 0.90-point descriptive gain using a richer embedding input product. Public AlphaEarth annual embeddings start in 2017. The KP 2015 archive is outside that coverage. ImageNet VMamba-Tiny remains a valuable generic vision comparator. [Nepal AlphaEarth run](../output/igarss_2027/alphaearth-linear-svm/BENCHMARK.md) · [AlphaEarth coverage](https://developers.google.com/earth-engine/guides/aef_on_gcs_readme)

## 4. Idea evaluation

| Dimension | Score | Grounds and implication |
| --- | ---: | --- |
| Higher | 6/10 | Model choice changes measured held-out quality. Prithvi led U-Net by 3.80 points in KP, and SegFormer led the tested KP-to-Nepal pipelines. The paper compares available systems. |
| Faster | 5/10 | There is no comparable end-to-end production time measurement across pipelines. If reported, account for extraction, head fitting, and inference. |
| Stronger | 8/10 | The paired exclusions already show a higher held-out score can coexist with a larger transfer loss. Per-region results and a sentinel seed check can qualify that finding. |
| Cheaper | 6/10 | The study measures performance with zero target training labels versus locally available labels. A label-budget curve or measured annotation effort would be required to price the savings. |
| Broader | 7/10 | Two transfer directions and five within-KP exclusions demonstrate varied outcomes. One country pair, one seed, and unverified archive footprints limit geographic inference. |

**Lifecycle and feasibility.** Applied empirical evaluation with much of the core work already complete. The attachment budgets roughly 40 combined active hours. The remaining allocation is unknown. The available GPU is an RTX 5070 Ti with 16 GB VRAM. Re-analysis of saved outputs is low risk. Integration and schedule risks are moderate for one additional frozen encoder and higher for two. Measure feature-cache time and peak VRAM on both sources before spending the remaining run budget. The official deadline is January 11, 2027. [Submission kit](https://2027.ieeeigarss.org/papers/paper_kit.php)

The study probes the assumption that familiar-region scores carry over to unlabeled targets. The practical problem is documented, and current EO foundation checkpoints make a broader paired evaluation feasible. The contribution is a focused empirical result for an operational decision.

## 5. Ranked ideas and execution order

| Rank | Idea and minimum credible test | Decision criterion and effort |
| --- | --- | --- |
| 1 | **Paired transfer penalties and usable map quality.** Use the existing predictions for five KP pairs and two country directions. Plot both absolute held-out Forest IoU and the drop from the same-target local control. Add omission and commission, a one-tile-out influence check where results are fragile, and existing Nepal label sensitivity. | Core submission. Use frozen results and report who changes rank and by how much. A small within-KP decision penalty is informative too. No new GPU fits. |
| 2 | **Add DOFA-Base to all seven source configurations.** Smoke-test one KP and one Nepal tile, including optical wavelengths, reflectance conversion and dense output alignment. Cache the frozen encoder, fit the head on pooled KP and Nepal, and then run all five exclusions with the frozen tile lists and source-validation policy. | Core expansion. Retain it regardless of score once the protocol passes. The full seven configurations distinguish source-specific performance from consistent transfer. Budget 2–4 active hours for first-pass integration and logging, then use measured cache and fit times. [DOFA implementation](https://github.com/zhu-xlab/DOFA) |
| 3 | **Add TerraMind 1.0 Base if the same six bands can be mapped and normalized defensibly.** Use the documented Landsat band remapping as a starting point. Keep inference optical-only for the common-input comparison. Use the same two-source smoke test and seven-configuration gate. | Second full-matrix addition. TerraMind uses Sentinel-trained optical embeddings, so document the Landsat adaptation. Keep seven-fit results if completed. Budget 2–4 active hours for integration and logging, with elapsed runtime open until measured. [TerraTorch Landsat example](https://torchgeo.org/terratorch/1.2.1/guide/terramind/) |
| 4 | **Add a six-band pixel random-forest baseline** if the manuscript needs a low-cost classical option. Use the same source tiles, mask and validation rules. | Optional CPU baseline. Its value is comparison with a simple operational workflow. A Nepal-only raw-band linear SVM is a closer control for the AlphaEarth result if the embedding input question is central. |
| 5 | **Repeat a matched sentinel comparison.** Predefine one substantial failure case, such as KP Group A, and rerun the baseline and chosen EO model under another seed. | Useful if a headline changes by a few points or depends on the hardest region. One repeated case tests seed sensitivity there. Regional replication remains limited to the existing cohort. |
| 6 | **Source-only threshold sensitivity.** Keep the fixed-cutoff result as primary. Fit an alternative on source validation only and compare target omission and commission. | Distinguishes a threshold problem that a GIS analyst can address from a target-label diagnostic. Skip a broad calibration study for this submission. |
| 7 | **Few-local-label curve.** Restore a small number of target-region training tiles at fixed total training count. | Valuable for deciding how many local labels to collect. Defer until the same-target comparison is locked and spatially defensible target sampling is feasible. |
| 8 | **Rebuild a common-year, common-processing benchmark.** Recover the KP tile-origin ledger and reference lineage first. | High scientific value and blocked on provenance. Defer for the conference. Additional checkpoints cannot resolve the country-level confounding. |

**Experiments assessed.** The current matrix, the Nepal AlphaEarth run, and the retrospective rank calculation provide the empirical checks for this assessment. The proposed model additions and additional seed remain untested. If only one model can be added, prioritize one complete DOFA matrix over multiple partial transfer comparisons. Treat the new-model runs as a documented extension to the original Prithvi–U-Net hypothesis.

**Review trade-off.** A separate Codex critique prioritized a second seed for strengthening the existing numerical comparisons. This report prioritizes one additional complete EO model because the professor specifically wants broader foundation-model coverage. Use the seed check first if a narrow lead becomes the headline or if the new encoder cannot pass its compatibility checks. Equal tile counts control the training budget, while regional exclusion also changes the environmental and class composition of the training set.
