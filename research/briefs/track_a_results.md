# Track A results · Regional recoverability and adaptive calibration

**Decision.** Go to Track B to test whether differences in recoverability and the limits of threshold transfer recur on genuinely independent geographies. No-go on taking the tested shrinkage or local-calibration rules forward as a validated improvement. At a 5% target false-positive rate (FPR) with two requested local source labels, the pooled equal-information threshold gave **44.66% Forest recall at 5.26% realized FPR**. Local fitting gave **52.29% recall at 14.95% FPR**. Primary shrinkage gave **41.40% recall at 5.14% FPR**. These are means over the eight latest minimum-loss checkpoints and three local-label draws on the previously inspected test archive. In this report, FPR is the share of reference non-Forest pixels predicted as Forest. Forest recall is the share of reference Forest pixels detected. [Policy summary](../08_track_a/tables/primary_policy_summary.csv) · [Joint budget comparisons](../08_track_a/tables/joint_budget_comparisons.csv)

## Coverage and safeguards

The frozen larger release includes 1,162 tiles. Track A used all 116 eligible validation sources across 17 filename regions and all 117 previously inspected test sources across 16 regions, with 5,707,718 and 5,633,002 known pixels respectively. The 929 training tiles were outside Track A fitting and evaluation. Tor Ghar has validation support only. We analyzed **58 unique checkpoints**: both retained policies for all eight latest RGB/MS recipes, 26 eligible historical cached configurations, and 16 additional checkpoints scored through frozen inference on validation. The latter include the paired-depth controls and completed SegFormer tuning configurations. The audited comparison inventory excludes unknown-membership Model 69, diagnostic smokes and configurations without a trained checkpoint. Test comparisons use the full latest roster; older and additional runs contribute validation cross-fit instead. Every eligible model in the audited roster and compatible minimum-loss checkpoint discovered under the Experiment B directory enters at least one of those cohorts. [Cached roster](../08_track_a/tables/model_roster.csv) · [Frozen inference roster](../08_track_a/tables/extra_roster.csv) · [Exact membership](../08_track_a/tables/partitions.csv)

Caches were checked against archived SHA-256 records, common encoded masks, valid pixels and the pinned split. Missing predictions were obtained with strict checkpoint loading and four 128-pixel quadrants per 256-pixel source, with frozen preprocessing and no gradient updates. We verified unique image hashes in the 1,162-row source registry and disjoint calibration and evaluation IDs. The pickles lack a verified per-source footprint/date manifest, so nearby or overlapping geography remains possible even with distinct IDs and image hashes. Validation also informed historical checkpoint retention, and the archive test has prior exposure. No reserved independent evaluation data was used. Local adaptation within a known filename region and unlabeled transfer to a region absent from local calibration are distinct claims. [Verification](../08_track_a/logs/verification.json) · [Latest support replay](../08_track_a/tables/latest_alignment.csv) · [Phase 6 assumption audit](../06_hypothesis_validation/methodological_assumption_audit.md)

<div class="page-break"></div>

## A1 and A2 · Recoverability and prevalence

The tie-aware frontier uses the evaluation labels to estimate the highest attainable recall under each FPR cap (1%, 5%, 10%, 20%). It describes the frozen score's ranking and cannot establish a deployable cutoff. Headroom is defined only when the default itself meets the cap. At 5%, the default met the cap in **29 of 128** latest minimum-loss region–model comparisons. On these 29 cases the mean headroom was **6.22 points**, with median **3.89 points**. Across all 16 test regions, the region-mean 5% frontier ranged from **9.2% in Abbottabad** to **63.7% in Karak**. Upper Dir's high default recall coincided with high FPR. The diagnostic is therefore more informative than comparing default recall alone.

| Archived test region | Observed AP | AP at 25% Forest prevalence | Recall at 0.50 | FPR at 0.50 | Max recall at 5% FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Abbottabad | 33.8% | 31.7% | 12.3% | 8.1% | 9.2% |
| Hangu | 11.4% | 45.9% | 47.2% | 17.5% | 19.4% |
| Haripur | 68.1% | 76.5% | 45.8% | 3.5% | 53.1% |
| Karak | 73.0% | 82.6% | 68.2% | 6.6% | 63.7% |
| Upper Dir | 76.1% | 57.5% | 77.8% | 31.9% | 29.6% |

Entries are averages across eight recipe-level results on identical support. Standardization reweights empirical class-conditional rates to a chosen target prior. Across recipes, observed and common-25%-prior regional AP ranks had Spearman correlations of **0.62–0.78**. Regional spread remains large, so prevalence does not explain the whole descriptive pattern. These results leave class-conditional differences, between-source offsets, scene composition and reference quality as alternatives. The output includes priors of 10%, 25% and 50% and a source-macro AP view using only sources with both classes. Recalculation reproduced all 24 overlapping Phase 6 AP and common-prior AP rows to machine precision. [All regions and priors](../08_track_a/tables/complete_regions.csv) · [Per-source results](../08_track_a/tables/recoverability_sources.csv)

![Regional discrimination and attainable recall](../08_track_a/figures/regional_recoverability.png)

<div class="page-break"></div>

## A3–A5 · Threshold fitting, label budget and shrinkage

For the latest archive test, historical validation provided calibration. For all configurations on validation, three repeated, region-stratified three-fold partitions held out whole sources. For each target region and partition, policies received the same local sample draw where applicable. The pooled equal-information rule combines other-region sources with the same sampled local sources. The remote-only threshold is a reference for zero local labels. Local-only fitting selects a threshold from the local sample's nonforest survival curve. The prior-adjusted baseline changes the decision using local prevalence and logistic calibration on remote scores. Reoptimizing an intercept-shifted monotone score under the same FPR objective leaves the underlying cutoff unchanged, represented by the prior-only matched-FPR reference. Six fixed shrinkage variants integrate local data through class-conditional survival curves or cutoff logits. Fitting used the same 0.001 threshold grid plus a zero-prediction endpoint. The exact evaluation frontier in A1 remains separate.

| Method, two requested local tiles | Forest recall | Realized FPR | Runs within 5% FPR |
| --- | ---: | ---: | ---: |
| Default 0.50 | 70.78% | 15.23% | 0/24 |
| Global, remote only | 44.80% | 5.30% | 3/24 |
| Global, same labels | 44.66% | 5.26% | 3/24 |
| Local prior correction | 38.06% | 8.09% | 8/24 |
| Local threshold | 52.29% | 14.95% | 0/24 |
| CDF shrinkage, primary | 41.40% | 5.14% | 10/24 |
| CDF shrinkage, stronger pooling | 41.04% | 4.84% | 13/24 |
| Logit shrinkage, weakest pooling | 49.74% | 8.38% | 0/24 |

The 24 rows are repeated model/partition settings on common sources. They are descriptive. Budget exceedance is visible for the pooled baseline too. Under local-only fitting, increasing supervision from one requested tile to all available tiles lowered mean realized FPR from **24.27% to 8.40%**, while recall moved from **56.40% to 43.72%**. Median across-draw local threshold SD fell from **0.061** at one tile to **0.043** at two and **0.005** at four. The median region supplied only 5.5 tiles at the all-available budget. Deterministic full-sample thresholds produce zero draw variance by construction. A tile budget is a whole-mask supervision proxy and can include tens of thousands of spatially correlated pixel labels.

No tested policy achieved the joint criterion of at least **+2 pp recall** versus equal-information pooling, no FPR increase, and realized FPR within target in any of the archived minimum-loss model/draw settings, across the four budgets and six label-budget choices. The two-label primary shrinkage contrast was near null at the 1% cap (14.29% vs 14.32% recall), and lost recall at 5%, 10% and 20%. Different logit variants recovered recall by allowing more false positives. [All fitted policy comparisons](../08_track_a/tables/policy_pooled.csv) · [Budget compliance and gains](../08_track_a/tables/joint_budget_comparisons.csv) · [Threshold stability](../08_track_a/tables/threshold_stability.csv)

<div class="page-break"></div>

## Local supervision and robustness

![Recall and false positives across local label budgets](../08_track_a/figures/local_budget.png)

## A6 · Robustness and influence

At the two-tile, 5% target setting, primary shrinkage lost recall for all eight latest minimum-loss recipes on average across label draws, with differences of about **−2.2 to −4.5 points**. The same comparison lost about **3.6 points** on latest accuracy-selected test checkpoints and roughly **1.9–2.2 points** in the three validation cohorts. A paired region bootstrap for the primary archive contrast gives **−3.26 pp recall [−13.63, +6.12]** and **−0.12 pp FPR [−2.20, +1.15]**. These are conditional sensitivity intervals, not inference over independent models, pixels or training draws. They hold fitted policies fixed. Leaving out any single evaluation source kept the recall contrast negative (−3.70 to −2.24 pp). Leaving out an entire region could reverse it (−4.92 to +3.67 pp). Upper Dir carried a large negative contribution. Positive regional recall deltas can coexist with excess local false positives. [Paired regional bootstrap and deletion sensitivity](../08_track_a/tables/paired_robustness.csv) · [Regional deltas](../08_track_a/tables/regional_shrinkage_deltas.csv.gz)

## Scientific implications and next decision

- **Supported:** Regional recoverability under the same burden differs materially on this archive. Common-prevalence summaries change the regional ordering while leaving discrimination differences.
- **Challenged:** A small local labeled sample can reliably transfer a region-specific FPR threshold. More tiles stabilized estimates without guaranteeing evaluation-budget compliance.
- **No support for a robust positive result:** The fixed shrinkage family did not beat the strong pooled policy under the declared joint endpoint. The confidence intervals and region sensitivity leave conditional gains open. The results do not rule out all adaptive procedures.
- **IGARSS:** Published studies already document local threshold selection. The potentially defensible contribution is separating score limits from achieved policy gains under protected geographic evaluation, and measuring when adaptation cannot satisfy the same error burden. The AFW archive motivates that contribution. It supplies retrospective evidence rather than independent confirmation. [Natural Forests threshold precedent](https://pmc.ncbi.nlm.nih.gov/articles/PMC12615789/) · [Geographic threshold comparison](https://www.sciencedirect.com/science/article/pii/S1470160X26004826)

**Track B recommendation:** Go for geographic validation of the diagnostic and a pooled baseline with auditable burden control. Use verified footprints and independent reference support as the entry condition. Then run the planned six geographic holdouts only after authorization, expanding to 18 only if it addresses interpretation-changing training-seed uncertainty. A prospective adaptation follow-up should first compare conservative source-group calibration, systematic sampling of local labels and a declared fallback when effective class support is weak. Develop or choose settings on separate development groups. Avoid choosing a shrinkage strength using the results above and treating the same archive as confirmation. Track B was not started.

[Reproduction commands](../08_track_a/README.md) · [Saved protocol](../08_track_a/protocol.md) · [Cached execution and hashes](../08_track_a/logs/execution.json) · [Frozen inference runtime](../08_track_a/logs/inference_execution.json)


