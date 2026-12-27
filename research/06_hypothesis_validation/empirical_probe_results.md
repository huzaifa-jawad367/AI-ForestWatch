# Empirical probe results

All probes use historical, previously inspected sources and frozen outputs. New data were not loaded. No probability cutoff, fusion mechanism or model was fitted. The [probe plan](empirical_probe_plan.md) was saved before execution. The [runner](scripts/probes.py) includes independent hand-check fixtures for confusion, AP/ROC and cost. The [console](logs/probes-console.txt) and [execution manifest](logs/execution.json) give exact loaded hashes, runtime and environment. Results are copyright-independent internal summaries of existing predictions.

## P6-01 · Evaluation integrity and weight-only sensitivity

All **32 cached maps** passed archived SHA-based identity, source-set membership against the pinned corrected manifest, complete 256×256 source array shape, bitwise-equal targets/masks and source order within each split, and exact hard-confusion replay at 0.50. There were 116 validation sources / 5,707,718 known pixels and 117 archived test sources / 5,633,002 known pixels (29.02% Forest). Manifest role names are pairwise disjoint. Checkpoint hashes were matched across archive records, without rehashing weight binaries. Recorded inference used four 128×128 quadrants. [Alignment](tables/alignment.csv) · [Archive evaluator](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

Fixed Vanilla MS minimum-loss quadrant decisions yielded **53.40% Forest IoU** on full support, **53.34%** on the reachable 248×248 footprint and **51.91%** with legacy positional multiplicities on those same decisions. Removing border support drops 357,779 labelled pixels, and repeating legacy counts gives 356,923,628 occurrences. Thus exclusion contributes −0.06 pp and conditional repeat weighting −1.43 pp in this counterfactual. The total −1.49 pp is distinct from the historical ~1.9 pp combined difference on two other checkpoints. No subtraction across these cases identifies the context effect. [Weights and counts](tables/geometry_weight_only.csv) · [Historical aggregate](../../Docs/7-sampling-test-and-model69-comparison.md)

## P6-02 · Regional exact score ordering

Original MS Vanilla and stock MFF+SE, 3 seeds and same 116 labelled validation sources per seed, showed the following seed means. Karak had six sources, 309,180 labelled pixels and 10.87% Forest. Hangu had six, 258,628 and 4.54% Forest. Global support is 26.37% Forest.

| Group | Observed AP Vanilla / MFF+SE | AP at common 25% prevalence | Precision at exact recall ≥80% | Best F1 minus fixed 0.50 (pp), Vanilla / MFF+SE |
| --- | --- | --- | --- | --- |
| Karak | 32.97 / 43.77% | 56.20 / 66.06% | 26.73 / 35.18% | 27.13 / 28.99 |
| Hangu | 22.11 / 23.22% | 61.16 / 63.57% | 12.25 / 14.36% | 1.97 / 1.14 |
| All | 74.73 / 74.59% | 73.48 / 73.34% | 62.93 / 62.48% | 0.07 / 0.06 |

The raw Hangu–Karak AP ordering reverses for Vanilla at matched prevalence. The within-Karak MFF+SE advantage survives exact ties and common prevalence on all sources. Removing **karak_2015_10.pkl** reverses the exact high-recall precision contrast in seeds 42 and 2024 (−0.26 and −5.77 pp). Thus prevalence/grid alone cannot account for the full-sample Karak contrast, but source influence prevents a robust local superiority claim. Exact AP is descriptive (not probability calibration); maxima are retrospective. Threshold transfer was deferred because the available evidence could not establish adequate independent support. AFW-3c85f7e896e89962, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-81d0f4bbefe289cf, AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d. [Exact summaries](tables/regional_exact.csv) · [Per-source AP](tables/regional_sources.csv) · [Source removal](tables/regional_leave_one_out.csv) · [Prior grid](../../Docs/30-large-dataset-validation-pr-analysis.md)

![Regional average precision with and without common prevalence](figures/regional_ap.png)

## P6-03 · Checkpoint-selection pairing and XF01

Archived validation and test both reproduce the 8/8 pattern of higher accuracy and lower Forest recall for accuracy-selected checkpoints. Archived test Forest IoU falls for seven. Results below are accuracy-selected minus loss-selected. Cost ratios are hypothetical scenario weights.

| Seed-42 recipe | Δ accuracy / Forest recall / Forest IoU (pp) | Δ false positives / false negatives | Pooled break-even | Leave-one-source range |
| --- | --- | --- | --- | --- |
| Vanilla MS | +0.51 / −10.96 / −3.26 | −208,049 / +179,157 | 1.16 | 1.10–1.23 |
| SE MS | +0.42 / −3.12 / −0.55 | −74,418 / +50,960 | 1.46 | 1.34–1.61 |
| MFF+SE MS | +0.27 / −7.37 / −2.44 | −135,589 / +120,458 | 1.13 | 1.07–1.17 |
| SegFormer MS | +0.43 / −7.32 / −2.30 | −143,851 / +119,636 | 1.20 | 1.16–1.26 |
| Vanilla RGB | +0.51 / −14.30 / −4.78 | −262,433 / +233,747 | 1.12 | 1.07–1.21 |
| SE RGB | +0.46 / −3.80 / −0.79 | −87,732 / +62,075 | 1.41 | 1.37–1.55 |
| MFF+SE RGB | +0.35 / −0.21 / +0.37 | −23,308 / +3,487 | 6.68 | 3.99–18.54 |
| SegFormer RGB | +1.25 / −8.51 / −1.69 | −209,308 / +139,125 | 1.50 | 1.43–1.65 |

At r=2, pooled loss favors loss-selected for seven pairs. Five have conditional paired-source bootstrap intervals for Δloss excluding zero, without familywise adjustment. Vanilla MS loss rises by 2.67 pp with interval 1.25–4.16 pp. In equal-source weighting, accuracy-selected MFF+SE RGB dominates. Its large ratio is denominator-sensitive and moves to 8.20 at common prevalence. SE MS moves 1.46→2.15 under equal-source weighting. Validation and test ratios also differ (MFF+SE RGB 3.20 vs 6.68). Across 16 filename groups, recall decline counts range from 6/16 (MFF+SE RGB) to 16/16 (Vanilla MS and RGB). Score trade-offs therefore vary by source and estimator. Shared sources, one seed and two checkpoints per model warrant conditional uncertainty rather than independent replication or real forestry cost. AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Archived test](tables/policy_test.csv) · [Validation](tables/policy_val.csv) · [Prefix detail](tables/policy_regions_test.csv) · [Paired source confusion](tables/policy_sources_test.csv) · [Original results](../../Docs/55-eight-model-latest-retraining-results.md)

![Class and cost trade-offs](figures/policy_tradeoff.png)

## P6-04–P6-08 · Supporting, negative and limited findings

- **P6-04 shared error.** On the selected Vanilla MS/SegFormer MS pair, common Forest error is **39.15%** (149,146 / 380,968) ≤1 pixel from known transitions and **7.85%** (39,954 / 509,102) >10 pixels. Nonforest counterparts 35.93% and 2.88%. Shared-right/disagreement counts on the exact same support are available. Upper Dir has 171,621 total shared errors, a raw count confounded by source size. Observation-quality proxy matching for this archived test was unverified, and label causality was deferred. AFW-2efbdf80e00587e6, AFW-631767e8af9ec181. [Grouped counts](tables/hard_pixels.csv)
- **P6-05 hypothetical flips.** Vanilla's equal-cost advantage over SegFormer is 6,537 errors. The strict reversal can be constructed with **3,269** favorable flips (0.058% of known pixels), even in the most permissive one-source edge restriction. The tested construction leaves Vanilla ahead in Forest IoU (e.g. 53.27% vs 50.72% for the ≤2-pixel scenario). At omission cost 2 the advantage needs **42,945** flips (0.762%) and the single-source restriction is insufficient. Result is a bounded scenario, with no statistical estimate of label error or true Forest ranking. Same IDs as P6-04. [Tipping points](tables/reference_flips.csv)
- **P6-06 complementarity.** Forest oracle recall falls 84.95→82.43% as nonforest oracle recall rises 92.52→95.95%. Across 561,245 loss-selected pair disagreements, larger signed absolute margin has AUROC 0.600 for Vanilla correctness (0.608 in the accuracy-selected pair), but the fixed margin chooser and mean2 produce the same decisions apart from possible ties. This equivalence is expected for two binary scores straddling 0.50. At minimum loss neither improves Vanilla Forest IoU (52.92% versus 53.40%) despite better overall accuracy (81.62% versus 80.98%). This challenges simple confidence selection as a new contribution and does not test a learned selector. Same IDs and eight-roster context in P6-03. [Rules](tables/complement_rules.csv) · [Disagreement](tables/complement_disagreement.csv)
- **P6-07 kinetics.** 54.5% target still favors full MFF+SE (6,510 steps / 40.58 min versus 12,555 / 54.04 min). At 53.0%, MFF+SE was faster in updates, slower in wall time. Only Vanilla achieves 54.8%. One pair, 60 points each; stage-4 perturbation evidence remains operator-specific. AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Targets](tables/target_crossings.csv) · [Factorial limits](../../Docs/47-paired-depth-followup-analysis.md)
- **P6-08 spectral.** Loss-selected MS minus RGB Forest IoU is positive across four families (+0.70 to +1.66 pp) with leave-one-source positive for all four. Forest recall falls in two. Vanilla Karak IoU reverses from +4.46 pp at minimum loss to −6.11 pp at maximum accuracy. This narrows the claim to recipes/operating points rather than intrinsic extra-band value. Four pairs draw from the latest seed-42 roster. [By prefix and policy](tables/spectral_paired.csv) · [Class rescue/harm by source](tables/spectral_source_rescue.csv)

No probe supported geographic extrapolation, calibrated probabilities, true-label errors, learned routing, or causal component attribution. Source-disjoint checks, observed-label correspondence, and independent best-policy effects are separate questions. [Assumption audit](methodological_assumption_audit.md)

The seed-42 regional curves below visualize the same prespecified P6-02 estimand. Every distinct score cut is retained in four compressed CSVs under tables. The visualization's separate [command and runtime](logs/exact-pr-console.txt) and [script](scripts/plot_exact_pr.py) use the exact cached arrays already covered by the main execution manifest.

![Exact score PR curves in Karak and Hangu](figures/regional_exact_pr.png)

