# Phase 6 · Threshold, model selection, and test-tile sensitivity

I1 and I3 audited 170 saved evaluations, including the 54 new source-budget evaluations. The follow-up inferred source-validation probabilities for 129 checkpoints. It also compared 60 fixed-target regional exclusion pairs and 84 paired transfer and scaling contrasts. I2 considered 21 deployment cases from five KP exclusions and two country directions across three seeds. These are evaluation passes on existing checkpoints.

## I1 · Operating cutoff and score ranking

| Direction | System | IoU at 0.50 | Source-selected cutoff IoU | Target-swept IoU | Average precision | FPR at 0.50 |
| --- | --- | --- | --- | --- | --- | --- |
| Nepal → KP | Prithvi-EO-2.0-300M | 6.46% | 8.33% | 28.18% | 46.36% | 0.83% |
| Nepal → KP | TerraMind 1.0 Base | 7.70% | 9.28% | 28.37% | 39.24% | 4.19% |
| Nepal → KP | DOFA-Base | 23.98% | 25.43% | 26.00% | 35.96% | 41.97% |
| Nepal → KP | U-Net | 7.98% | 8.46% | 28.99% | 36.01% | 5.55% |
| KP → Nepal | Prithvi-EO-2.0-300M | 66.36% | 71.71% | 72.04% | 88.60% | 25.33% |
| KP → Nepal | TerraMind 1.0 Base | 69.72% | 65.05% | 74.10% | 88.54% | 72.07% |
| KP → Nepal | DOFA-Base | 45.27% | 63.96% | 65.27% | 76.54% | 32.08% |
| KP → Nepal | U-Net | 69.52% | 64.13% | 75.29% | 90.73% | 68.56% |

The table averages district-macro results over the three seeds at 84 tiles. The source-selected cutoff maximizes IoU on source validation. The target-swept value maximizes IoU on labeled target pixels and measures retrospective headroom. Ranking and threshold sweeps use binned probability scores. Nepal → KP illustrates the effect of a decision threshold. DOFA leads fixed-cutoff IoU while Prithvi has higher average precision and a much lower false-positive rate. For the five KP exclusions, the leading Prithvi–U-Net gap shrinks from 3.44 points at 0.50 to about 0.95 points at the source-selected cutoff.

## I2 · Model selection regret

| Decision rule | Cases | Mean regret (pp) | Candidate systems |
| --- | --- | --- | --- |
| Source-validation IoU | 21 | 4.45 | 4 |
| Continuous score-rank agreement | 21 | 5.10 | 4 |
| Weighted feature distance | 21 | 8.18 | 3 |
| Mean prediction confidence | 21 | 6.04 | 4 |

Regret is the difference in target Forest IoU between the rule’s choice and the best candidate in hindsight. The feature-distance rule is restricted to the three systems with frozen embeddings, so its hindsight benchmark uses a smaller roster. The source-validation rule’s mean regret was 2.41 points for KP exclusions, 16.00 points for Nepal → KP, and 3.09 points for KP → Nepal. These shared cohorts support a descriptive audit of model choice.

## I3 · Sensitivity to weighting and influential test tiles

| System | Mean exclusion drop, district-macro (pp) | Mean exclusion drop, pixel-pooled (pp) | Cases with a sign flip under one-tile deletion |
| --- | --- | --- | --- |
| Prithvi-EO-2.0-300M | +1.07 | +0.51 | 8 |
| TerraMind 1.0 Base | +1.94 | +2.01 | 6 |
| DOFA-Base | -4.54 | -3.23 | 7 |
| U-Net | +0.18 | -0.53 | 5 |

There are 15 region-by-seed cases per system. Four KP districts have a single test tile. The KP deletion analysis measures influence on this archive. The Nepal paired intervals resample the same verified test blocks for both arms and describe target-cohort sensitivity conditional on the chosen fits.

## Evidence

[Threshold and ranking diagnostics](../../../output/igarss_2027/paper-strengthening-audits/i1-diagnostics.json) · [Source-selected thresholds](../../../output/igarss_2027/paper-strengthening-audits/i1-source-thresholds.json) · [Selection rules and regret](../../../output/igarss_2027/paper-strengthening-audits/i2-model-selection.json) · [Confidence baseline](../../../output/igarss_2027/paper-strengthening-audits/i2-confidence-baseline.json) · [Per-evaluation leverage](../../../output/igarss_2027/paper-strengthening-audits/i3-leverage.json) · [Fixed-region pairs](../../../output/igarss_2027/paper-strengthening-audits/i1-i3-fixed-region-pairs.json) · [Paired contrasts](../../../output/igarss_2027/paper-strengthening-audits/i3-paired-contrasts.json)
