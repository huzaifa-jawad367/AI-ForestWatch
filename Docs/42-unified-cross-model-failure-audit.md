# 42. Unified cross-model failure audit

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](41-small-large-membership-and-provenance.md) · [Next](43-training-pipeline-audit.md)

**Experiment period:** 2026-10-18–20. **Documentation consolidation:** 2026-10-28.

**Original report:** `analysis/unified_failure_audit/20261018T204448Z/REPORT.md`. [Experiment artifacts](../analysis/unified_failure_audit/20261018T204448Z). [Original source text](assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/REPORT.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The audit compared aligned source pixels, reproduced eligible checkpoints, measured shared failures and kept Model69 provenance unresolved. Small-dataset evaluations of larger-trained models had leakage and are descriptive only.

A weak deepest MFF skip became a specific mechanistic lead. The pipeline audit separated that lead from loss/label bugs and proposed controlled initialization, input-order and full-training comparisons.

## Recorded protocol, results and evidence

## AI-ForestWatch: unified cross-model failure audit

[Executive findings](#1-executive-findings) · [Provenance](#2-provenance-and-comparability) · [Reproduction](#3-reproduction-gate) · [Performance](#4-global-and-regional-performance) · [Error overlap](#5-error-overlap-complementary-predictions-and-seed-effects) · [Spatial audit](#6-spatial-and-label-validity-diagnostics) · [Dataset and Model69](#7-dataset-composition-and-historical-comparator) · [Alternatives](#9-alternative-explanations-and-falsification) · [Reproduce](#11-reproduction-appendix)

### 1. Executive findings

1. **Confirmed — matched evaluation:** 27 eligible checkpoint artifacts were evaluated on the same 116 validation source tiles and 5707718 labelled source pixels. Unknown pixels never enter confusion counts or overlap denominators. Model69 remains a descriptive historical comparator, with training exposure unknown.
2. **Confirmed — reproduction:** 156 recorded same-checkpoint metric comparisons pass tolerance 1e-5; 6 comparisons have no same-split historical reference and are explicitly flagged. No blocked discrepancy is suppressed.
3. **Supported, noncausal — common errors:** the nine original MS UNet-family models share 594847 errors: 10.42% of all labelled pixels and 42.07% of their union of errors. These denominators answer different questions.
4. **Supported, noncausal — historical comparison:** Model69 validation Forest IoU is 0.4984, versus 0.5467 for current Vanilla seed42. Unknown training membership prevents an unbiased held-out or independent-replication interpretation.
5. **Supported, noncausal — all-available intersection:** 371688 errors survive intersection across all included models, including historical Model69; this is 6.51% of valid pixels. Adding more models can only reduce this intersection; do not equate it with the nine-model result.
6. **Unresolved — annotation correctness:** suspicious geometry, common failures and absent provenance do not independently demonstrate a wrong known-class annotation. Coarse boundary labels, valid difficult scenes, domain shift, regularization/optimization, representation and initialization remain competing explanations.
7. **Confirmed — experimental constraints:** no new training, augmentation search, checkpoint reselection, threshold tuning, label edits or split changes were performed. Partial-run checkpoints are explicitly marked, not silently presented as completed runs.

8. **Confirmed — limited zero-input contribution:** 14124 labelled validation pixels have all-zero physical-band inputs; 629 of 371688 all-model shared errors (0.17%) occur there. No labelled nonfinite physical-band inputs were found. These particular missing-input flags cannot explain most shared failures; this does not rule out temporal, registration or annotation issues.

### 2. Provenance and comparability

[Full inventory](37-unified-audit-checkpoint-inventory.md) · [checkpoint inventory](../analysis/unified_failure_audit/20261018T204448Z/inventory.csv) · [source inventory](../analysis/unified_failure_audit/20261018T204448Z/source_inventory.csv) · [pair comparability](../analysis/unified_failure_audit/20261018T204448Z/comparability_matrix.csv).

Raw label semantics were verified in the shared encoding, metric names and historical data-generation code: 0 unknown, 1 nonforest, 2 forest; encoded class 1 is forest. RGB uses bands 4/3/2; MS uses all 18. Each checkpoint uses its own recorded normalization and input convention. Modern models share the frozen source split but not necessarily optimizer recipe or initialization. SegFormer uses pretrained MiT-B3 and its recorded warmup/poly optimizer recipe; UNets use their frozen VGG-derived/cosine recipe. Cross-modality comparisons are not transformer-only causal effects.

| Model ID | Modality | Seed | Epoch | Completion/provenance |
| --- | --- | --- | --- | --- |
| unet-mff-se-ms-s123 | MS | 123 | 14.0 | completed |
| unet-mff-se-ms-s2024 | MS | 2024 | 10.0 | completed |
| unet-mff-se-ms-s42 | MS | 42 | 8.0 | completed |
| unet-se-ms-s123 | MS | 123 | 16.0 | completed |
| unet-se-ms-s2024 | MS | 2024 | 14.0 | completed |
| unet-se-ms-s42 | MS | 42 | 13.0 | completed |
| vanilla-unet-ms-s123 | MS | 123 | 32.0 | completed |
| vanilla-unet-ms-s2024 | MS | 2024 | 29.0 | completed |
| vanilla-unet-ms-s42 | MS | 42 | 24.0 | completed |
| segformerb3-ms-s42 | MS | 42 | 5.0 | completed |
| segformerb3-rgb-s123 | RGB | 123 | 4.0 | completed |
| segformerb3-rgb-s42 | RGB | 42 | 2.0 | completed |
| unet-rgb-s123 | RGB | 123 | 26.0 | interrupted; frozen best available minimum-val-loss checkpoint |
| unet-rgb-s42 | RGB | 42 | 20.0 | completed |
| unetmffse-rgb-s42 | RGB | 42 | 26.0 | completed |
| unetse-rgb-s42 | RGB | 42 | 40.0 | completed |
| compact-mff-encse-s42 | MS | 42 | 22.0 | completed |
| full-mff-encse-s42 | MS | 42 | 14.0 | completed |
| full-mff-only-s42 | MS | 42 | 25.0 | completed |
| residual-mff-encse-s42 | MS | 42 | 18.0 | completed |
| residual-mff-identityse-d4-s42 | MS | 42 | 17.0 | completed |
| residual-mff-identityse-s42 | MS | 42 | 16.0 | completed |
| residual-mff-identityse-spectral-s42 | MS | 42 | 14.0 | completed |
| vanilla-d4-s42 | MS | 42 | 24.0 | completed |
| vanilla-spectral-s42 | MS | 42 | 35.0 | completed |
| historical-model69 | MS |  | unknown | historical artifact |
| unet-mff-se-ms-s42-dropout02 | MS | 42 | 13.0 | completed diagnostic; dropout 0.2; different regularization recipe |

Diagnostic smoke runs are inventoried but excluded from trained-model comparisons. Unavailable candidates are listed with reasons; no checkpoint is substituted.

### 3. Reproduction gate

[Preflight](../analysis/unified_failure_audit/20261018T204448Z/preflight.json) verifies strict model loads, probability normalization, class/channel dimensions and reconstructed full-source mask hashes. [Gate B](../analysis/unified_failure_audit/20261018T204448Z/gate_B.json) and [metrics_reproduction.csv](../analysis/unified_failure_audit/20261018T204448Z/metrics_reproduction.csv) expose every reference, discrepancy and unavailable reference. No same-validation historical Model69 score was invented to create a reference. Its raw-input path is carried forward with explicit uncertainty.

### 4. Global and regional performance

Validation exploratory diagnostics, pooled pixel confusion matrices. F1 equals classwise Dice for these hard binary predictions. Accuracy is **validation accuracy**, not test accuracy. Source-level macro summaries are labelled separately in per_region_metrics.csv.

| Model | Accuracy | Forest P | Forest R | Forest F1/Dice | Forest IoU | Nonforest P | Nonforest R | Nonforest F1/Dice | Nonforest IoU | mIoU | TN / FP / FN / TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unet-mff-se-ms-s123 | 0.8285 | 0.6434 | 0.7840 | 0.7068 | 0.5466 | 0.9161 | 0.8444 | 0.8788 | 0.7837 | 0.6651 | 3548313 / 654017 / 325129 / 1180259 |
| unet-mff-se-ms-s2024 | 0.8343 | 0.6700 | 0.7326 | 0.6999 | 0.5384 | 0.9009 | 0.8708 | 0.8856 | 0.7946 | 0.6665 | 3659190 / 543140 / 402558 / 1102830 |
| unet-mff-se-ms-s42 | 0.8334 | 0.6625 | 0.7504 | 0.7037 | 0.5429 | 0.9061 | 0.8631 | 0.8841 | 0.7922 | 0.6676 | 3626883 / 575447 / 375689 / 1129699 |
| unet-se-ms-s123 | 0.8282 | 0.6458 | 0.7725 | 0.7035 | 0.5426 | 0.9124 | 0.8482 | 0.8791 | 0.7843 | 0.6635 | 3564425 / 637905 / 342407 / 1162981 |
| unet-se-ms-s2024 | 0.8300 | 0.6495 | 0.7724 | 0.7056 | 0.5451 | 0.9125 | 0.8507 | 0.8805 | 0.7865 | 0.6658 | 3574775 / 627555 / 342653 / 1162735 |
| unet-se-ms-s42 | 0.8306 | 0.6527 | 0.7640 | 0.7040 | 0.5432 | 0.9100 | 0.8544 | 0.8813 | 0.7878 | 0.6655 | 3590502 / 611828 / 355300 / 1150088 |
| vanilla-unet-ms-s123 | 0.8372 | 0.6767 | 0.7326 | 0.7035 | 0.5427 | 0.9013 | 0.8746 | 0.8878 | 0.7982 | 0.6704 | 3675409 / 526921 / 402539 / 1102849 |
| vanilla-unet-ms-s2024 | 0.8345 | 0.6636 | 0.7556 | 0.7067 | 0.5464 | 0.9079 | 0.8628 | 0.8848 | 0.7934 | 0.6699 | 3625790 / 576540 / 367873 / 1137515 |
| vanilla-unet-ms-s42 | 0.8295 | 0.6465 | 0.7798 | 0.7069 | 0.5467 | 0.9148 | 0.8473 | 0.8797 | 0.7853 | 0.6660 | 3560462 / 641868 / 331560 / 1173828 |
| segformerb3-ms-s42 | 0.8202 | 0.6268 | 0.7868 | 0.6977 | 0.5358 | 0.9159 | 0.8322 | 0.8720 | 0.7731 | 0.6545 | 3497070 / 705260 / 320966 / 1184422 |
| segformerb3-rgb-s123 | 0.8210 | 0.6260 | 0.7981 | 0.7016 | 0.5404 | 0.9198 | 0.8292 | 0.8721 | 0.7733 | 0.6568 | 3484590 / 717740 / 303984 / 1201404 |
| segformerb3-rgb-s42 | 0.8262 | 0.6473 | 0.7491 | 0.6944 | 0.5319 | 0.9047 | 0.8538 | 0.8785 | 0.7833 | 0.6576 | 3587816 / 614514 / 377771 / 1127617 |
| unet-rgb-s123 | 0.8226 | 0.6358 | 0.7661 | 0.6949 | 0.5325 | 0.9096 | 0.8428 | 0.8749 | 0.7777 | 0.6551 | 3541842 / 660488 / 352161 / 1153227 |
| unet-rgb-s42 | 0.8326 | 0.6722 | 0.7132 | 0.6921 | 0.5292 | 0.8950 | 0.8754 | 0.8851 | 0.7939 | 0.6615 | 3678836 / 523494 / 431774 / 1073614 |
| unetmffse-rgb-s42 | 0.8306 | 0.6597 | 0.7389 | 0.6970 | 0.5350 | 0.9023 | 0.8634 | 0.8824 | 0.7896 | 0.6623 | 3628433 / 573897 / 393032 / 1112356 |
| unetse-rgb-s42 | 0.8229 | 0.6367 | 0.7650 | 0.6950 | 0.5326 | 0.9093 | 0.8436 | 0.8752 | 0.7781 | 0.6553 | 3545174 / 657156 / 353693 / 1151695 |
| compact-mff-encse-s42 | 0.8396 | 0.6869 | 0.7201 | 0.7031 | 0.5421 | 0.8980 | 0.8824 | 0.8901 | 0.8020 | 0.6721 | 3708208 / 494122 / 421373 / 1084015 |
| full-mff-encse-s42 | 0.8329 | 0.6590 | 0.7598 | 0.7058 | 0.5454 | 0.9090 | 0.8592 | 0.8834 | 0.7911 | 0.6682 | 3610499 / 591831 / 361654 / 1143734 |
| full-mff-only-s42 | 0.8325 | 0.6581 | 0.7596 | 0.7053 | 0.5447 | 0.9089 | 0.8587 | 0.8830 | 0.7906 | 0.6676 | 3608356 / 593974 / 361850 / 1143538 |
| residual-mff-encse-s42 | 0.8347 | 0.6666 | 0.7465 | 0.7043 | 0.5436 | 0.9051 | 0.8663 | 0.8853 | 0.7942 | 0.6689 | 3640318 / 562012 / 381564 / 1123824 |
| residual-mff-identityse-d4-s42 | 0.8275 | 0.6422 | 0.7807 | 0.7047 | 0.5441 | 0.9149 | 0.8442 | 0.8781 | 0.7827 | 0.6634 | 3547647 / 654683 / 330173 / 1175215 |
| residual-mff-identityse-s42 | 0.8284 | 0.6442 | 0.7807 | 0.7059 | 0.5455 | 0.9150 | 0.8456 | 0.8789 | 0.7840 | 0.6647 | 3553311 / 649019 / 330202 / 1175186 |
| residual-mff-identityse-spectral-s42 | 0.8355 | 0.6715 | 0.7369 | 0.7027 | 0.5416 | 0.9023 | 0.8709 | 0.8863 | 0.7959 | 0.6688 | 3659737 / 542593 / 396123 / 1109265 |
| vanilla-d4-s42 | 0.8340 | 0.6618 | 0.7577 | 0.7065 | 0.5462 | 0.9084 | 0.8613 | 0.8842 | 0.7925 | 0.6693 | 3619389 / 582941 / 364777 / 1140611 |
| vanilla-spectral-s42 | 0.8298 | 0.6486 | 0.7739 | 0.7057 | 0.5453 | 0.9130 | 0.8498 | 0.8802 | 0.7861 | 0.6657 | 3571047 / 631283 / 340356 / 1165032 |
| historical-model69 [exposure UNKNOWN; descriptive] | 0.8330 | 0.7057 | 0.6291 | 0.6652 | 0.4984 | 0.8721 | 0.9060 | 0.8887 | 0.7998 | 0.6491 | 3807417 / 394913 / 558367 / 947021 |
| unet-mff-se-ms-s42-dropout02 | 0.8319 | 0.6612 | 0.7440 | 0.7001 | 0.5386 | 0.9040 | 0.8634 | 0.8832 | 0.7909 | 0.6648 | 3628382 / 573948 / 385394 / 1119994 |

#### Paired uncertainty on the prespecified primary comparisons

Source-tile paired bootstrap: 2,000 draws, fixed seed 42, reaggregate confusion matrices before calculating each metric, percentile 95% CI. These quantify sensitivity to sampled source tiles, not geographic population independence. Seed SD and source uncertainty are distinct. [Filename-prefix cluster sensitivity](../analysis/unified_failure_audit/20261018T204448Z/prefix_cluster_bootstrap_sensitivity.csv) is a separate descriptive paired bootstrap. Prefixes do not establish independent spatial clusters, so those intervals are not certified geographic confidence intervals.

| Baseline | Variant | Metric | Delta | 95% source-tile CI |
| --- | --- | --- | --- | --- |
| vanilla-unet-ms-s42 | unet-se-ms-s42 | iou_forest | -0.0035 | [-0.0132, 0.0054] |
| vanilla-unet-ms-s42 | unet-se-ms-s42 | f1_forest | -0.0029 | [-0.0112, 0.0044] |
| vanilla-unet-ms-s42 | unet-se-ms-s42 | miou | -0.0005 | [-0.0083, 0.0070] |
| vanilla-unet-ms-s42 | unet-mff-se-ms-s42 | iou_forest | -0.0038 | [-0.0124, 0.0042] |
| vanilla-unet-ms-s42 | unet-mff-se-ms-s42 | f1_forest | -0.0031 | [-0.0107, 0.0034] |
| vanilla-unet-ms-s42 | unet-mff-se-ms-s42 | miou | 0.0016 | [-0.0045, 0.0081] |
| vanilla-unet-ms-s123 | unet-se-ms-s123 | iou_forest | -0.0000 | [-0.0099, 0.0099] |
| vanilla-unet-ms-s123 | unet-se-ms-s123 | f1_forest | -0.0000 | [-0.0083, 0.0085] |
| vanilla-unet-ms-s123 | unet-se-ms-s123 | miou | -0.0070 | [-0.0158, 0.0017] |
| vanilla-unet-ms-s123 | unet-mff-se-ms-s123 | iou_forest | 0.0039 | [-0.0060, 0.0141] |
| vanilla-unet-ms-s123 | unet-mff-se-ms-s123 | f1_forest | 0.0033 | [-0.0049, 0.0119] |
| vanilla-unet-ms-s123 | unet-mff-se-ms-s123 | miou | -0.0053 | [-0.0135, 0.0030] |
| vanilla-unet-ms-s2024 | unet-se-ms-s2024 | iou_forest | -0.0012 | [-0.0105, 0.0084] |
| vanilla-unet-ms-s2024 | unet-se-ms-s2024 | f1_forest | -0.0010 | [-0.0089, 0.0072] |
| vanilla-unet-ms-s2024 | unet-se-ms-s2024 | miou | -0.0040 | [-0.0118, 0.0039] |
| vanilla-unet-ms-s2024 | unet-mff-se-ms-s2024 | iou_forest | -0.0080 | [-0.0168, 0.0007] |
| vanilla-unet-ms-s2024 | unet-mff-se-ms-s2024 | f1_forest | -0.0067 | [-0.0145, 0.0006] |
| vanilla-unet-ms-s2024 | unet-mff-se-ms-s2024 | miou | -0.0034 | [-0.0107, 0.0039] |

[Per-tile metrics](../analysis/unified_failure_audit/20261018T204448Z/per_tile_metrics.csv) · [regional pooled and macro metrics](../analysis/unified_failure_audit/20261018T204448Z/per_region_metrics.csv) · [paired tile deltas](../analysis/unified_failure_audit/20261018T204448Z/paired_tile_deltas.csv). Regions with few tiles must not support broad geographic claims.

### 5. Error overlap, complementary predictions and seed effects

![Pairwise error Jaccard](assets/analysis/unified_failure_audit/20261018T204448Z/figures/jaccard.png)

![Prediction disagreement](assets/analysis/unified_failure_audit/20261018T204448Z/figures/prediction_disagreement.png)

All matrix cells refer to identical source pixels and masks. [pairwise_overlap.csv](../analysis/unified_failure_audit/20261018T204448Z/pairwise_overlap.csv) includes Jaccard, overlap coefficient, conditional fractions, shared FP/FN, disagreement and error phi correlation. [per_region_error.csv](../analysis/unified_failure_audit/20261018T204448Z/per_region_error.csv) repeats these within filename regions with pixel supports. Unknown pixels are excluded throughout.

| Group | Model | Shared / its errors | Shared / any error | Shared / valid pixels |
| --- | --- | --- | --- | --- |
| all_available_including_historical | unet-mff-se-ms-s123 | 0.3796 | 0.1928 | 0.0651 |
| all_available_including_historical | unet-mff-se-ms-s2024 | 0.3930 | 0.1928 | 0.0651 |
| all_available_including_historical | unet-mff-se-ms-s42 | 0.3908 | 0.1928 | 0.0651 |
| all_available_including_historical | unet-se-ms-s123 | 0.3792 | 0.1928 | 0.0651 |
| all_available_including_historical | unet-se-ms-s2024 | 0.3831 | 0.1928 | 0.0651 |
| all_available_including_historical | unet-se-ms-s42 | 0.3843 | 0.1928 | 0.0651 |
| all_available_including_historical | vanilla-unet-ms-s123 | 0.3999 | 0.1928 | 0.0651 |
| all_available_including_historical | vanilla-unet-ms-s2024 | 0.3936 | 0.1928 | 0.0651 |
| all_available_including_historical | vanilla-unet-ms-s42 | 0.3818 | 0.1928 | 0.0651 |
| all_available_including_historical | segformerb3-ms-s42 | 0.3622 | 0.1928 | 0.0651 |
| all_available_including_historical | segformerb3-rgb-s123 | 0.3638 | 0.1928 | 0.0651 |
| all_available_including_historical | segformerb3-rgb-s42 | 0.3746 | 0.1928 | 0.0651 |
| all_available_including_historical | unet-rgb-s123 | 0.3670 | 0.1928 | 0.0651 |
| all_available_including_historical | unet-rgb-s42 | 0.3891 | 0.1928 | 0.0651 |
| all_available_including_historical | unetmffse-rgb-s42 | 0.3844 | 0.1928 | 0.0651 |
| all_available_including_historical | unetse-rgb-s42 | 0.3677 | 0.1928 | 0.0651 |
| all_available_including_historical | compact-mff-encse-s42 | 0.4060 | 0.1928 | 0.0651 |
| all_available_including_historical | full-mff-encse-s42 | 0.3898 | 0.1928 | 0.0651 |
| all_available_including_historical | full-mff-only-s42 | 0.3889 | 0.1928 | 0.0651 |
| all_available_including_historical | residual-mff-encse-s42 | 0.3939 | 0.1928 | 0.0651 |
| all_available_including_historical | residual-mff-identityse-d4-s42 | 0.3774 | 0.1928 | 0.0651 |
| all_available_including_historical | residual-mff-identityse-s42 | 0.3796 | 0.1928 | 0.0651 |
| all_available_including_historical | residual-mff-identityse-spectral-s42 | 0.3960 | 0.1928 | 0.0651 |
| all_available_including_historical | vanilla-d4-s42 | 0.3922 | 0.1928 | 0.0651 |
| all_available_including_historical | vanilla-spectral-s42 | 0.3825 | 0.1928 | 0.0651 |
| all_available_including_historical | historical-model69 | 0.3899 | 0.1928 | 0.0651 |
| all_available_including_historical | unet-mff-se-ms-s42-dropout02 | 0.3874 | 0.1928 | 0.0651 |
| MS_original9 | unet-mff-se-ms-s123 | 0.6075 | 0.4207 | 0.1042 |
| MS_original9 | unet-mff-se-ms-s2024 | 0.6290 | 0.4207 | 0.1042 |
| MS_original9 | unet-mff-se-ms-s42 | 0.6254 | 0.4207 | 0.1042 |
| MS_original9 | unet-se-ms-s123 | 0.6068 | 0.4207 | 0.1042 |
| MS_original9 | unet-se-ms-s2024 | 0.6131 | 0.4207 | 0.1042 |
| MS_original9 | unet-se-ms-s42 | 0.6151 | 0.4207 | 0.1042 |
| MS_original9 | vanilla-unet-ms-s123 | 0.6400 | 0.4207 | 0.1042 |
| MS_original9 | vanilla-unet-ms-s2024 | 0.6299 | 0.4207 | 0.1042 |
| MS_original9 | vanilla-unet-ms-s42 | 0.6111 | 0.4207 | 0.1042 |
| RGB_seed42 | segformerb3-rgb-s42 | 0.6390 | 0.4627 | 0.1111 |
| RGB_seed42 | unet-rgb-s42 | 0.6637 | 0.4627 | 0.1111 |
| RGB_seed42 | unetmffse-rgb-s42 | 0.6557 | 0.4627 | 0.1111 |
| RGB_seed42 | unetse-rgb-s42 | 0.6272 | 0.4627 | 0.1111 |

#### Rescue versus harm

| Baseline | Variant | Baseline errors rescued | Baseline correct pixels broken | Net error reduction |
| --- | --- | --- | --- | --- |
| vanilla-unet-ms-s42 | unet-mff-se-ms-s123 | 129720 (0.1333) | 135438 (0.0286) | -5718 |
| vanilla-unet-ms-s42 | unet-mff-se-ms-s2024 | 178841 (0.1837) | 151111 (0.0319) | 27730 |
| vanilla-unet-ms-s42 | unet-mff-se-ms-s42 | 157339 (0.1616) | 135047 (0.0285) | 22292 |
| vanilla-unet-ms-s42 | unet-se-ms-s123 | 153277 (0.1575) | 160161 (0.0338) | -6884 |
| vanilla-unet-ms-s42 | unet-se-ms-s2024 | 147847 (0.1519) | 144627 (0.0305) | 3220 |
| vanilla-unet-ms-s42 | unet-se-ms-s42 | 153340 (0.1575) | 147040 (0.0311) | 6300 |
| vanilla-unet-ms-s42 | vanilla-unet-ms-s123 | 197276 (0.2027) | 153308 (0.0324) | 43968 |
| vanilla-unet-ms-s42 | vanilla-unet-ms-s2024 | 142761 (0.1467) | 113746 (0.0240) | 29015 |
| vanilla-unet-ms-s42 | segformerb3-ms-s42 | 202490 (0.2080) | 255288 (0.0539) | -52798 |
| vanilla-unet-ms-s42 | segformerb3-rgb-s123 | 235440 (0.2419) | 283736 (0.0599) | -48296 |
| vanilla-unet-ms-s42 | segformerb3-rgb-s42 | 221387 (0.2274) | 240244 (0.0507) | -18857 |
| vanilla-unet-ms-s42 | unet-rgb-s123 | 182196 (0.1872) | 221417 (0.0468) | -39221 |
| vanilla-unet-ms-s42 | unet-rgb-s42 | 220266 (0.2263) | 202106 (0.0427) | 18160 |
| vanilla-unet-ms-s42 | unetmffse-rgb-s42 | 210144 (0.2159) | 203645 (0.0430) | 6499 |
| vanilla-unet-ms-s42 | unetse-rgb-s42 | 188131 (0.1933) | 225552 (0.0476) | -37421 |
| vanilla-unet-ms-s42 | compact-mff-encse-s42 | 216827 (0.2227) | 158894 (0.0336) | 57933 |
| vanilla-unet-ms-s42 | full-mff-encse-s42 | 153682 (0.1579) | 133739 (0.0282) | 19943 |
| vanilla-unet-ms-s42 | full-mff-only-s42 | 182096 (0.1871) | 164492 (0.0347) | 17604 |
| vanilla-unet-ms-s42 | residual-mff-encse-s42 | 177985 (0.1828) | 148133 (0.0313) | 29852 |
| vanilla-unet-ms-s42 | residual-mff-identityse-d4-s42 | 153671 (0.1579) | 165099 (0.0349) | -11428 |
| vanilla-unet-ms-s42 | residual-mff-identityse-s42 | 145651 (0.1496) | 151444 (0.0320) | -5793 |
| vanilla-unet-ms-s42 | residual-mff-identityse-spectral-s42 | 190188 (0.1954) | 155476 (0.0328) | 34712 |
| vanilla-unet-ms-s42 | vanilla-d4-s42 | 115446 (0.1186) | 89736 (0.0190) | 25710 |
| vanilla-unet-ms-s42 | vanilla-spectral-s42 | 158822 (0.1632) | 157033 (0.0332) | 1789 |
| vanilla-unet-ms-s42 | historical-model69 | 307138 (0.3155) | 286990 (0.0606) | 20148 |
| vanilla-unet-ms-s42 | unet-mff-se-ms-s42-dropout02 | 169830 (0.1745) | 155744 (0.0329) | 14086 |
| historical-model69 | unet-mff-se-ms-s123 | 277764 (0.2914) | 303630 (0.0639) | -25866 |
| historical-model69 | unet-mff-se-ms-s2024 | 237079 (0.2487) | 229497 (0.0483) | 7582 |
| historical-model69 | unet-mff-se-ms-s42 | 255180 (0.2677) | 253036 (0.0532) | 2144 |
| historical-model69 | unet-se-ms-s123 | 271725 (0.2850) | 298757 (0.0628) | -27032 |
| historical-model69 | unet-se-ms-s2024 | 267247 (0.2803) | 284175 (0.0598) | -16928 |
| historical-model69 | unet-se-ms-s42 | 260711 (0.2735) | 274559 (0.0577) | -13848 |
| historical-model69 | vanilla-unet-ms-s123 | 280429 (0.2942) | 256609 (0.0540) | 23820 |
| historical-model69 | vanilla-unet-ms-s2024 | 274694 (0.2882) | 265827 (0.0559) | 8867 |
| historical-model69 | vanilla-unet-ms-s42 | 286990 (0.3011) | 307138 (0.0646) | -20148 |
| historical-model69 | segformerb3-ms-s42 | 311423 (0.3267) | 384369 (0.0808) | -72946 |
| historical-model69 | segformerb3-rgb-s123 | 338898 (0.3555) | 407342 (0.0857) | -68444 |
| historical-model69 | segformerb3-rgb-s42 | 283871 (0.2978) | 322876 (0.0679) | -39005 |
| historical-model69 | unet-rgb-s123 | 280984 (0.2948) | 340353 (0.0716) | -59369 |
| historical-model69 | unet-rgb-s42 | 251237 (0.2636) | 253225 (0.0533) | -1988 |
| historical-model69 | unetmffse-rgb-s42 | 267069 (0.2802) | 280718 (0.0590) | -13649 |
| historical-model69 | unetse-rgb-s42 | 292360 (0.3067) | 349929 (0.0736) | -57569 |
| historical-model69 | compact-mff-encse-s42 | 261134 (0.2739) | 223349 (0.0470) | 37785 |
| historical-model69 | full-mff-encse-s42 | 264478 (0.2774) | 264683 (0.0557) | -205 |
| historical-model69 | full-mff-only-s42 | 295319 (0.3098) | 297863 (0.0626) | -2544 |
| historical-model69 | residual-mff-encse-s42 | 265368 (0.2784) | 255664 (0.0538) | 9704 |
| historical-model69 | residual-mff-identityse-d4-s42 | 283828 (0.2977) | 315404 (0.0663) | -31576 |
| historical-model69 | residual-mff-identityse-s42 | 283281 (0.2972) | 309222 (0.0650) | -25941 |
| historical-model69 | residual-mff-identityse-spectral-s42 | 251148 (0.2635) | 236584 (0.0498) | 14564 |
| historical-model69 | vanilla-d4-s42 | 269985 (0.2832) | 264423 (0.0556) | 5562 |
| historical-model69 | vanilla-spectral-s42 | 300159 (0.3149) | 318518 (0.0670) | -18359 |
| historical-model69 | unet-mff-se-ms-s42-dropout02 | 261247 (0.2741) | 267309 (0.0562) | -6062 |

The [rescue/harm table](../analysis/unified_failure_audit/20261018T204448Z/rescue_harm.csv) separates forest and nonforest changes. On a single labelled binary pixel, its true class is fixed; an aggregate FP/recall trade-off must not be described as an individual pixel changing from a false positive into a false negative.

[Correctness patterns](../analysis/unified_failure_audit/20261018T204448Z/correctness_patterns.csv) encode exact error bit patterns with an explicit model-bit order. [Oracle diagnostics](../analysis/unified_failure_audit/20261018T204448Z/oracle_diagnostics.csv) assume an unrealizable perfect pixelwise selector and are not deployable ensemble estimates. Majority voting has fixed ties-to-nonforest semantics and was not optimized. [Seed/architecture variability](../analysis/unified_failure_audit/20261018T204448Z/seed_architecture_variability.csv) separates within-architecture seeds and between-architecture matched seeds; nine checkpoints are not nine independent data replications.

#### Threshold and calibration behavior

[Validation threshold curves](../analysis/unified_failure_audit/20261018T204448Z/validation_threshold_curves.csv) use 1,000 fixed probability bins for descriptive summaries; original float32 probabilities are retained in caches. [Calibration metrics](../analysis/unified_failure_audit/20261018T204448Z/calibration.csv) report Brier score and clipped binary log loss. No threshold or recalibration was selected. Global score similarity does not imply identical probability rankings or calibration.

#### Readable threshold/calibration and paired-difference figures

![Validation precision–recall curves; fixed 0.5 operating points](assets/analysis/unified_failure_audit/20261018T204448Z/figures/validation_pr.png)

![Regional PR: small-group exploratory diagnostics, no local threshold selection](assets/analysis/unified_failure_audit/20261018T204448Z/figures/regional_pr.png)

![Validation reliability; descriptive only](assets/analysis/unified_failure_audit/20261018T204448Z/figures/reliability.png)

![Paired per-source Forest IoU differences](assets/analysis/unified_failure_audit/20261018T204448Z/figures/paired_tile_deltas.png)

Reliability bins pool labelled pixels and do not imply independent pixel trials. No calibration model or threshold was fitted. Regional curves distinguish ranking limitations from changed operating points descriptively; six-tile regions do not certify a deployable local policy. The paired boxplot shows per-source deltas; it is distinct from the pooled-confusion bootstrap above.

#### Measured oracle and simple-vote diagnostics

| Group | Rule | Accuracy | Forest recall | Forest F1 | Forest IoU | Oracle coverage |
| --- | --- | --- | --- | --- | --- | --- |
| all_available_including_historical | unrealizable_perfect_selector_oracle | 0.9349 | 0.9042 | 0.8799 | 0.7855 | 0.9349 |
| all_available_including_historical | majority_vote_ties_nonforest | 0.8377 | 0.7609 | 0.7121 | 0.5529 |  |
| MS_original9 | unrealizable_perfect_selector_oracle | 0.8958 | 0.8501 | 0.8114 | 0.6827 | 0.8958 |
| MS_original9 | majority_vote_ties_nonforest | 0.8357 | 0.7640 | 0.7104 | 0.5508 |  |
| RGB_seed42 | unrealizable_perfect_selector_oracle | 0.8889 | 0.8271 | 0.7971 | 0.6626 | 0.8889 |
| RGB_seed42 | majority_vote_ties_nonforest | 0.8366 | 0.7210 | 0.6994 | 0.5378 |  |

The oracle uses the true annotation to select a correct model and is not realizable. Majority voting uses correlated votes, and the all-available group includes exploratory variants and historical exposure uncertainty. Neither is a selected deployment ensemble or an unbiased held-out performance estimate.

### 6. Spatial and label-validity diagnostics

[Boundary diagnostics](../analysis/unified_failure_audit/20261018T204448Z/boundary_errors.csv) use 4-connected adjacent **known opposite labels**, Euclidean distance, bands 0–1, 1–3, 3–5, 5–10 and >10 pixels. Both error counts and available valid-pixel supports are saved, per source, region and model; shared and model-unique errors are separate. Sources with no known class boundary have infinite distance and enter the >10 band. Unknown-mask edges are never converted into forest/nonforest boundaries.

[Connected components](../analysis/unified_failure_audit/20261018T204448Z/common_error_components.csv) report area, raster perimeter-pixel count, bounding box, distance to known boundary and unknown regions for all-available common errors. These are descriptive morphology, not geospatial proof. [30-source gallery](../analysis/unified_failure_audit/20261018T204448Z/manual_review_gallery/index.html) includes hard Karak/Hangu, Kohistan controls, FP/FN, disagreement/interior errors, historical rescue/reverse cases when available, and fixed-seed random controls. Model69 is shown explicitly with its exposure caveat.

#### Measured shared-error boundary profile

| Group | Distance px | Valid support | Shared errors | Error rate in band | Share of all shared errors |
| --- | --- | --- | --- | --- | --- |
| MS_original9 | 0-1 | 702492 | 224356 | 0.3194 | 0.3772 |
| MS_original9 | 1-3 | 539232 | 124654 | 0.2312 | 0.2096 |
| MS_original9 | 3-5 | 437207 | 74224 | 0.1698 | 0.1248 |
| MS_original9 | 5-10 | 746879 | 78273 | 0.1048 | 0.1316 |
| MS_original9 | >10 | 3281908 | 93340 | 0.0284 | 0.1569 |
| RGB_seed42 | 0-1 | 702492 | 235093 | 0.3347 | 0.3708 |
| RGB_seed42 | 1-3 | 539232 | 133527 | 0.2476 | 0.2106 |
| RGB_seed42 | 3-5 | 437207 | 80826 | 0.1849 | 0.1275 |
| RGB_seed42 | 5-10 | 746879 | 86197 | 0.1154 | 0.1359 |
| RGB_seed42 | >10 | 3281908 | 98410 | 0.0300 | 0.1552 |
| all_available_including_historical | 0-1 | 702492 | 151109 | 0.2151 | 0.4065 |
| all_available_including_historical | 1-3 | 539232 | 78816 | 0.1462 | 0.2120 |
| all_available_including_historical | 3-5 | 437207 | 44548 | 0.1019 | 0.1199 |
| all_available_including_historical | 5-10 | 746879 | 43062 | 0.0577 | 0.1159 |
| all_available_including_historical | >10 | 3281908 | 54153 | 0.0165 | 0.1457 |

### 7. Dataset composition and historical comparator

[Dataset measurements](../analysis/unified_failure_audit/20261018T204448Z/dataset_audit.csv) · [train-reference covariate shifts](../analysis/unified_failure_audit/20261018T204448Z/covariate_shift.csv) · [covariate associations](../analysis/unified_failure_audit/20261018T204448Z/tile_covariate_associations.csv) · [provenance findings](41-small-large-membership-and-provenance.md) · [small/large content matches](../analysis/unified_failure_audit/20261018T204448Z/small_large_membership.csv). Band quantiles and image statistics are unconditional per-tile descriptors; unknown-image coverage can confound them. No learned preprocessing was fitted on test.

#### Recomputed collection membership

| Small split | Large split | Identical physical-band/mask matches |
| --- | --- | --- |
| test | test | 17 |
| test | train | 7 |
| test | val | 13 |
| train | train | 295 |
| val | train | 37 |

These are recomputed content matches, not assumed historical split counts. A small-test tile in large-train is not independently held out for a large-trained model. Old split membership is not evidence of Model69 training exposure.

#### Difficult regions and successful controls

Filename-region pooled validation metrics; prefixes do not certify geographic independence. Full source support and macro summaries are in per_region_metrics.csv.

| Region | Model | Sources | Forest recall | Forest F1 | Forest IoU |
| --- | --- | --- | --- | --- | --- |
| kohistan | vanilla-spectral-s42 | 21 | 0.9030 | 0.8210 | 0.6964 |
| karak | vanilla-spectral-s42 | 6 | 0.2057 | 0.2862 | 0.1670 |
| hangu | vanilla-spectral-s42 | 6 | 0.5402 | 0.2730 | 0.1581 |
| kohistan | historical-model69 | 21 | 0.8051 | 0.7928 | 0.6568 |
| karak | historical-model69 | 6 | 0.0573 | 0.1064 | 0.0562 |
| hangu | historical-model69 | 6 | 0.2579 | 0.2935 | 0.1720 |
| kohistan | unetmffse-rgb-s42 | 21 | 0.8762 | 0.8063 | 0.6754 |
| karak | unetmffse-rgb-s42 | 6 | 0.0375 | 0.0699 | 0.0362 |
| hangu | unetmffse-rgb-s42 | 6 | 0.3023 | 0.2853 | 0.1664 |
| kohistan | vanilla-unet-ms-s42 | 21 | 0.9043 | 0.8119 | 0.6834 |
| karak | vanilla-unet-ms-s42 | 6 | 0.0886 | 0.1539 | 0.0834 |
| hangu | vanilla-unet-ms-s42 | 6 | 0.3774 | 0.2677 | 0.1545 |
| kohistan | vanilla-d4-s42 | 21 | 0.9022 | 0.8119 | 0.6834 |
| karak | vanilla-d4-s42 | 6 | 0.0818 | 0.1429 | 0.0769 |
| hangu | vanilla-d4-s42 | 6 | 0.3428 | 0.2655 | 0.1531 |
| kohistan | residual-mff-identityse-spectral-s42 | 21 | 0.8650 | 0.8132 | 0.6851 |
| karak | residual-mff-identityse-spectral-s42 | 6 | 0.1468 | 0.2342 | 0.1326 |
| hangu | residual-mff-identityse-spectral-s42 | 6 | 0.4987 | 0.3049 | 0.1799 |
| kohistan | full-mff-only-s42 | 21 | 0.8828 | 0.8124 | 0.6841 |
| karak | full-mff-only-s42 | 6 | 0.1760 | 0.2759 | 0.1600 |
| hangu | full-mff-only-s42 | 6 | 0.4894 | 0.3026 | 0.1783 |
| kohistan | residual-mff-encse-s42 | 21 | 0.9049 | 0.8161 | 0.6894 |
| karak | residual-mff-encse-s42 | 6 | 0.1642 | 0.2434 | 0.1386 |
| hangu | residual-mff-encse-s42 | 6 | 0.4465 | 0.2692 | 0.1556 |
| kohistan | unetse-rgb-s42 | 21 | 0.9050 | 0.8084 | 0.6785 |
| karak | unetse-rgb-s42 | 6 | 0.1766 | 0.2657 | 0.1532 |
| hangu | unetse-rgb-s42 | 6 | 0.4063 | 0.3066 | 0.1811 |
| kohistan | unet-se-ms-s42 | 21 | 0.9089 | 0.8188 | 0.6932 |
| karak | unet-se-ms-s42 | 6 | 0.1001 | 0.1695 | 0.0926 |
| hangu | unet-se-ms-s42 | 6 | 0.3215 | 0.2783 | 0.1616 |
| kohistan | unet-mff-se-ms-s42 | 21 | 0.8780 | 0.8123 | 0.6839 |
| karak | unet-mff-se-ms-s42 | 6 | 0.0771 | 0.1406 | 0.0756 |
| hangu | unet-mff-se-ms-s42 | 6 | 0.3502 | 0.2863 | 0.1671 |
| kohistan | residual-mff-identityse-s42 | 21 | 0.8972 | 0.8205 | 0.6957 |
| karak | residual-mff-identityse-s42 | 6 | 0.1890 | 0.2789 | 0.1621 |
| hangu | residual-mff-identityse-s42 | 6 | 0.4397 | 0.2715 | 0.1571 |
| kohistan | unet-rgb-s42 | 21 | 0.8552 | 0.8007 | 0.6676 |
| karak | unet-rgb-s42 | 6 | 0.1362 | 0.2170 | 0.1217 |
| hangu | unet-rgb-s42 | 6 | 0.3418 | 0.3125 | 0.1852 |
| kohistan | compact-mff-encse-s42 | 21 | 0.8723 | 0.8173 | 0.6910 |
| karak | compact-mff-encse-s42 | 6 | 0.1380 | 0.2128 | 0.1191 |
| hangu | compact-mff-encse-s42 | 6 | 0.4454 | 0.2971 | 0.1745 |
| kohistan | residual-mff-identityse-d4-s42 | 21 | 0.8950 | 0.8138 | 0.6861 |
| karak | residual-mff-identityse-d4-s42 | 6 | 0.2212 | 0.2991 | 0.1758 |
| hangu | residual-mff-identityse-d4-s42 | 6 | 0.4835 | 0.2736 | 0.1585 |
| kohistan | full-mff-encse-s42 | 21 | 0.8954 | 0.8165 | 0.6898 |
| karak | full-mff-encse-s42 | 6 | 0.1890 | 0.2690 | 0.1554 |
| hangu | full-mff-encse-s42 | 6 | 0.4803 | 0.3126 | 0.1852 |
| kohistan | segformerb3-rgb-s42 | 21 | 0.9016 | 0.8068 | 0.6761 |
| karak | segformerb3-rgb-s42 | 6 | 0.2351 | 0.2984 | 0.1753 |
| hangu | segformerb3-rgb-s42 | 6 | 0.3527 | 0.2955 | 0.1733 |
| kohistan | segformerb3-ms-s42 | 21 | 0.8959 | 0.8097 | 0.6802 |
| karak | segformerb3-ms-s42 | 6 | 0.3533 | 0.4566 | 0.2959 |
| hangu | segformerb3-ms-s42 | 6 | 0.5741 | 0.2916 | 0.1707 |

#### Label-conditional spectral/quality proxies

| Region | Split | Forest labelled pixels | Forest NDVI | Forest visible reflectance | Forest snowlike fraction |
| --- | --- | --- | --- | --- | --- |
| karak | train | 408876 | 0.3548 | 0.1180 | 0.0000 |
| karak | val | 33605 | 0.3157 | 0.1280 | 0.0000 |
| hangu | train | 57063 | 0.4151 | 0.1112 | 0.0000 |
| hangu | val | 11748 | 0.4104 | 0.1129 | 0.0000 |
| kohistan | train | 2691773 | 0.3427 | 0.1251 | 0.0747 |
| kohistan | val | 403144 | 0.3728 | 0.1227 | 0.0875 |

These are unvalidated proxies, not proof of cloud/snow/shadow or wrong labels. [Definitions and caveats](39-image-quality-proxy-definitions.md), [all sources and classes](../analysis/unified_failure_audit/20261018T204448Z/image_quality_proxies.csv).

#### Available raster provenance evidence

| Available FNF reference | Shape | Finite fraction | Recorded origin tag |
| --- | --- | --- | --- |
| fnf_self_2015_region_hangu.tif | (3140, 3560) | 0.0000 | (0.0, 0.0, 0.0, 72.4738313345527, 34.45488272240425, 0.0) |
| fnf_self_2015_region_karak.tif | (3140, 3560) | 0.0000 | (0.0, 0.0, 0.0, 72.4738313345527, 34.45488272240425, 0.0) |
| fnf_self_2015_region_kohistan.tif | (4438, 5737) | 1.0000 | (0.0, 0.0, 0.0, 72.68426168985769, 35.89039054642724, 0.0) |

The available Karak/Hangu FNF rasters have no finite pixels and cannot validate the pickle labels. Their origins also differ from the available regional imagery; these are not established original ground-truth files. Original GroundTruth provenance, pixel registration and acquisition/annotation dates remain unresolved. The Kohistan available reference has finite binary values and matching origin tags, which is counterevidence against a blanket claim that every available regional reference is invalid. No pickle-label misregistration is proven.

#### Historical Model 69: same-score paradox and leakage caveats

On 116 matched validation sources / 5707718 labelled pixels, Model69 has accuracy 0.8330, Forest recall 0.6291 and Forest IoU 0.4984. These descriptive scores are not an independent held-out benchmark.

[Model69 comparison](../analysis/unified_failure_audit/20261018T204448Z/model69_comparison.csv), [same-pixel overlap](../analysis/unified_failure_audit/20261018T204448Z/model69_error_overlap.csv), [provenance](38-model69-training-provenance.md), regional/per-tile tables, both heatmaps and gallery include the historical model. All its tile exposure labels remain unknown; old-split membership must not be substituted for verified Model69 training membership.

Possible prior exposure could inflate performance. Comparable performance or shared failures could also arise from inferior optimization, different historical preprocessing, different architecture, domain shift, persistent annotation ambiguity or representation limitations. Leakage does not require the historical model to outperform a stronger modern model. The evidence here does not discriminate these explanations causally. Original training logs/manifests, verified source hashes, authentic preprocessing and independent annotation/geospatial review would be needed.

Among 100 sources with finite tile Forest IoU for both, Model69 exceeds Vanilla s42 on 21, is lower on 60, and ties on 19. This is heterogeneous scene behavior, not proof of memorization; all historical exposure labels remain unknown. [Scene-level comparison](../analysis/unified_failure_audit/20261018T204448Z/model69_tile_comparison.csv).

Against Vanilla s42, Model69 has error-mask Jaccard 0.5286; 68.45% of Vanilla's errors are also Model69 errors. Prediction disagreement is 10.41% of valid pixels. Similar accuracy therefore hides both substantial shared failure and genuinely different predictions. Forest recall and nonforest precision can both fall because missed forest becomes contamination in predicted nonforest; these are often coupled views of the same FN trade-off.

#### Raw-input validity versus model preprocessing

[Raw physical-band distributions](../analysis/unified_failure_audit/20261018T204448Z/raw_band_distributions.csv) measure bands 1–11 before nonfinite replacement. [Raw-input validity](../analysis/unified_failure_audit/20261018T204448Z/raw_input_validity.csv) and [definitions](40-raw-input-validity-definitions.md) distinguish actual all-zero/nonfinite imagery from postprocessing. No additional masking was applied.

| Split | Sources | Labelled pixels | Labelled all-zero physical inputs | Forest all-zero inputs | Labelled nonfinite inputs | Shared errors on zero inputs / all shared errors |
| --- | --- | --- | --- | --- | --- | --- |
| train | 929 | 46980722 | 75489 | 6957 | 0 | not evaluated |
| val | 116 | 5707718 | 14124 | 912 | 0 | 629 / 371688 |
| test | 117 | 5633002 | 8858 | 1588 | 0 | not evaluated |

Zero inputs are consistent with padding/missing observations; this flag alone does not establish an annotation error or explain every shared failure. The measured shared-error fraction supplies the relevant bound.

#### Small-dataset results: all audit checkpoints

**Eval had leakage.** All checkpoints below are evaluated on the same 37 original small-test source tiles, using four nonoverlapping 128×128 crops per complete 256×256 tile (148 crops), fixed threshold 0.5, each checkpoint’s recorded preprocessing, and pooled valid-pixel metrics. Scores are percentages. F1 equals Dice.

| Checkpoint | Channels | Accuracy | Forest precision | Forest recall | Forest F1 / Dice | Forest IoU | Non-forest precision | Non-forest recall | Non-forest F1 / Dice | Non-forest IoU | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unet-mff-se-ms-s123 | MS | 82.17 | 65.78 | 80.96 | 72.58 | 56.97 | 91.34 | 82.67 | 86.79 | 76.67 | 66.82 |
| unet-mff-se-ms-s2024 | MS | 81.50 | 65.90 | 75.71 | 70.46 | 54.40 | 89.35 | 83.88 | 86.53 | 76.26 | 65.33 |
| unet-mff-se-ms-s42 | MS | 81.75 | 66.21 | 76.36 | 70.92 | 54.95 | 89.62 | 83.97 | 86.70 | 76.52 | 65.74 |
| unet-se-ms-s123 | MS | 81.27 | 64.86 | 78.04 | 70.84 | 54.85 | 90.14 | 82.60 | 86.21 | 75.76 | 65.30 |
| unet-se-ms-s2024 | MS | 82.22 | 66.00 | 80.42 | 72.50 | 56.86 | 91.15 | 82.96 | 86.86 | 76.77 | 66.82 |
| unet-se-ms-s42 | MS | 80.78 | 63.35 | 80.86 | 71.04 | 55.09 | 91.11 | 80.76 | 85.62 | 74.86 | 64.97 |
| vanilla-unet-ms-s123 | MS | 82.39 | 67.65 | 75.89 | 71.53 | 55.68 | 89.56 | 85.07 | 87.25 | 77.39 | 66.54 |
| vanilla-unet-ms-s2024 | MS | 82.22 | 66.43 | 78.84 | 72.11 | 56.38 | 90.57 | 83.61 | 86.95 | 76.91 | 66.65 |
| vanilla-unet-ms-s42 | MS | 81.66 | 64.81 | 81.14 | 72.06 | 56.33 | 91.35 | 81.87 | 86.35 | 75.98 | 66.15 |
| segformerb3-ms-s42 | MS | 79.35 | 61.10 | 80.28 | 69.39 | 53.13 | 90.69 | 78.97 | 84.42 | 73.04 | 63.09 |
| segformerb3-rgb-s123 | RGB | 80.63 | 62.82 | 82.19 | 71.21 | 55.29 | 91.61 | 79.99 | 85.40 | 74.52 | 64.91 |
| segformerb3-rgb-s42 | RGB | 81.42 | 65.70 | 75.85 | 70.41 | 54.34 | 89.39 | 83.71 | 86.46 | 76.15 | 65.24 |
| unet-rgb-s123 | RGB | 81.35 | 64.15 | 81.69 | 71.86 | 56.08 | 91.51 | 81.22 | 86.06 | 75.52 | 65.80 |
| unet-rgb-s42 | RGB | 82.33 | 67.14 | 77.12 | 71.79 | 55.99 | 89.98 | 84.47 | 87.14 | 77.21 | 66.60 |
| unetmffse-rgb-s42 | RGB | 81.38 | 64.87 | 78.80 | 71.16 | 55.24 | 90.43 | 82.45 | 86.26 | 75.83 | 65.53 |
| unetse-rgb-s42 | RGB | 81.67 | 65.05 | 80.22 | 71.84 | 56.06 | 91.00 | 82.27 | 86.41 | 76.08 | 66.07 |
| compact-mff-encse-s42 | MS | 82.45 | 67.99 | 75.19 | 71.41 | 55.53 | 89.33 | 85.44 | 87.34 | 77.53 | 66.53 |
| full-mff-encse-s42 | MS | 81.67 | 65.52 | 78.38 | 71.37 | 55.49 | 90.32 | 83.03 | 86.52 | 76.25 | 65.87 |
| full-mff-only-s42 | MS | 81.93 | 66.53 | 76.50 | 71.17 | 55.24 | 89.70 | 84.17 | 86.84 | 76.74 | 65.99 |
| residual-mff-encse-s42 | MS | 81.42 | 65.32 | 77.30 | 70.81 | 54.81 | 89.90 | 83.12 | 86.38 | 76.02 | 65.41 |
| residual-mff-identityse-d4-s42 | MS | 81.50 | 65.22 | 78.28 | 71.16 | 55.23 | 90.26 | 82.83 | 86.39 | 76.03 | 65.63 |
| residual-mff-identityse-s42 | MS | 81.43 | 65.17 | 77.93 | 70.99 | 55.02 | 90.13 | 82.87 | 86.34 | 75.97 | 65.50 |
| residual-mff-identityse-spectral-s42 | MS | 82.13 | 67.36 | 75.05 | 71.00 | 55.04 | 89.23 | 85.04 | 87.08 | 77.12 | 66.08 |
| vanilla-d4-s42 | MS | 82.28 | 66.77 | 78.05 | 71.97 | 56.22 | 90.30 | 84.02 | 87.04 | 77.06 | 66.64 |
| vanilla-spectral-s42 | MS | 81.30 | 64.53 | 79.65 | 71.30 | 55.40 | 90.74 | 81.98 | 86.14 | 75.65 | 65.52 |
| historical-model69 | MS | 82.27 | 68.97 | 71.21 | 70.07 | 53.93 | 87.99 | 86.82 | 87.40 | 77.62 | 65.77 |
| unet-mff-se-ms-s42-dropout02 | MS | 81.47 | 65.58 | 76.64 | 70.68 | 54.66 | 89.67 | 83.45 | 86.45 | 76.13 | 65.39 |

[Metrics and checkpoint hashes](../analysis/unified_failure_audit/20261018T204448Z/small_test_all_checkpoints.csv) · [Exact evaluation population](../analysis/unified_failure_audit/20261018T204448Z/small_test_population.json).

#### Small-dataset stride-8 results: all audit checkpoints

**Eval had leakage.** Same 37 small-test sources and checkpoints. Original stride-8 grid: 256 crops per source, 9,472 crops total, starts 0 through 120 on each axis. Threshold 0.5; metrics pool overlapping crop pixels, without stitching. Pixels are counted repeatedly and the final eight rows/columns are outside this historical grid, so these scores need not match complete-tile evaluation. All values are percentages.

| Checkpoint | Channels | Accuracy | Forest precision | Forest recall | Forest F1 / Dice | Forest IoU | Non-forest precision | Non-forest recall | Non-forest F1 / Dice | Non-forest IoU | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unet-mff-se-ms-s123 | MS | 83.27 | 67.98 | 82.11 | 74.38 | 59.21 | 91.76 | 83.75 | 87.58 | 77.90 | 68.55 |
| unet-mff-se-ms-s2024 | MS | 83.19 | 69.27 | 77.60 | 73.20 | 57.72 | 90.09 | 85.54 | 87.75 | 78.18 | 67.95 |
| unet-mff-se-ms-s42 | MS | 83.70 | 70.35 | 77.60 | 73.79 | 58.47 | 90.16 | 86.26 | 88.17 | 78.84 | 68.65 |
| unet-se-ms-s123 | MS | 83.08 | 68.31 | 79.86 | 73.63 | 58.27 | 90.89 | 84.44 | 87.54 | 77.85 | 68.06 |
| unet-se-ms-s2024 | MS | 83.78 | 69.33 | 81.05 | 74.73 | 59.66 | 91.43 | 84.93 | 88.06 | 78.67 | 69.16 |
| unet-se-ms-s42 | MS | 82.44 | 66.49 | 81.94 | 73.41 | 57.99 | 91.59 | 82.65 | 86.89 | 76.82 | 67.41 |
| vanilla-unet-ms-s123 | MS | 84.00 | 71.28 | 76.88 | 73.98 | 58.70 | 89.96 | 86.99 | 88.45 | 79.29 | 68.99 |
| vanilla-unet-ms-s2024 | MS | 83.55 | 69.05 | 80.44 | 74.31 | 59.12 | 91.17 | 84.85 | 87.90 | 78.41 | 68.77 |
| vanilla-unet-ms-s42 | MS | 83.30 | 67.94 | 82.47 | 74.50 | 59.37 | 91.91 | 83.65 | 87.58 | 77.91 | 68.64 |
| segformerb3-ms-s42 | MS | 81.79 | 65.40 | 81.64 | 72.62 | 57.01 | 91.39 | 81.85 | 86.36 | 75.99 | 66.50 |
| segformerb3-rgb-s123 | RGB | 81.88 | 65.23 | 83.00 | 73.05 | 57.55 | 91.94 | 81.41 | 86.36 | 75.99 | 66.77 |
| segformerb3-rgb-s42 | RGB | 82.82 | 68.46 | 77.77 | 72.82 | 57.25 | 90.09 | 84.94 | 87.44 | 77.69 | 67.47 |
| unet-rgb-s123 | RGB | 82.73 | 66.87 | 82.52 | 73.88 | 58.57 | 91.85 | 82.83 | 87.11 | 77.16 | 67.87 |
| unet-rgb-s42 | RGB | 83.10 | 68.97 | 77.93 | 73.17 | 57.69 | 90.19 | 85.27 | 87.66 | 78.03 | 67.86 |
| unetmffse-rgb-s42 | RGB | 82.92 | 68.06 | 79.61 | 73.39 | 57.96 | 90.78 | 84.30 | 87.42 | 77.65 | 67.81 |
| unetse-rgb-s42 | RGB | 82.36 | 66.28 | 82.16 | 73.37 | 57.94 | 91.66 | 82.44 | 86.81 | 76.69 | 67.32 |
| compact-mff-encse-s42 | MS | 83.78 | 70.73 | 77.06 | 73.76 | 58.43 | 89.98 | 86.60 | 88.26 | 78.99 | 68.71 |
| full-mff-encse-s42 | MS | 83.24 | 68.85 | 79.19 | 73.66 | 58.30 | 90.67 | 84.95 | 87.72 | 78.12 | 68.21 |
| full-mff-only-s42 | MS | 83.47 | 69.83 | 77.69 | 73.55 | 58.16 | 90.16 | 85.90 | 87.98 | 78.53 | 68.35 |
| residual-mff-encse-s42 | MS | 83.29 | 69.33 | 78.03 | 73.42 | 58.01 | 90.26 | 85.50 | 87.81 | 78.27 | 68.14 |
| residual-mff-identityse-d4-s42 | MS | 83.08 | 68.26 | 80.05 | 73.68 | 58.33 | 90.96 | 84.36 | 87.54 | 77.83 | 68.08 |
| residual-mff-identityse-s42 | MS | 82.90 | 68.27 | 78.84 | 73.17 | 57.69 | 90.49 | 84.60 | 87.45 | 77.69 | 67.69 |
| residual-mff-identityse-spectral-s42 | MS | 83.66 | 70.43 | 77.15 | 73.64 | 58.28 | 90.00 | 86.39 | 88.16 | 78.83 | 68.55 |
| vanilla-d4-s42 | MS | 83.86 | 69.65 | 80.55 | 74.70 | 59.62 | 91.25 | 85.26 | 88.15 | 78.82 | 69.22 |
| vanilla-spectral-s42 | MS | 83.21 | 68.25 | 80.89 | 74.03 | 58.77 | 91.29 | 84.19 | 87.60 | 77.93 | 68.35 |
| historical-model69 | MS | 83.71 | 72.80 | 71.77 | 72.28 | 56.59 | 88.21 | 88.73 | 88.47 | 79.32 | 67.96 |
| unet-mff-se-ms-s42-dropout02 | MS | 82.97 | 68.34 | 79.07 | 73.32 | 57.87 | 90.59 | 84.61 | 87.50 | 77.77 | 67.82 |

[Stride-8 metrics and checkpoint hashes](../analysis/unified_failure_audit/20261018T204448Z/small_test_stride8_all_checkpoints.csv) · [Exact protocol](../analysis/unified_failure_audit/20261018T204448Z/small_test_stride8_protocol.json).

### Training-pipeline audit

**New finding:** zeroing the deepest MFF skip changes 0, 0 and 2 of 5,707,718 labelled validation predictions across seeds 123, 2024 and 42. The shallow MFF path is active and important. No focal-loss/class-order/gradient disconnection bug was found. Architecture comparison confounds, architecture-dependent shuffle/initialization and early stopping before comparable LR decay remain concrete design concerns. Earlier full-width/identity controls did not resolve the plateau.

**The larger-data runs also have small evaluation-mode train/validation gaps at their selected checkpoints**, so the current plateau should not automatically be described as severe memorization.

[Full training-pipeline audit, measurements, limits and prioritized next steps](43-training-pipeline-audit.md).

[Authorized seed-42 paired full-60-epoch follow-up: live report](45-paired-depth-60-epoch-results.md). The new runs use shared compatible initialization, identical batch/augmentation streams, full-width fusion, encoder-only SE and no early stopping; trajectory branch diagnostics accompany the comparison.

### 8. Representations

**not_run** at this stage: optional CKA, frozen probes and SE/MFF representation experiments. The primary audit takes precedence. No full-model training is authorized. Similar error masks alone do not establish equivalent internal representations or an intrinsic performance ceiling.

### 9. Alternative explanations and falsification

Evidence against a blanket data-defect explanation: models previously fit a few fixed training tiles under an explicitly different diagnostic setting; successful-control tiles exist; errors are not exclusively annotation boundaries; modality and initialization differ; architectural or probability-calibration changes can exchange FP/FN without raising a pooled score. None certifies label correctness. Error agreement is defined against the provided masks and is not an independent truth source.

A more defensible conclusion is a mixture of observed shared errors, region/source variation and protocol/representation confounds, with original geospatial/label provenance unresolved. The source-level measurements and galleries specify where independent evidence could resolve that uncertainty.

### 10. Prioritized next experiments (recommendations only; not launched)

1. **Independent 20–30 tile geospatial/annotation review.** Hypothesis: some high shared interior failures reflect temporal, registration or annotation issues. Compare original dated imagery, affine/CRS and independently interpreted labels against the queue; include successful/random controls. Cost: focused human/GIS review. Stop after the prespecified queue. Correct, aligned and temporally consistent annotations falsify that explanation for reviewed tiles.
2. **Matched segmentation-pretraining control, only after this audit.** Hypothesis: encoder-only RGB transfer and a new decoder limit SegFormer. A prespecified matched-seed comparison against a segmentation-pretrained decoder would discriminate initialization from architecture, using validation only. Cost: one tightly controlled training comparison, not currently authorized. Stop at the frozen budget/patience; no reproducible gain falsifies this proposed remedy under that recipe.
3. **Source/region robustness evaluation after provenance recovery.** Hypothesis: condition/coverage shift explains difficult regions. Define independent source/geographic groups and evaluate a frozen model with tile-level uncertainty; avoid creating an alleged geographic holdout from filenames. Cost: metadata/GIS work plus inference. Stop if independent groups cannot be established; absence of an error/condition association weakens the shift explanation.

### 11. Reproduction appendix

```powershell
.venv\Scripts\python.exe -m analysis.unified_failure_audit.unified_audit all --config analysis/unified_failure_audit/20261018T204448Z/config_resolved.yaml
```

[Resolved config](../analysis/unified_failure_audit/20261018T204448Z/config_resolved.yaml) · [environment/git/command](../analysis/unified_failure_audit/20261018T204448Z/environment.json) · [exact invocation](../analysis/unified_failure_audit/20261018T204448Z/command.json) · [automated tests](../analysis/unified_failure_audit/20261018T204448Z/test_logs.txt) · [cache manifest](../analysis/unified_failure_audit/20261018T204448Z/cache_manifest.json) · [artifact manifest](../analysis/unified_failure_audit/20261018T204448Z/artifact_manifest.json). Probability caches preserve float32 values, source coordinate order and mask/checkpoint hashes; they are not reconstructed from visualizations. Reruns reuse verified source-indexed caches. No test inference was run; test confirmation remains **not_run**, pending an independently prespecified confirmation after exploratory reporting.


#### Verification supplement

[Post-run verification](../analysis/unified_failure_audit/20261018T204448Z/post_run_verification.json) confirms nine synthetic tests, exact float32 probability/hash equality in two fresh strict-load one-source runs, 116 unique validation sources, and exact per-region confusion reaggregation. [Determinism evidence](../analysis/unified_failure_audit/20261018T204448Z/determinism_check.json).

The initial attempt correctly stopped at the reproduction gate after diagnostic smoke artifacts were accidentally included. Smoke-only runs were explicitly excluded and inventory/preflight/inference were rerun. The earlier failure.txt/error.txt are retained as initial-attempt evidence; current eligible-model reproduction has no blocked discrepancy.


Source identity check: 1162 inventory entries, 1162 distinct source IDs, 0 identical image/mask content groups. See duplicate_source_groups.json; no split was edited.

#### Error overlap stratification

[Stratified overlap](../analysis/unified_failure_audit/20261018T204448Z/stratified_error_overlap.csv) covers primary matched-seed comparisons and Model69 versus every included model, by source forest prevalence, valid fraction and baseline tile difficulty. [Quartile definitions](../analysis/unified_failure_audit/20261018T204448Z/stratum_definitions.json) are exploratory validation-source summaries; ties can produce unequal bin sizes and undefined baseline IoU remains separate. Each row includes tile and valid-pixel supports. No threshold or model was chosen from these strata.

#### Historical collection-membership sensitivity

[Original-369 versus additional-source comparison](../analysis/unified_failure_audit/20261018T204448Z/model69_possible_exposure_sensitivity.csv) uses exact content matches, not claimed training exposure. [Per-model/source membership categories](../analysis/unified_failure_audit/20261018T204448Z/model_source_membership.csv) retain Model69 as unknown. Different class prevalence and region composition confound this descriptive sensitivity; collection membership is never proof that the authors trained on a source.

| Model | Collection stratum | Sources | Forest prevalence | Forest recall | Forest IoU |
| --- | --- | --- | --- | --- | --- |
| vanilla-unet-ms-s42 | original369_collection_match | 13 | 0.2710 | 0.7453 | 0.5076 |
| vanilla-unet-ms-s42 | additional_large_collection_source | 103 | 0.2630 | 0.7832 | 0.5507 |
| historical-model69 | original369_collection_match | 13 | 0.2710 | 0.5810 | 0.4691 |
| historical-model69 | additional_large_collection_source | 103 | 0.2630 | 0.6340 | 0.5013 |

These strata do not demonstrate a Model69 memorization advantage. The unknown exposure, differing scene composition and different preprocessing prevent either proving or ruling out leakage from this comparison.

[Frozen preprocessing/model-code snapshots and hashes](../analysis/unified_failure_audit/20261018T204448Z/source_code_manifest.json) and normalization_snapshots/ preserve the current inference implementation and exact statistics. Package versions are in environment.json.

#### Architecture/protocol caveat

The original SE-only and MFF+SE runs also differ in SE placement (encoder-only versus encoder+decoder). The stock MFF implementation compresses fused skips to 64 channels while Vanilla skips use 64/128/256/512. Full-width, residual, identity-gate, augmentation and dropout controls in this inventory are explicitly separate exploratory variants. These are implementation differences, not proof that any one mechanism caused the plateau. Earlier [tiny fitting evidence](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny-fit/summary.json) concerns only Vanilla and stock MFF+SE on selected fixed training tiles with regularization disabled; it does not certify all labels, every architecture or generalization.
