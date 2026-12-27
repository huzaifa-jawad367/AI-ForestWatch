# 41. Corrected small/large membership and provenance

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](40-raw-input-validity-definitions.md) · [Next](42-unified-cross-model-failure-audit.md)

**Experiment period:** 2026-10-18–19. **Documentation consolidation:** 2026-10-28.

**Original report:** `analysis/unified_failure_audit/20261018T204448Z/provenance_findings.md`. [Experiment artifacts](../analysis/unified_failure_audit/20261018T204448Z). [Original source text](assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/provenance_findings.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Content matching corrected the old small-test mapping: 7 sources in large training, 13 in large validation, 17 in large test. All 295 old training and 37 old validation sources map to large training. Evaluation of large-trained models on the small test therefore had leakage.

The corrected membership supersedes the older 28/5/4 statement. Model69 exposure is unknown; old-split membership is not evidence of its training history.

## Recorded protocol, results and evidence

## Provenance and distribution findings

### Source semantics and alignment

Raw source 0 is unknown, 1 nonforest, 2 forest. Cache targets are 255 ignore, 0 nonforest, 1 forest. Pixel comparison uses the same current pickle, mask hash, full-source coordinates and frozen manifest for every model. This verifies computational alignment, not geospatial registration to independent truth.

Historical GroundTruth/*_2015.tif matches located: 0. A missing historical raster means original geospatial alignment and dates cannot be verified. Available FNF rasters are not silently substituted as annotation truth. See raster_metadata.json for current tags and finite-value checks.

Nearest-neighbor shape resizing in historical data generation does not establish correct CRS/affine alignment. Conversely, different available reference-raster origins and failed radiometric matches do not prove that the actual pickle masks are misaligned. No translations, label edits, resampling search, or metric-driven alignment correction was performed.

### Small versus larger collection membership

Membership is recomputed from identical float32 first 11 physical bands plus the encoded full mask. Derived index channels are excluded from this content-match definition because old pickles already contain them. Filename matches without equal image/mask content are separately recorded. Counts can differ from prior split variants.

| Small split | Large split | Exact content matches |
| --- | --- | --- |
| test | test | 17 |
| test | train | 7 |
| test | val | 13 |
| train | train | 295 |
| val | train | 37 |

Old test sources mapped into large-train are not independent tests of large-trained models. Historical Model69 exposure remains unknown even if a tile occurs in an old split; membership in that split is not evidence it was used to train Model69.

### Distribution interpretation

covariate_shift.csv uses source-tile band means relative to training-only reference means/SD. These are interpretable descriptive shift indicators, not evidence of bad labels. Unknown-image coverage can confound unconditional image statistics; inspect valid fraction jointly. tile_covariate_associations.csv contains exploratory source-level correlations without causal or significance claims. Region names are filename prefixes, not independently verified geographic holdouts.

### Annotation evidence categories

Confirmed: unknown pixels and provided two-class raster labels exist; their counts and topology are measured. Supported visual anomalies: recognizable text-shaped unknown areas and regular nonforest cutouts warrant inspection against the original annotation. Unresolved: whether any known forest/nonforest label is wrong, exact acquisition and annotation dates, original per-tile affine/CRS and transformation history. A shared model error is not independent ground truth.
