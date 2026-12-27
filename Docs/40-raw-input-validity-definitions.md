# 40. Raw-input validity definitions

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](39-image-quality-proxy-definitions.md) · [Next](41-small-large-membership-and-provenance.md)

**Experiment period:** 2026-10-18–19. **Documentation consolidation:** 2026-10-28.

**Original report:** `analysis/unified_failure_audit/20261018T204448Z/raw_input_notes.md`. [Experiment artifacts](../analysis/unified_failure_audit/20261018T204448Z). [Original source text](assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/raw_input_notes.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The historical GroundTruth rasters and per-pickle preparation history could not be verified. Unmatched imagery or suspicious annotation shapes are reasons for review, not proof of incorrect labels or alignment.

Keep provenance uncertainty distinct from computational consistency. No label correction, geospatial adjustment or new pixel masking is justified by these diagnostics alone.

## Recorded protocol, results and evidence

raw_band_distributions.csv measures physical bands 1–11 directly from the pickle before nan_to_num. Existing b1–b18 fields in dataset_audit.csv describe the shared model-input index-expansion stage, which follows nonfinite replacement for 11-band sources. Raw finite fractions must not be inferred from those postprocessing fields. An all-zero observation is a numerical flag consistent with padding/missing imagery, not automatic proof of a wrong label. No pixels were newly masked or edited. Shared-error counts refer only to the matched validation caches and remain defined relative to provided annotations.
