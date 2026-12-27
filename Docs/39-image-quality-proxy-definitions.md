# 39. Image-quality proxy definitions

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](38-model69-training-provenance.md) · [Next](40-raw-input-validity-definitions.md)

**Experiment period:** 2026-10-18–19. **Documentation consolidation:** 2026-10-28.

**Original report:** `analysis/unified_failure_audit/20261018T204448Z/image_quality_notes.md`. [Experiment artifacts](../analysis/unified_failure_audit/20261018T204448Z). [Original source text](assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/image_quality_notes.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The historical GroundTruth rasters and per-pickle preparation history could not be verified. Unmatched imagery or suspicious annotation shapes are reasons for review, not proof of incorrect labels or alignment.

Keep provenance uncertainty distinct from computational consistency. No label correction, geospatial adjustment or new pixel masking is justified by these diagnostics alone.

## Recorded protocol, results and evidence

Quality proxies are unvalidated heuristics, not QA flags: visible = mean of Landsat blue/green/red bands 2/3/4; dark <0.05, bright >0.3; snowlike = green–SWIR1 normalized difference >0.4 and visible >0.2. These do not establish cloud/snow/shadow or label correctness. Reported separately for known forest/nonforest pixels, excluding unknown labels. Raw-band zeros and outside-[0,1] fractions are descriptive; no masking or data editing was applied.
