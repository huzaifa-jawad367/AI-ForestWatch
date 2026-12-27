# 38. Model69 training-provenance limitations

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](37-unified-audit-checkpoint-inventory.md) · [Next](39-image-quality-proxy-definitions.md)

**Experiment period:** 2026-10-18–19. **Documentation consolidation:** 2026-10-28.

**Original report:** `analysis/unified_failure_audit/20261018T204448Z/model69_provenance.md`. [Experiment artifacts](../analysis/unified_failure_audit/20261018T204448Z). [Original source text](assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/model69_provenance.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The historical GroundTruth rasters and per-pickle preparation history could not be verified. Unmatched imagery or suspicious annotation shapes are reasons for review, not proof of incorrect labels or alignment.

Keep provenance uncertainty distinct from computational consistency. No label correction, geospatial adjustment or new pixel masking is justified by these diagnostics alone.

## Recorded protocol, results and evidence

## Historical Model 69 provenance

The supplied state dictionary is reconstructed with the repository ENC_4_DEC_4 Vanilla UNet, 18 inputs and 2 outputs, matching the earlier strict-load inference path. Raw 18-channel inputs (11 physical bands plus seven derived indices), no fitted normalization, softmax channel 1 = forest. Preprocessing is defensible from the prior evaluator but original training recipe/membership remains unresolved. All evaluation tile memberships are **unknown**, never held out. Prior exposure is possible, not demonstrated. Strict load and reference-metric reproduction are required gates.
