# 28. Regional source-provenance follow-up

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](27-regional-imagery-and-mask-audit.md) · [Next](29-tiny-data-fitting-diagnostic.md)

**Experiment period:** 2026-10-17. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit_provenance.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit_provenance.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The historical GroundTruth rasters and per-pickle preparation history could not be verified. Unmatched imagery or suspicious annotation shapes are reasons for review, not proof of incorrect labels or alignment.

Keep provenance uncertainty distinct from computational consistency. No label correction, geospatial adjustment or new pixel masking is justified by these diagnostics alone.

## Recorded protocol, results and evidence

### Source provenance follow-up

An expanded search checked non-grid crop offsets using radiometric anchors and full 11-band tile matching. 0 of 24 inspected pickles could be matched to the currently available regional TIFFs. A failed match is not proof of wrong imagery: the original preparation may have used different composites, resampling, clipping, or padding. Those transformations are not recorded per pickle.

| Available FNF file | Finite pixels | Finite values |
| --- | ---: | --- |
| karak | 0.00% | [] |
| hangu | 0.00% | [] |
| kohistan | 100.00% | [0.0, 1.0] |

The Karak/Hangu FNF references with no finite pixels cannot serve as verified ground-truth sources. The historical generator points to a separate `GroundTruth` directory that is absent. No training-label correction or geometric realignment is applied without verified source provenance. Acquisition dates and seasonal label agreement remain unresolved.

The per-class appearance audit gives forest NDVI means of 0.355 train / 0.316 validation for Karak, 0.415 / 0.410 for Hangu, and 0.343 / 0.373 for Kohistan. These averages do not establish a broad seasonal shift as the cause of failure. Snowlike spectral proxies are essentially absent among Karak/Hangu forest-labelled pixels, so bright display appearance alone must not be called snow.

[Refined pixel matching and finite-value audit](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/refined_source_provenance.json).
