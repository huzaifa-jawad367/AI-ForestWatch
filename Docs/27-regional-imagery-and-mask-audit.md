# 27. Karak, Hangu and Kohistan imagery/mask audit

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](26-mff-se-investigation-plan.md) · [Next](28-regional-source-provenance-followup.md)

**Experiment period:** 2026-10-17. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The historical GroundTruth rasters and per-pickle preparation history could not be verified. Unmatched imagery or suspicious annotation shapes are reasons for review, not proof of incorrect labels or alignment.

Keep provenance uncertainty distinct from computational consistency. No label correction, geospatial adjustment or new pixel masking is justified by these diagnostics alone.

## Recorded protocol, results and evidence

### Source, mask, and regional audit

All original files and the frozen split are unchanged. The generator in `base/datagen.py` resizes the label array to imagery dimensions using nearest-neighbor interpolation; it does not verify or reproject geospatial transforms. The historical generator references `GroundTruth/{region}_2015.tif`, which is not present in this workspace. Available `fnf_self` files are therefore treated as unverified references, not automatically as training ground truth.

Metadata confirm mismatched available FNF origins for Karak/Hangu and matching origins for Kohistan. This finding does not by itself establish that the actual pickle masks were misregistered. Pixel provenance attempts and metadata limitations are recorded below. Exact acquisition dates cannot be established from the year in a filename; no seasonal alignment is claimed.

| Region | Split | Sources | Mean Forest F1 across seeds | Mean Forest recall |
| --- | --- | ---: | ---: | ---: |
| karak | train | 52 | 0.6621 | 0.5884 |
| karak | val | 6 | 0.1456 | 0.0854 |
| hangu | train | 31 | 0.3490 | 0.4399 |
| hangu | val | 6 | 0.2793 | 0.4050 |
| kohat | train | 65 | 0.5557 | 0.5225 |
| kohat | val | 10 | 0.4593 | 0.4084 |
| kohistan | train | 148 | 0.8059 | 0.8642 |
| kohistan | val | 21 | 0.8150 | 0.8884 |

Spectral snowlike/bright/dark measures are heuristics, not validated QA flags or proof of label errors. Unknown-mask text is excluded from supervised metrics. Karak has a large within-prefix train/validation gap; Hangu has low fitting scores on both populations. Filename groups are not verified independent geographic holdouts.

[Source metadata](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/source_metadata.json), [pixel provenance](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/source_pixel_provenance.json), [regional metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/regional_metrics.csv), [spectral proxies](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/spectral_proxies.csv), [audit selection](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/selected_sources.csv).

![Audit examples 1](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_1.png)

![Audit examples 2](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_2.png)

![Audit examples 3](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_3.png)

![Audit examples 4](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_4.png)

![Audit examples 5](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_5.png)

![Audit examples 6](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_6.png)

![Audit examples 7](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_7.png)

![Audit examples 8](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_8.png)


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
