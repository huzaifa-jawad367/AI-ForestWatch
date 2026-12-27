# 30. Larger-dataset validation precision–recall analysis

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](29-tiny-data-fitting-diagnostic.md) · [Next](31-mff-se-iteration-decision-log.md)

**Experiment period:** 2026-10-17. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/pr_analysis.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/pr_analysis.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Full-width fusion, matched SE placement, residual/identity variants, D4 and the physically linked spectral pilots did not produce a qualifying replicated MFF+SE gain. The retained negative results constrain these particular implementations and recipes.

RGB/MS reproduction and the unified failure audit followed. Repeated validation reuse and single-seed pilots limit causal or significance claims; the experiments do not establish an irreducible ceiling.

## Recorded protocol, results and evidence

### Validation precision-recall trade-offs

Thresholds 0.01 through 0.99 are explored on validation only. Optimized operating points reuse the validation set and are descriptive. They do not replace the fixed 0.50 architecture comparison or the minimum-loss checkpoint rule. No test data are evaluated.

| Run | Group | F1 at 0.50 | Best validation F1 | Threshold | Precision at recall >= 0.80 |
| --- | --- | ---: | ---: | ---: | ---: |
| vanilla-unet-ms-s42 | all | 0.7069 | 0.7071 | 0.51 | 0.6204 |
| vanilla-unet-ms-s42 | karak | 0.1539 | 0.4358 | 0.29 | 0.2950 |
| vanilla-unet-ms-s42 | hangu | 0.2677 | 0.2699 | 0.49 | 0.1156 |
| vanilla-unet-ms-s42 | kohistan | 0.8119 | 0.8139 | 0.52 | 0.7937 |
| unet-se-ms-s42 | all | 0.7040 | 0.7040 | 0.50 | 0.6178 |
| unet-se-ms-s42 | karak | 0.1695 | 0.4291 | 0.36 | 0.2683 |
| unet-se-ms-s42 | hangu | 0.2783 | 0.2790 | 0.51 | 0.1396 |
| unet-se-ms-s42 | kohistan | 0.8188 | 0.8195 | 0.51 | 0.7998 |
| unet-mff-se-ms-s42 | all | 0.7037 | 0.7037 | 0.50 | 0.6133 |
| unet-mff-se-ms-s42 | karak | 0.1406 | 0.5059 | 0.27 | 0.3645 |
| unet-mff-se-ms-s42 | hangu | 0.2863 | 0.3147 | 0.46 | 0.1416 |
| unet-mff-se-ms-s42 | kohistan | 0.8123 | 0.8143 | 0.47 | 0.7933 |

![Validation PR curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/pr/validation_pr.png)

[All seed and group operating points](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/pr/operating_points.csv). The circles mark threshold 0.50.

#### Means across three seeds

| Architecture | Group | F1 at 0.50 | Mean best validation F1 | Mean precision at recall >= 0.80 |
| --- | --- | ---: | ---: | ---: |
| UNet | all | 0.7057 | 0.7063 | 0.6191 |
| UNet | karak | 0.1456 | 0.4166 | 0.2654 |
| UNet | hangu | 0.2793 | 0.2978 | 0.1207 |
| UNet | kohistan | 0.8150 | 0.8163 | 0.7967 |
| UNetSE | all | 0.7044 | 0.7045 | 0.6187 |
| UNetSE | karak | 0.1855 | 0.4517 | 0.3010 |
| UNetSE | hangu | 0.2905 | 0.2948 | 0.1346 |
| UNetSE | kohistan | 0.8174 | 0.8181 | 0.7975 |
| UNetMFFSE | all | 0.7035 | 0.7040 | 0.6131 |
| UNetMFFSE | karak | 0.2016 | 0.4912 | 0.3500 |
| UNetMFFSE | hangu | 0.3103 | 0.3203 | 0.1409 |
| UNetMFFSE | kohistan | 0.8152 | 0.8162 | 0.7964 |

MFF+SE has a repeatable local ranking advantage in Karak under these descriptive validation operating points, while global PR performance is nearly tied. The local finding is not substituted for the prespecified global architecture-success criterion. Group-specific thresholds are estimated from the same small validation groups and are not independently validated.
