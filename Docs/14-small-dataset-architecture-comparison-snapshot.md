# 14. Small-dataset architecture comparison snapshot

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](13-small-dataset-architecture-results.md) · [Next](15-first-five-diagnostics-protocol.md)

**Experiment period:** 2026-10-11. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/architecture-ms-final/ARCHITECTURE_COMPARISON.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/architecture-ms-final). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/architecture-ms-final/ARCHITECTURE_COMPARISON.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The small-data architecture matrix did not establish a consistent MFF+SE gain; all five queued jobs eventually completed. A separate comparison table was written while seed 123/2024 were still pending, so its provisional wording is historical.

The recall/precision behavior motivated a validation PR audit and Experiment A rather than attributing the result to architecture capacity alone.

## Recorded protocol, results and evidence

## Architecture comparison on validation data

Metrics are from each run?s checkpoint with minimum validation loss. This is a validation comparison, not a test-set result. Vanilla UNet-MS is the seed-42 W1 run used to select the frozen protocol. Seed-123 MFF-SE is still training; its row is provisional and reflects the best checkpoint observed so far. MFF-SE seed 2024 is queued, so it is not included yet.

| Architecture | Seed | Class | Precision | Recall | F1 | IoU | Dice | Val. accuracy | Best epoch | Val. loss | Run status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla UNet-MS | 42 | Forest | 50.38% | 68.07% | 57.91% | 40.75% | 57.91% | 79.22% | 1 | 0.10782 | completed |
| Vanilla UNet-MS | 42 | Non-forest | 90.64% | 82.18% | 86.20% | 75.75% | 86.20% | 79.22% | 1 | 0.10782 | completed |
| UNet-MFF-MS | 42 | Forest | 57.92% | 57.49% | 57.71% | 40.55% | 57.71% | 82.30% | 1 | 0.11294 | completed |
| UNet-MFF-MS | 42 | Non-forest | 88.72% | 88.90% | 88.81% | 79.87% | 88.81% | 82.30% | 1 | 0.11294 | completed |
| UNet-SE-MS | 42 | Forest | 58.25% | 57.07% | 57.65% | 40.50% | 57.65% | 82.39% | 3 | 0.11151 | completed |
| UNet-SE-MS | 42 | Non-forest | 88.65% | 89.13% | 88.89% | 80.00% | 88.89% | 82.39% | 3 | 0.11151 | completed |
| UNet-MFF-SE-MS | 42 | Forest | 63.25% | 42.33% | 50.72% | 33.97% | 50.72% | 82.73% | 1 | 0.10929 | completed |
| UNet-MFF-SE-MS | 42 | Non-forest | 85.91% | 93.46% | 89.53% | 81.04% | 89.53% | 82.73% | 1 | 0.10929 | completed |
| UNet-MFF-SE-MS | 123 | Forest | 55.15% | 59.77% | 57.37% | 40.22% | 57.37% | 81.35% | 1 | 0.10593 | running; provisional best checkpoint |
| UNet-MFF-SE-MS | 123 | Non-forest | 89.06% | 87.08% | 88.06% | 78.67% | 88.06% | 81.35% | 1 | 0.10593 | running; provisional best checkpoint |

F1 and Dice are equal for this binary segmentation metric. IoU is reported per class; the table does not average class scores. Validation accuracy is pixel accuracy over valid labeled pixels. Checkpoint selection uses minimum validation focal loss. The frozen recipe, split, normalization, crop sampling and augmentation are shared across these runs.
