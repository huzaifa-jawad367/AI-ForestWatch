# 29. Tiny-data fitting diagnostic

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](28-regional-source-provenance-followup.md) · [Next](30-large-dataset-validation-pr-analysis.md)

**Experiment period:** 2026-10-17. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny_fit.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny_fit.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

With regularization disabled, Vanilla reached training Forest IoU 0.9835 in 150 updates and stock MFF+SE reached 0.9724 in 100 on the eight chosen training tiles.

Both could fit this tiny set, directing attention toward transfer across conditions and controlled architecture comparisons. Successful fitting does not certify label correctness or every optimization path.

## Recorded protocol, results and evidence

### Tiny-data fitting diagnostic

Eight training-only source tiles (two Karak, two Hangu, four Kohistan), evaluated as 32 fixed nonoverlapping crops. No augmentation, dropout 0, AdamW weight decay 0, LR 3e-4, no scheduler, W1 focal loss, clipping 0.5, FP32. This is an intentional fitting diagnostic, not a protocol performance ablation. Success target: Forest IoU >= 0.97 within 1,500 full-batch updates. Success does not validate label correctness.

| Model | Steps | Best training IoU | Final training F1 | Target reached |
| --- | ---: | ---: | ---: | --- |
| vanilla | 150 | 0.9835 | 0.9917 | True |
| stock-mffse | 100 | 0.9724 | 0.9860 | True |

![Tiny fitting curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny-fit/curves.png)

[Selected training sources](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny_sources.json), [fitting summary](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny-fit/summary.json). Per-module gradients and actual weight changes are retained.
