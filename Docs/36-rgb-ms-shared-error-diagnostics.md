# 36. RGB/MS shared errors and PR diagnostics

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](35-rgb-ms-and-segformer-b3-results.md) · [Next](37-unified-audit-checkpoint-inventory.md)

**Experiment period:** 2026-10-18. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/DIAGNOSTICS.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/DIAGNOSTICS.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The RGB/MS extension was only partially completed before training was stopped for the unified investigation. Its scope paragraph describes the planned matrix, not a claim that every listed seed/architecture finished. SegFormer used an ImageNet-pretrained encoder and a fresh decoder.

The incomplete matrix and similar errors motivated a matched-source, cross-model audit. Architecture-specific optimizers/pretraining prevent treating all models as trained with an identical recipe.

## Recorded protocol, results and evidence

## RGB / MS architecture diagnostics

Validation only. Shared errors do not establish annotation mistakes. Unknown-mask edges are excluded from known-class boundary measurements. Threshold 0.5; all sources and preprocessing are frozen. Checkpoint-policy comparisons are validation-only and do not change the primary minimum-loss selection rule.

### RGB

Completed models: 5. Common errors cover 10.00% of labelled validation pixels; 57.99% lie within three pixels of an adjacent known forest/nonforest boundary. Partial groups are provisional; shared-error counts change as models finish.

![Validation PR, seed 42](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/diagnostics/RGB_validation_pr.png)

![Shared validation errors: blue missed forest; red false forest](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/diagnostics/RGB_shared_errors_1.png)

[Detailed counts and included models](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/diagnostics/RGB_shared_errors.json)

### MS

Completed models: 10. Common errors cover 9.72% of labelled validation pixels; 57.85% lie within three pixels of an adjacent known forest/nonforest boundary. Partial groups are provisional; shared-error counts change as models finish.

![Validation PR, seed 42](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/diagnostics/MS_validation_pr.png)

![Shared validation errors: blue missed forest; red false forest](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/diagnostics/MS_shared_errors_1.png)

[Detailed counts and included models](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/diagnostics/MS_shared_errors.json)
