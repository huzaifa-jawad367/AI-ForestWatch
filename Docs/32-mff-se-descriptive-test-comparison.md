# 32. MFF+SE investigation descriptive test comparison

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](31-mff-se-iteration-decision-log.md) · [Next](33-mff-se-investigation-conclusion.md)

**Experiment period:** 2026-10-18. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/test-report/RESULTS.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/test-report). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/test-report/RESULTS.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

These are descriptive fixed-checkpoint test comparisons, not a selection stage. No test-score ranking is used here to justify a later augmentation or architecture trial.

The next investigations used training/validation diagnostics and provenance evidence rather than these test results to define interventions.

## Recorded protocol, results and evidence

## Frozen test comparison

User-requested reporting only. These results must not guide further model, augmentation, threshold, or checkpoint selection.

117 frozen test source tiles; 468 non-overlapping 128×128 crops covering complete tiles. Frozen training normalization; unknown labels excluded; threshold 0.5; minimum-validation-loss checkpoints. CPU FP32 evaluation.

| Model | Seed | Accuracy (%) | Forest precision | Forest recall | Forest F1 | Forest IoU | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vanilla-unet-ms-s42 | 42 | 80.97 | 0.6509 | 0.7423 | 0.6936 | 0.5310 | 0.6442 |
| compact-mff-encse-s42 | 42 | 81.33 | 0.6812 | 0.6706 | 0.6759 | 0.5104 | 0.6393 |
| full-mff-encse-s42 | 42 | 80.93 | 0.6592 | 0.7100 | 0.6837 | 0.5194 | 0.6396 |
| full-mff-only-s42 | 42 | 81.18 | 0.6565 | 0.7378 | 0.6948 | 0.5323 | 0.6464 |
| residual-mff-encse-s42 | 42 | 81.11 | 0.6661 | 0.7001 | 0.6827 | 0.5182 | 0.6406 |
| residual-mff-identityse-s42 | 42 | 80.50 | 0.6460 | 0.7257 | 0.6836 | 0.5193 | 0.6361 |
