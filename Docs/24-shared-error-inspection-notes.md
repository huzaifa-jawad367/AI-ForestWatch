# 24. Shared-error inspection and checkpoint reproduction

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](23-large-dataset-architecture-diagnostics.md) · [Next](25-dropout-followup-results.md)

**Experiment period:** 2026-10-17. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/inspection_notes.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/inspection_notes.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

All 27 checkpoint-policy validation reevaluations reproduced their recorded loss/F1/IoU. Evaluation-mode train measurements avoided conflating dropout/augmentation with generalization gaps. Shared errors identify difficult sources, not verified annotation mistakes.

The targeted dropout comparison was followed by source/mask auditing, tiny-data fitting and validation PR analysis; none of these alone establishes a dataset ceiling.

## Recorded protocol, results and evidence

#### Interpretation of the completed diagnostics

All 27 checkpoint-policy reevaluations exactly reproduce the saved validation loss, Forest F1, and Forest IoU values (maximum absolute difference zero). This check found no checkpoint-loading or validation-reproduction discrepancy. See [checkpoint_reproduction_audit.json](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/checkpoint_reproduction_audit.json).

Evaluation-mode training results do not show severe memorization in these larger-dataset runs. At the selected checkpoints, mean Forest F1 is 0.7113 train / 0.7057 validation for Vanilla, 0.7027 / 0.7044 for SE, and 0.6988 / 0.7035 for MFF+SE. At the final checkpoints the corresponding means are 0.7208 / 0.7051, 0.7166 / 0.7006, and 0.7117 / 0.6995. Some later overfitting is present, but its magnitude is much smaller than the earlier small-dataset memorization. These are complete-source quadrant evaluations, rather than reevaluations of the exact randomly sampled training crops.

Changing the selected policy to best validation Forest IoU increases validation Forest IoU by an average 0.00229 (0.23 percentage points), ranging from 0 to 0.00598 (0.60 percentage points). Forest recall changes in both directions, so an IoU checkpoint does not automatically solve recall. The original minimum-validation-loss policy remains in effect; alternative policies are not evaluated on test for selection.

The six validation panels were visually inspected. Observations and limits:

- `karak_2015_10.pkl` contains recognizable text-shaped unknown areas in the mask. Unknown pixels are already excluded from all supervised losses and metrics, so the ignored text itself is not counted as a model error. Its presence makes the source map and rasterization process worth auditing.
- `kohistan_2015_128.pkl` and `kohistan_2015_144.pkl` have regular or circular nonforest cutouts amid forest-labelled areas. All architectures predict forest across many of these cutouts. These patterns warrant comparison with the original annotation/map; the panels alone cannot establish that the supervised labels are incorrect.
- Large shared forest omissions in `mansehra_2015_21.pkl`, `karak_2015_10.pkl`, and `kohat_2015_42.pkl` overlap bright, mountainous, or apparently snow-covered imagery. A forest land-cover target can legitimately remain forest under seasonal snow. Imagery date, snow conditions, label date, and the intended definition of forest therefore need checking before calling these label errors.
- The common errors include substantial interiors: 42.70% fall outside the three-iteration, four-connected dilation around adjacent known forest/nonforest boundaries. Boundary uncertainty alone cannot account for all shared errors under this measurement.

These findings support a possible fitting/regularization limit and a shared data/target difficulty. They do not establish an irreducible ceiling, nor do they show that adding architecture modules must help. A separate source-label audit is recommended before a broad new architecture search.

#### Choice of one targeted follow-up

Use MFF+SE seed 42 and change only dropout from 0.6 to 0.2. Its selected checkpoint has evaluation-mode training Forest F1 0.6954 versus validation 0.7037, and its final checkpoint reaches only 0.7049 training F1. This gives a concrete reason to test whether strong regularization limits fitting. Preserve the architecture graph, SE placement, split, preprocessing, sampling, augmentation, loss, LR, optimizer, scheduler, weight decay, batch size, clipping, checkpoint rule, maximum 60 sampling epochs, and patience 10. Train from scratch with seed 42; use validation for the comparison and leave test unused for this follow-up. This single pilot cannot settle label quality, establish a global recipe, or prove an architectural advantage.
