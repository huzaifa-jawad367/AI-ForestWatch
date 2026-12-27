# 25. Targeted dropout 0.6 versus 0.2 follow-up

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](24-shared-error-inspection-notes.md) · [Next](26-mff-se-investigation-plan.md)

**Experiment period:** 2026-10-17. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup_report.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup_report.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

All 27 checkpoint-policy validation reevaluations reproduced their recorded loss/F1/IoU. Evaluation-mode train measurements avoided conflating dropout/augmentation with generalization gaps. Shared errors identify difficult sources, not verified annotation mistakes.

The targeted dropout comparison was followed by source/mask auditing, tiny-data fitting and validation PR analysis; none of these alone establishes a dataset ceiling.

## Recorded protocol, results and evidence

#### Targeted follow-up: dropout 0.6 versus 0.2

Status: completed. One exploratory UNetMFFSE seed-42 run, trained from the same initialization procedure. Only dropout changes from 0.6 to 0.2; the frozen split, Random-16/A1, W1 loss, batch 32, LR 3e-4, optimizer, scheduler, weight decay, clipping, precision, patience 10, and maximum 60 epochs are retained. Primary selection remains minimum validation loss. No test inference is run for this follow-up.

Stopped at epoch 23, step 10,695, reason `early_stopping_patience_10`. Selected epoch 13. Recorded runtime: 55.7 minutes.

| Configuration | Split | Loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dropout 0.6 (baseline) | train | 0.1033 | 0.6651 | 0.7285 | 0.6954 | 0.5330 | 0.6590 |
| Dropout 0.6 (baseline) | val | 0.1014 | 0.6625 | 0.7504 | 0.7037 | 0.5429 | 0.6676 |
| Dropout 0.2 | train | 0.1008 | 0.6779 | 0.7326 | 0.7042 | 0.5434 | 0.6679 |
| Dropout 0.2 | val | 0.1008 | 0.6612 | 0.7440 | 0.7001 | 0.5386 | 0.6648 |

At the minimum-loss checkpoint, dropout 0.2 changes validation loss by -0.000575, Forest IoU by -0.0043, and Forest recall by -0.0064. This is one seed and does not establish a global recipe or an architecture ranking.

![Controlled dropout validation curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup-dropout02/validation_curves.png)

Artifacts: [prespecified plan](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup-dropout02/plan.json), [evaluation metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup-dropout02/eval_mode_results.csv), [run directory](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup-dropout02). TensorBoard validation metrics are explicitly logged for this follow-up.
