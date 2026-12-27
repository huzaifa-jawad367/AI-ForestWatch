# 16. First-five diagnostics and precision–recall curves

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](15-first-five-diagnostics-protocol.md) · [Next](17-experiment-a-early-step-validation.md)

**Experiment period:** 2026-10-12. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/architecture-diagnostics-first5/results/architecture_diagnostics.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/architecture-diagnostics-first5/results). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/architecture-diagnostics-first5/results/architecture_diagnostics.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Precision–recall curves and checkpoint-policy diagnostics distinguish threshold trade-offs from a loss optimum. Same numerical seed alone does not establish a paired initialization or identical minibatch stream; that was investigated later.

Experiment A added early-step validation and separate loss/Forest-IoU/mIoU checkpoint retention.

## Recorded protocol, results and evidence

## AI-ForestWatch architecture diagnostics

Read-only audit of the first four runs (Vanilla seed 42, MFF seed 42, SE seed 42, MFF-SE seed 42) plus the completed MFF-SE seed-123 best checkpoint. MFF-SE seed 2024 is excluded from this requested batch. The checkpoint and validation data are unchanged.

TensorBoard scalars were read directly from event files. Global steps are optimizer steps; epoch mapping uses matching committed metrics rows. Duplicate tag/step observations from resumed event files use the latest wall time.

### Threshold diagnosis

Thresholds are applied to the forest softmax probability. Validation labels 0 are ignored; source labels 1 and 2 map to non-forest and forest. Each checkpoint is inferred once while accumulating confusion counts across thresholds 0.05–0.95 in 0.05 increments. F1 and IoU are monotonic transforms for one class, so their maximizing thresholds should agree except for ties. The chosen thresholds are validation diagnostics only and are not applied to test data.

| Run | Seed | Point | Threshold | Forest P | Forest R | Forest F1 | Forest IoU | Non-forest P | Non-forest R | Non-forest F1 | Non-forest IoU | mIoU |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla UNet-MS | 42 | standard_0.50 | 0.50 | 0.5038 | 0.6807 | 0.5791 | 0.4075 | 0.9064 | 0.8218 | 0.8620 | 0.7575 | 0.5825 |
| Vanilla UNet-MS | 42 | best_forest_f1 | 0.50 | 0.5038 | 0.6807 | 0.5791 | 0.4075 | 0.9064 | 0.8218 | 0.8620 | 0.7575 | 0.5825 |
| Vanilla UNet-MS | 42 | best_forest_iou | 0.50 | 0.5038 | 0.6807 | 0.5791 | 0.4075 | 0.9064 | 0.8218 | 0.8620 | 0.7575 | 0.5825 |
| Vanilla UNet-MS | 42 | best_mean_iou | 0.50 | 0.5038 | 0.6807 | 0.5791 | 0.4075 | 0.9064 | 0.8218 | 0.8620 | 0.7575 | 0.5825 |
| UNet-MFF-MS | 42 | standard_0.50 | 0.50 | 0.5792 | 0.5749 | 0.5771 | 0.4055 | 0.8872 | 0.8890 | 0.8881 | 0.7987 | 0.6021 |
| UNet-MFF-MS | 42 | best_forest_f1 | 0.45 | 0.5232 | 0.6627 | 0.5848 | 0.4132 | 0.9035 | 0.8395 | 0.8703 | 0.7704 | 0.5918 |
| UNet-MFF-MS | 42 | best_forest_iou | 0.45 | 0.5232 | 0.6627 | 0.5848 | 0.4132 | 0.9035 | 0.8395 | 0.8703 | 0.7704 | 0.5918 |
| UNet-MFF-MS | 42 | best_mean_iou | 0.50 | 0.5792 | 0.5749 | 0.5771 | 0.4055 | 0.8872 | 0.8890 | 0.8881 | 0.7987 | 0.6021 |
| UNet-SE-MS | 42 | standard_0.50 | 0.50 | 0.5825 | 0.5707 | 0.5765 | 0.4050 | 0.8865 | 0.8913 | 0.8889 | 0.8000 | 0.6025 |
| UNet-SE-MS | 42 | best_forest_f1 | 0.45 | 0.5218 | 0.6738 | 0.5881 | 0.4166 | 0.9060 | 0.8359 | 0.8695 | 0.7692 | 0.5929 |
| UNet-SE-MS | 42 | best_forest_iou | 0.45 | 0.5218 | 0.6738 | 0.5881 | 0.4166 | 0.9060 | 0.8359 | 0.8695 | 0.7692 | 0.5929 |
| UNet-SE-MS | 42 | best_mean_iou | 0.50 | 0.5825 | 0.5707 | 0.5765 | 0.4050 | 0.8865 | 0.8913 | 0.8889 | 0.8000 | 0.6025 |
| UNet-MFF-SE-MS | 42 | standard_0.50 | 0.50 | 0.6325 | 0.4233 | 0.5072 | 0.3397 | 0.8591 | 0.9346 | 0.8953 | 0.8104 | 0.5751 |
| UNet-MFF-SE-MS | 42 | best_forest_f1 | 0.40 | 0.5038 | 0.6987 | 0.5855 | 0.4139 | 0.9107 | 0.8170 | 0.8614 | 0.7565 | 0.5852 |
| UNet-MFF-SE-MS | 42 | best_forest_iou | 0.40 | 0.5038 | 0.6987 | 0.5855 | 0.4139 | 0.9107 | 0.8170 | 0.8614 | 0.7565 | 0.5852 |
| UNet-MFF-SE-MS | 42 | best_mean_iou | 0.45 | 0.5681 | 0.5741 | 0.5711 | 0.3997 | 0.8865 | 0.8840 | 0.8852 | 0.7941 | 0.5969 |
| UNet-MFF-SE-MS | 123 | standard_0.50 | 0.50 | 0.5515 | 0.5977 | 0.5737 | 0.4022 | 0.8906 | 0.8708 | 0.8806 | 0.7867 | 0.5945 |
| UNet-MFF-SE-MS | 123 | best_forest_f1 | 0.45 | 0.4717 | 0.7495 | 0.5790 | 0.4075 | 0.9211 | 0.7769 | 0.8428 | 0.7284 | 0.5679 |
| UNet-MFF-SE-MS | 123 | best_forest_iou | 0.45 | 0.4717 | 0.7495 | 0.5790 | 0.4075 | 0.9211 | 0.7769 | 0.8428 | 0.7284 | 0.5679 |
| UNet-MFF-SE-MS | 123 | best_mean_iou | 0.50 | 0.5515 | 0.5977 | 0.5737 | 0.4022 | 0.8906 | 0.8708 | 0.8806 | 0.7867 | 0.5945 |

#### Architecture ranking

**Forest F1 ranking at standard_0.50:** Vanilla UNet-MS s42 (0.5791) > UNet-MFF-MS s42 (0.5771) > UNet-SE-MS s42 (0.5765) > UNet-MFF-SE-MS s123 (0.5737) > UNet-MFF-SE-MS s42 (0.5072).
**Forest F1 ranking at best_forest_f1:** UNet-SE-MS s42 (0.5881) > UNet-MFF-SE-MS s42 (0.5855) > UNet-MFF-MS s42 (0.5848) > Vanilla UNet-MS s42 (0.5791) > UNet-MFF-SE-MS s123 (0.5790).
**mIoU ranking at best_mean_iou:** UNet-SE-MS s42 (0.6025) > UNet-MFF-MS s42 (0.6021) > UNet-MFF-SE-MS s42 (0.5969) > UNet-MFF-SE-MS s123 (0.5945) > Vanilla UNet-MS s42 (0.5825).

Per-run rows and the threshold operating points are also in `threshold_operating_points.csv`. Optimized rankings use per-model validation-selected thresholds and are subject to validation threshold overfitting.

#### Diagnosis

At threshold 0.50, **UNet-MFF-MS s42** Forest F1/IoU are 0.5771/0.4055, versus Vanilla 0.5791/0.4075.
At threshold 0.50, **UNet-SE-MS s42** Forest F1/IoU are 0.5765/0.4050, versus Vanilla 0.5791/0.4075.
At threshold 0.50, **UNet-MFF-SE-MS s42** Forest F1/IoU are 0.5072/0.3397, versus Vanilla 0.5791/0.4075.
At threshold 0.50, **UNet-MFF-SE-MS s123** Forest F1/IoU are 0.5737/0.4022, versus Vanilla 0.5791/0.4075.
**MFF-SE threshold check:** seed 42: threshold 0.40, Forest recall 0.4233 to 0.6987, F1 0.5072 to 0.5855; seed 123: threshold 0.45, Forest recall 0.5977 to 0.7495, F1 0.5737 to 0.5790. A material gain at a lower threshold suggests a decision-threshold component; remaining deficits versus Vanilla at the optimized point indicate a residual model/generalization gap.
Logged maxima versus min-loss Vanilla checkpoint: UNet-MFF-MS seed42 maximum Forest IoU 0.4055 at epoch 1.0 (min-loss-epoch value 0.4055); UNet-SE-MS seed42 maximum Forest IoU 0.4056 at epoch 5.0 (min-loss-epoch value 0.4050); UNet-MFF-SE-MS seed42 maximum Forest IoU 0.4052 at epoch 2.0 (min-loss-epoch value 0.3397). Vanilla min-loss Forest IoU is 0.4075; see the threshold table for the matched saved-checkpoint threshold comparison.
**Checkpoint timing:** independently best Forest-IoU and mIoU epochs span 1.0–5.0 across the audited runs. Review the per-run epochs in `tensorboard_best_epochs.csv`; minimum-loss selection can miss later metric peaks.
**Checkpoint criterion:** minimum validation focal loss remains reproducible and matches the frozen protocol, but it does not guarantee maximum Forest IoU or mIoU. For a forest-focused deployment, choose a segmentation metric and threshold before a future training matrix, and save its checkpoint explicitly alongside the loss-selected checkpoint.
**Confidence:** Vanilla, MFF, and SE have one seed each in this batch; MFF-SE has two. Cross-seed architectural conclusions remain tentative, and seed 2024 was not included.

#### Checkpoint-selection and TensorBoard audit

See `tensorboard_best_epochs.csv` for every requested metric’s best logged epoch, optimizer step, exact TensorBoard tag, metric at the minimum-loss epoch, and difference. `checkpoint_selection_comparison.csv` records whether the independently best Forest-IoU / mIoU epoch has a corresponding saved checkpoint. Available saved files are listed per run. Metrics from scalar logs do not imply a checkpoint exists for that epoch.

`cross_architecture_comparison.csv` compares the scalar metrics recorded at each run’s minimum-loss, maximum-Forest-IoU, and maximum-mIoU epochs. These are logged epoch metrics; they are not predictions from a saved checkpoint unless that epoch matches `model_best.pth` or `model_last.pth`.

TensorBoard histories and tag names are in `tensorboard_scalar_history.csv`. Missing tags are marked unavailable in the best-epoch table. Validation/training curves are plotted against epochs and optimizer steps in the PNG files.

#### Interpretation limits

Only the minimum-validation-loss model checkpoint and final `model_last.pth` are saved by this trainer. If an independently best segmentation epoch is neither of those epochs, its predictions cannot be re-evaluated from an epoch checkpoint; its reported metrics are logged scalars only. A threshold sweep diagnoses decision-threshold effects on validation probabilities, but does not establish test-set performance. MFF-SE seed 42 versus 123 is descriptive variation across two seeds; do not treat seed 2024 as represented here. The threshold-optimized metrics are exploratory diagnostics; report the standard 0.50 results as the primary comparison unless an operating threshold is chosen in advance for a later, separate evaluation.

#### Figures

![Validation precision–recall curves by class](assets/Ablations/Sampling-Strategy/architecture-diagnostics-first5/results/precision_recall_curves.png)

![Validation metrics by epoch](assets/Ablations/Sampling-Strategy/architecture-diagnostics-first5/results/validation_metrics_by_epoch.png)

![Validation metrics by optimizer step](assets/Ablations/Sampling-Strategy/architecture-diagnostics-first5/results/validation_metrics_by_step.png)

![Training and validation curves](assets/Ablations/Sampling-Strategy/architecture-diagnostics-first5/results/train_validation_curves.png)
