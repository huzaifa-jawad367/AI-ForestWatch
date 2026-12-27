# 52. Maximum-validation-accuracy checkpoint availability

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](51-segformer-frozen-test-comparison.md)

**Experiment period:** 2026-10-25. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison/VAL_ACCURACY_SELECTION.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison/VAL_ACCURACY_SELECTION.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The highest logged validation accuracy was 83.9852% for RGB head ×10 at epoch 16. None of the 13 runs retained its own maximum-validation-accuracy checkpoint. Those epochs’ test metrics cannot be inferred from other weights or scalar logs.

Exact evaluation would require replaying training and retaining the selected states. No replay or test-based epoch selection was performed; do not label 81.09% as the best test accuracy over every epoch.

## Recorded protocol, results and evidence

## Maximum-validation-accuracy checkpoint audit

Requested policy: choose the epoch with maximum pooled validation accuracy, retaining the earliest epoch on an exact tie, then evaluate that checkpoint on the frozen test set.

All 13 runs logged validation accuracy, but **none saved the weights at its maximum-validation-accuracy epoch**. The retained files are minimum-validation-loss, maximum-Forest-IoU, maximum-mIoU and last checkpoints. Their saved global steps were inspected directly and do not match the required global steps. Test metrics for the requested epochs cannot be recovered from scalar logs or from another epoch?s weights. Exact evaluation requires replaying training and retaining these epochs; no replay was started by this audit.

| Configuration | Maximum validation accuracy (%) | Epoch | Step | Required checkpoint | Test accuracy at that epoch |
| --- | --- | --- | --- | --- | --- |
| rgb-head10 | 83.9852 | 16 | 7440 | Missing | Not evaluated |
| rgb-reference | 83.9354 | 40 | 18600 | Missing | Not evaluated |
| rgb-lr2e5 | 83.8437 | 18 | 8370 | Missing | Not evaluated |
| refine-imagenet | 83.8320 | 18 | 8370 | Missing | Not evaluated |
| refine-clip1 | 83.7992 | 18 | 8370 | Missing | Not evaluated |
| rgb-lr1e4 | 83.7917 | 13 | 6045 | Missing | Not evaluated |
| refine-wd1e3 | 83.7646 | 18 | 8370 | Missing | Not evaluated |
| refine-ce | 83.6321 | 18 | 8370 | Missing | Not evaluated |
| rgb-no-decay-norm | 83.6304 | 12 | 5580 | Missing | Not evaluated |
| rgb-head3 | 83.6151 | 12 | 5580 | Missing | Not evaluated |
| ms-rgb-preserve | 83.6053 | 13 | 6045 | Missing | Not evaluated |
| ms-reference | 83.5247 | 6 | 2790 | Missing | Not evaluated |
| ms-transfer | 83.2157 | 15 | 6975 | Missing | Not evaluated |

The existing [test comparison](51-segformer-frozen-test-comparison.md) uses minimum-validation-loss checkpoints; those test scores must not be attributed to the epochs above. The full saved-checkpoint step inventory is in [JSON](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison/val_accuracy_checkpoint_inventory.json).
