# 37. Unified failure audit checkpoint inventory

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](36-rgb-ms-shared-error-diagnostics.md) · [Next](38-model69-training-provenance.md)

**Experiment period:** 2026-10-18. **Documentation consolidation:** 2026-10-28.

**Original report:** `analysis/unified_failure_audit/20261018T204448Z/INVENTORY.md`. [Experiment artifacts](../analysis/unified_failure_audit/20261018T204448Z). [Original source text](assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/INVENTORY.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The audit compared aligned source pixels, reproduced eligible checkpoints, measured shared failures and kept Model69 provenance unresolved. Small-dataset evaluations of larger-trained models had leakage and are descriptive only.

A weak deepest MFF skip became a specific mechanistic lead. The pipeline audit separated that lead from loss/label bugs and proposed controlled initialization, input-order and full-training comparisons.

## Recorded protocol, results and evidence

## Checkpoint and source inventory

27 eligible checkpoint artifacts; 1162 source tiles. Gate A passed for all included models; see preflight.json.

Source label mapping verified in utils/labels.py, model/segmentation_metrics.py and base/datagen.py: raw 0 ignored, raw 1 nonforest, raw 2 forest. Softmax channel 1 is forest. This is annotation semantics, not independent validation of annotation correctness.

Checkpoint and source hashes are in inventory.csv and source_inventory.csv. Partial runs are explicitly marked. Models use their own frozen normalization and channels. Model 69 remains eligible with unknown training membership and uncertain historical preprocessing, using the previously validated raw-input path.

Gate A passed: every included model strictly loads, produces finite normalized probabilities, and reconstructs the same source labels and pixel coordinates. See preflight.json.

Gate A passed: every included model strictly loads, produces finite normalized probabilities, and reconstructs the same source labels and pixel coordinates. See preflight.json.
