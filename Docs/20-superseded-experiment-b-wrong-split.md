# 20. Experiment B wrong-split run exclusion

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](19-superseded-experiment-b-preflight.md) · [Next](21-leakfree-experiment-b-preflight.md)

**Experiment period:** 2026-10-12. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset/SUPERSEDED.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset/SUPERSEDED.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

This initial Experiment B used temp_split_seed42 instead of the explicitly requested temp_split_seed42_leakfree. Its runs are excluded from the corrected architecture comparison.

The experiment was restarted against the requested frozen manifest. Keep this preflight/notice for provenance, not as an additional valid architecture result.

## Recorded protocol, results and evidence

## Superseded Experiment B run set

On 2026-10-12 the first two seed-42 jobs were run with `Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42` by mistake. The user specified `temp_split_seed42_leakfree`.

The first Vanilla UNet-MS training run and the partial UNet-SE seed-42 run, along with all three smoke runs in this directory, are invalid for Experiment B and must not be included in its report or reused as checkpoints. The replications and MFF+SE pilot were not started. No test inference was run.

Corrected preflight, configs, smoke checks, and all new Experiment B runs are isolated under `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/` and use the requested split with its own train-only normalization.
