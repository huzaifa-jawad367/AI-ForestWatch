# 15. First-five architecture diagnostics protocol

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](14-small-dataset-architecture-comparison-snapshot.md) · [Next](16-first-five-diagnostics-and-pr-curves.md)

**Experiment period:** 2026-10-12. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/architecture-diagnostics-first5/README.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/architecture-diagnostics-first5). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/architecture-diagnostics-first5/README.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Precision–recall curves and checkpoint-policy diagnostics distinguish threshold trade-offs from a loss optimum. Same numerical seed alone does not establish a paired initialization or identical minibatch stream; that was investigated later.

Experiment A added early-step validation and separate loss/Forest-IoU/mIoU checkpoint retention.

## Recorded protocol, results and evidence

## Architecture diagnostics: first four runs plus MFF-SE seed 123

This is a read-only validation audit. It includes Vanilla UNet-MS seed 42, UNet-MFF-MS seed 42, UNet-SE-MS seed 42, UNet-MFF-SE-MS seed 42, and UNet-MFF-SE-MS seed 123. Seed 123 uses its completed `model_best.pth`. The queued seed-2024 run is outside this batch.

The coordinator waits for the active architecture training queue to finish before using the GPU. Launch it with:

```powershell
.venv\Scripts\python.exe -u Ablations\Sampling-Strategy\architecture-diagnostics-first5\diagnose.py --wait-for-training
```

All outputs are written under `results/`. The source configs, checkpoints, data split, training logs, and TensorBoard event files are only read. The validator sweeps forest-probability thresholds from 0.05 to 0.95 on the frozen validation split; it does not access the test split.
