# 26. MFF+SE improvement investigation plan

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](25-dropout-followup-results.md) · [Next](27-regional-imagery-and-mask-audit.md)

**Experiment period:** 2026-10-17. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/report_intro.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/report_intro.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Full-width fusion, matched SE placement, residual/identity variants, D4 and the physically linked spectral pilots did not produce a qualifying replicated MFF+SE gain. The retained negative results constrain these particular implementations and recipes.

RGB/MS reproduction and the unified failure audit followed. Repeated validation reuse and single-seed pilots limit causal or significance claims; the experiments do not establish an irreducible ceiling.

## Recorded protocol, results and evidence

## MFF+SE architecture improvement investigation

Status: preparing the serial audit, fitting diagnostics, validation PR analysis, and controlled architecture iterations.

This is a linked continuation of [Experiment B](22-leakfree-experiment-b-results.md). The source split is frozen at 929 training, 116 validation, and 117 test tiles. All new selection uses training and validation information; no new test predictions are used. Original data, prior results, and checkpoints are preserved.

### Decision rules

- Primary checkpoint: minimum complete-validation W1 focal loss; fixed threshold 0.50 for the architecture comparison.
- Report Forest precision, recall, F1, IoU, nonforest metrics, mIoU, loss, training evaluation, regional diagnostics, steps, runtime, and convergence curves.
- A promising architecture candidate must improve mean validation Forest IoU by at least 0.005 over paired Vanilla seeds 42, 123, and 2024, win on at least two seeds, avoid a mean mIoU decline, avoid a mean Forest recall decline greater than 0.01, and avoid a mean validation-loss increase greater than 0.002. These are screening criteria, not a statistical significance claim.
- If an augmentation or sampling change is tested, Vanilla receives that same intervention as a paired control. Improvements shared by both architectures do not establish an MFF+SE advantage.
- Validation PR thresholds are descriptive operating-point diagnostics and remain separate from the fixed-threshold architecture criterion.
- Multiple adaptive trials reuse this validation split. Any result is exploratory; seed replication does not remove validation-set selection bias.

### Serial workflow

1. Audit Karak and Hangu source rasters, masks, preprocessing, split membership, and appearance against Kohistan controls; document metadata gaps and inspect panels.
2. Fit eight fixed training tiles with augmentation and dropout disabled, comparing Vanilla and the existing MFF+SE. Inspect per-module gradients and train/evaluation behavior.
3. Analyze existing validation PR curves globally and by filename region group.
4. Isolate MFF with original skip widths and aligned SE placement, retaining the frozen optimizer, LR, batch, regularization, sampling, and checkpoint policy. Preserve all failed and negative trials.
5. Iterate on evidence: test preservation of the original skip path and SE initialization if appropriate; test one augmentation intervention with a paired Vanilla control if the audit supports it. Replicate the strongest qualifying candidate on seeds 123 and 2024.

No improvement is guaranteed. Negative results and unresolved source-label provenance will be reported explicitly.
