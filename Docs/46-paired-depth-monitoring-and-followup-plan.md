# 46. Paired-depth monitoring and follow-up routing

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](45-paired-depth-60-epoch-results.md) · [Next](47-paired-depth-followup-analysis.md)

**Experiment period:** 2026-10-20–21. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/MONITOR_PLAN.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/MONITOR_PLAN.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Both original paired models completed 60 epochs. MFF+SE crossed an illustrative IoU threshold earlier (epoch 14 versus 27), but Vanilla had the higher observed peak (0.54935 versus 0.54740). Minimum-loss selection still chose epochs 28 and 13, even under offline patience-10 replay.

Weak mff4 influence persisted, yet deep encoder interventions changed predictions through other routes. The remaining SE-only/MFF-only paired controls were paused for SegFormer priority; they are not completed factorial evidence.

## Recorded protocol, results and evidence

## Eight-hour monitoring and adaptive follow-ups

Authorized continuation after the original paired seed-42 run. The original pair is still in progress when this policy is written; partial validation results have already been observed. These are operational routing criteria, not a preregistered confirmatory statistical test.

### Order

1. Poll the original queue every 30 seconds, recording progress and a heartbeat. Wait until both full 60-epoch runs finish and the queue process exits. Attempt one in-place resume if that queue exits prematurely. Never kill or duplicate a live training process.
2. Verify 27,900 identical batch hashes across the original pair. Replay patience-10 early stopping offline using strict improvements in validation loss; compare with the locked full-60 minimum-loss checkpoint.
3. Run validation-only deep-encoder sensitivity at the actual minimum-loss checkpoint and archived epochs 1, 8, 20, 40, and 60. Evaluate:
   - Stage-4 encoder zero and source-level shuffle, affecting both bottleneck and all fusion routes.
   - For MFF, zero and shuffle the stage-4 projected contribution in all four fusion blocks.
   - Baseline reproduction on each checkpoint.
   Shuffle rolls features by four crop positions, keeping one source's quadrants together and preserving the batch feature-value distribution. Zeroing remains a distribution-shifting intervention; use both diagnostics to limit overinterpretation.
4. Select a bounded follow-up:
   - **Combined gain:** at minimum-loss checkpoints, MFF+SE has Forest IoU at least 0.005 higher than Vanilla with no mIoU decline. Run SE-only and full-width MFF-only to separate module contributions.
   - **No combined gain and weak deep information:** at both the selected and final MFF+SE checkpoints, encoder-stage-4 zero and shuffle each change Forest IoU by less than 0.002 in absolute value and mean forest probability by less than 0.001. Run one residual full-width MFF + encoder-SE model. Only the skip-replacement rule changes: retain each direct encoder skip and add zero-initialized learned residual fusion. Identity-SE is not added.
   - **Otherwise:** deep information already influences predictions despite weak `mff4` output influence. Run SE-only and full-width MFF-only to isolate module effects rather than assuming the whole deep encoder is unused.
5. Run chosen jobs sequentially, with batch-32 FP32 smoke checks, full 60 epochs, no early stopping, the same canonical compatible weights and exact Vanilla batch/augmentation stream. Preserve all optimizer, loss, data, augmentation and LR settings. Do not reuse older unmatched/early-stopped runs as these controls.
6. Re-evaluate deep encoder sensitivity on each completed follow-up's selected and epoch-60 checkpoints. Update the analysis, comparisons, branch plots, logs and decision record.

### Limits

- At most **two** additional full training runs; seed **42** only. More seeds await review of these results.
- No test inference or test-driven selection. Existing test metrics do not enter the routing decision.
- Branch influence and performance must be interpreted together. Increased influence alone is not a successful model; unchanged weak influence does not validate the restoration hypothesis.
- The eight-hour window gates starting another new training run. A run already started retains its full 60-epoch budget; it may finish after the window if throughput changes.
- Each failed child analysis/train stage gets at most one resumable retry. A second failure is recorded for review rather than triggering uncontrolled restarts.

### Files

- [Live analysis and follow-ups](47-paired-depth-followup-analysis.md)
- `monitor_status.json`: heartbeat, active stage/process, errors or completion.
- `monitor_journal.jsonl`: stage launches, decisions and completion events.
- `adaptive_decision.json`: measured routing evidence and selected jobs.
- `deep_encoder_sensitivity.csv`, `branch_trajectory.png`.
- `adaptive-followups/`: separate configs, canonical-state copy, baseline ledger reference, smokes, checkpoints and experiment outputs.

The monitor is a local background process and requires the PC to remain running. Restarting it after an interruption reuses completed measurements and resumable training checkpoints.
