# 47. Paired-depth interpretation and factorial follow-ups

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](46-paired-depth-monitoring-and-followup-plan.md) · [Next](48-segformer-optimization-plan.md)

**Experiment period:** 2026-10-21. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/FOLLOWUP_ANALYSIS.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/FOLLOWUP_ANALYSIS.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Both original paired models completed 60 epochs. MFF+SE crossed an illustrative IoU threshold earlier (epoch 14 versus 27), but Vanilla had the higher observed peak (0.54935 versus 0.54740). Minimum-loss selection still chose epochs 28 and 13, even under offline patience-10 replay.

Weak mff4 influence persisted, yet deep encoder interventions changed predictions through other routes. The remaining SE-only/MFF-only paired controls were paused for SegFormer priority; they are not completed factorial evidence.

## Recorded protocol, results and evidence

## Paired depth experiments — analysis and adaptive follow-ups

Validation only. Test results do not enter the decision. Additional training stays at seed 42, 60 epochs / 27,900 updates, with early stopping disabled and the same canonical shared initialization and input stream. No extra seeds are automatically launched.

[Original paired report](45-paired-depth-60-epoch-results.md) · [Monitor status](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/monitor_status.json) · [Routing policy](46-paired-depth-monitoring-and-followup-plan.md)

### Decision

Deep encoder information already affects predictions despite weak mff4 output influence. The remaining useful question is whether MFF and SE have separate or interacting effects; complete the paired factorial.

Minimum-loss checkpoint Forest IoU delta: -0.00410; mIoU delta: +0.00417.

### Offline patience-10 replay

| Model | Would stop at epoch | Selected epoch at that stop | Selected epoch with full 60 |
| --- | --- | --- | --- |
| vanilla-s42 | 38.0 | 28.0 | 28.0 |
| full-mff-encse-s42 | 23.0 | 13.0 | 13.0 |

This replay isolates the stopping rule on the current trajectories. Comparing these runs to older experiments would additionally mix initialization, batch stream and architecture changes.

### Earlier useful performance versus higher attainable performance

| Model | First epoch with Forest IoU >= 0.545 | Updates to that point | Elapsed minutes | Peak Forest IoU over 60 epochs | Peak epoch | Minimum-loss checkpoint Forest IoU |
| --- | --- | --- | --- | --- | --- | --- |
| vanilla-s42 | 27.0 | 12555 | 54.04 | 0.54935 | 27.0 | 0.54414 |
| full-mff-encse-s42 | 14.0 | 6510 | 40.58 | 0.54740 | 14.0 | 0.54005 |

MFF+SE reaches this illustrative threshold earlier in seed 42, including elapsed time, but its per-update cost is higher. First-crossing times and peak scores are descriptive, not statistical convergence tests or a change to checkpoint selection. Its epoch-14 IoU 0.54740 exceeds Vanilla epoch 30 (0.54673) by only 0.00067 (0.067 percentage points). Vanilla actually peaks at 0.54935 at epoch 27. Faster arrival at useful performance does not establish a higher attainable score.

At matched epoch 30 the models are almost identical (Vanilla 0.54673, MFF+SE 0.54680). The mechanism could involve multiscale access or SE changing optimization; the SE-only/MFF-only controls are required to attribute it.

### Deep encoder information, across all routes

`fusion_deep_*` alters stage-4 projected features in all four MFF blocks. `encoder4_*` alters the encoder output before both fusion and bottleneck. Source-level shuffle rolls batches by four crops, preserving the batch feature-value distribution. These are sensitivity diagnostics; zeroing can introduce distribution shifts and shuffle is a complementary control, not a causal proof.

| Model | Checkpoint | Altered route | Forest IoU | mIoU | Changed predictions | Mean probability change |
| --- | --- | --- | --- | --- | --- | --- |
| vanilla-s42 | selected_min_loss | baseline | 0.54414 | 0.66248 | 0 | 0.0000000 |
| vanilla-s42 | selected_min_loss | encoder4_zero | 0.48459 | 0.58160 | 701884 | 0.0714793 |
| vanilla-s42 | selected_min_loss | encoder4_shuffle | 0.52889 | 0.64965 | 351528 | 0.0395008 |
| vanilla-s42 | epoch60 | baseline | 0.54228 | 0.66650 | 0 | 0.0000000 |
| vanilla-s42 | epoch60 | encoder4_zero | 0.49207 | 0.59633 | 673833 | 0.0711412 |
| vanilla-s42 | epoch60 | encoder4_shuffle | 0.52697 | 0.65889 | 326285 | 0.0424625 |
| full-mff-encse-s42 | selected_min_loss | baseline | 0.54005 | 0.66665 | 0 | 0.0000000 |
| full-mff-encse-s42 | selected_min_loss | fusion_deep_zero | 0.53957 | 0.66327 | 162290 | 0.0238013 |
| full-mff-encse-s42 | selected_min_loss | fusion_deep_shuffle | 0.53351 | 0.66456 | 203040 | 0.0320411 |
| full-mff-encse-s42 | selected_min_loss | encoder4_zero | 0.53958 | 0.66323 | 161993 | 0.0234443 |
| full-mff-encse-s42 | selected_min_loss | encoder4_shuffle | 0.53353 | 0.66456 | 202859 | 0.0320006 |
| full-mff-encse-s42 | epoch60 | baseline | 0.53863 | 0.66197 | 0 | 0.0000000 |
| full-mff-encse-s42 | epoch60 | fusion_deep_zero | 0.52549 | 0.64425 | 486191 | 0.0660657 |
| full-mff-encse-s42 | epoch60 | fusion_deep_shuffle | 0.53144 | 0.65239 | 439617 | 0.0552511 |
| full-mff-encse-s42 | epoch60 | encoder4_zero | 0.52468 | 0.64288 | 494848 | 0.0671374 |
| full-mff-encse-s42 | epoch60 | encoder4_shuffle | 0.53143 | 0.65241 | 440200 | 0.0553056 |

[All checkpoint encoder sensitivity measurements](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/deep_encoder_sensitivity.csv).

### Follow-up runs

| Run | Latest validation epoch | Best-loss epoch | Selected Forest IoU | Selected mIoU |
| --- | --- | --- | --- | --- |
| se-only-s42 | 16.0 | 9.0 | 0.53898 | 0.66664 |
| full-mff-only-s42 | queued / preflight | — | — | — |

If influence increases without validation improvement, weak deep-route use is insufficient to explain the plateau. If influence remains weak, the intended restoration has not been demonstrated. A single-seed gain needs later replication. Completed follow-ups retain training logs, trajectory checkpoints, functional sensitivity, fixed-probe gradients and batch-stream pairing checks.

![MFF branch trajectories](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/branch_trajectory.png)
