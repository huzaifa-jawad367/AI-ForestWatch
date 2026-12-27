# 31. MFF+SE iteration decision log

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](30-large-dataset-validation-pr-analysis.md) · [Next](32-mff-se-descriptive-test-comparison.md)

**Experiment period:** 2026-10-17–18. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/iterations.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/iterations.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Full-width fusion, matched SE placement, residual/identity variants, D4 and the physically linked spectral pilots did not produce a qualifying replicated MFF+SE gain. The retained negative results constrain these particular implementations and recipes.

RGB/MS reproduction and the unified failure audit followed. Repeated validation reuse and single-seed pilots limit causal or significance claims; the experiments do not establish an irreducible ceiling.

## Recorded protocol, results and evidence

### Iteration decision log

- 2026-10-18T00:42:06.974226+00:00: Run compact-mff-encse seed 42: Align SE placement with the existing encoder-SE control; preserve the current compact fused widths. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T02:01:39.668019+00:00: Observed compact-mff-encse-s42: validation loss 0.099603, Forest IoU 0.5421 (delta vs original paired Vanilla -0.0045), recall 0.7201; selected epoch 22.0.
- 2026-10-18T02:01:39.677815+00:00: Run full-mff-encse seed 42: Restore original skip widths, changing only fusion output capacity from the matched compact encoder-SE variant. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T03:08:11.920657+00:00: Observed full-mff-encse-s42: validation loss 0.100674, Forest IoU 0.5454 (delta vs original paired Vanilla -0.0013), recall 0.7598; selected epoch 14.0.
- 2026-10-18T03:08:11.928007+00:00: Run full-mff-only seed 42: Complete the Vanilla/SE/MFF/MFF+SE factorial at full original skip widths and matched SE placement. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T04:42:45.183380+00:00: Observed full-mff-only-s42: validation loss 0.100854, Forest IoU 0.5447 (delta vs original paired Vanilla -0.0020), recall 0.7596; selected epoch 25.0.

### Matched-placement, full-width MFF/SE factorial (seed 42)

All use the same frozen protocol. Original skip widths are retained. SE, when enabled, is in the encoder only. Existing Vanilla and encoder-SE results are reused.

| Modules | Validation Forest IoU |
| --- | ---: |
| Neither | 0.54666 |
| Encoder SE only | 0.54321 |
| Full-width MFF only | 0.54471 |
| Full-width MFF + encoder SE | 0.54536 |

MFF effect without SE: -0.00196; MFF effect with SE: +0.00215; SE effect without MFF: -0.00346; SE effect with MFF: +0.00065. Interaction: +0.00411. Single-seed contrasts remain exploratory.

- 2026-10-18T04:42:45.197783+00:00: Run residual-mff-encse seed 42: Preserve each original skip and learn an initially zero-scaled fused residual, instead of replacing the skip. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T06:01:47.948036+00:00: Observed residual-mff-encse-s42: validation loss 0.100499, Forest IoU 0.5436 (delta vs original paired Vanilla -0.0031), recall 0.7465; selected epoch 18.0.
- 2026-10-18T06:01:47.954422+00:00: Run residual-mff-identityse seed 42: Initialize encoder SE at identity to preserve feature magnitudes while the residual fusion path learns. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T07:14:50.467515+00:00: Observed residual-mff-identityse-s42: validation loss 0.101319, Forest IoU 0.5455 (delta vs original paired Vanilla -0.0012), recall 0.7807; selected epoch 16.0.
- 2026-10-18T07:14:50.474501+00:00: No replicated architecture gain yet. Test D4 on the strongest MFF+SE pilot with a paired Vanilla control; keep all other settings fixed. This tests transfer under transformed training inputs, not a new checkpoint policy.
- 2026-10-18T07:14:50.481132+00:00: Run vanilla-d4 seed 42: Paired Vanilla control for the same generalization intervention. Augmentation D4; primary checkpoint remains minimum validation loss.
- 2026-10-18T08:23:53.103858+00:00: Observed vanilla-d4-s42: validation loss 0.100944, Forest IoU 0.5462 (delta vs original paired Vanilla -0.0005), recall 0.7577; selected epoch 24.0.
- 2026-10-18T08:23:53.111311+00:00: Run residual-mff-identityse-d4 seed 42: Test additional paired rotations preserving all channels and labels. Augmentation D4; primary checkpoint remains minimum validation loss.
- 2026-10-18T09:42:55.711489+00:00: Observed residual-mff-identityse-d4-s42: validation loss 0.100988, Forest IoU 0.5441 (delta vs original paired Vanilla -0.0026), recall 0.7807; selected epoch 17.0.
- 2026-10-18T09:42:55.718971+00:00: No replicated architecture gain yet. Test spectral on the strongest MFF+SE pilot with a paired Vanilla control; keep all other settings fixed. This tests transfer under transformed training inputs, not a new checkpoint policy.
- 2026-10-18T09:42:55.725959+00:00: Run vanilla-spectral seed 42: Paired Vanilla control for the same generalization intervention. Augmentation spectral; primary checkpoint remains minimum validation loss.
- 2026-10-18T11:20:41.659436+00:00: Observed vanilla-spectral-s42: validation loss 0.099861, Forest IoU 0.5453 (delta vs original paired Vanilla -0.0014), recall 0.7739; selected epoch 35.0.
- 2026-10-18T11:20:41.668798+00:00: Run residual-mff-identityse-spectral seed 42: Perturb raw reflectance bands mildly, retain thermal bands, and recompute derived indices before frozen normalization; test appearance robustness. Augmentation spectral; primary checkpoint remains minimum validation loss.
- 2026-10-18T12:31:13.868544+00:00: Observed residual-mff-identityse-spectral-s42: validation loss 0.101266, Forest IoU 0.5416 (delta vs original paired Vanilla -0.0050), recall 0.7369; selected epoch 14.0.
