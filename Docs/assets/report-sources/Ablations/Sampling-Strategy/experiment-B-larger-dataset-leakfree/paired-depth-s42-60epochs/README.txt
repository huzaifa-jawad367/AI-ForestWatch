# Seed-42 paired depth experiment

Two new runs execute sequentially: Vanilla UNet-MS, then full-width MFF with encoder-only SE. Both run 60 complete validation intervals of 465 optimizer updates (27,900 updates / 892,800 crops), without early stopping. Sampling cycles stream across full batches; a sampling cycle is 929 × 16 crops, or 464.5 batches.

The larger frozen source split, fitted normalization, 18 channels, corrected W1 focal loss, A1 paired geometry, batch 32, dropout 0.6, clipping 0.5, AdamW and cosine schedule are retained. Compatible weights and buffers are copied from `canonical_initial_state.pth`; shuffle and per-sample augmentation do not consume model-construction RNG. Candidate batch hashes must match the Vanilla ledger at every update. The comparison adds MFF and encoder SE together; it does not independently estimate their effects.

## Outputs

- [Adaptive monitoring, analysis and follow-ups](FOLLOWUP_ANALYSIS.md) · [Decision policy](MONITOR_PLAN.md) · [Monitor heartbeat](monitor_status.json)
- [Live comparison report](REPORT.md)
- [Prespecified plan](plan.json)
- [Preflight checks](preflight.json)
- `suite_status.json`, `suite-console.txt`, `suite-error.txt`
- `jobs/<job>/artifacts/models/PairedDepth60_UNetMS/ResearchUNet/<job>/`: resumable last checkpoint, selected checkpoints, validation/training telemetry, TensorBoard and trajectory snapshots.
- `jobs/<job>/branch_training.csv`: training feature norms and post-clip gradient norms, sampled every 25 steps and at validation boundaries.
- `jobs/<job>/branch_probe.csv`: un-clipped backward and feature norms on the same eight diverse training sources, evaluated without dropout or BatchNorm updates.
- `jobs/<job>/branch_sensitivity.csv`: full-validation zero-ablation of each MFF output plus the deepest decoder output; pooled Forest IoU, mIoU and functional changes.
- `jobs/<job>/batch_stream.csv`: coordinate/order/augmentation pairing proof.

Diagnostic and trajectory checkpoints: epochs 0, 1, 2, 4, 8, 12, 20, 30, 40, 50, 60. Minimum validation focal loss remains the selection rule; the last epoch is additionally compared at the same update budget. No test evaluation or automatic multi-seed expansion is scheduled.

The full-width design restores skip capacity; it does not guarantee that training will use the deep route. If sensitivity remains weak, the route-restoration mechanism has not been demonstrated. If sensitivity increases without a metric gain, weak branch usage alone is not a sufficient explanation.

## Resume the sequential queue

```powershell
.venv\Scripts\python.exe Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/run_pair.py suite
```

Use this after the existing queue has stopped. It skips completed runs and resumes each unfinished run from its last atomic checkpoint. Sampler state, optimizer, scheduler and RNG are restored. Each resumed diagnostic preserves the training RNG. Preflight-only updates and outputs are isolated under `smokes/`; they are not part of the full training budgets.
