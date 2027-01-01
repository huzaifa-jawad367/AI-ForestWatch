# Phase 11 · I12 matched learning rates

Prithvi and U-Net each use 4 and 16 Nepal training tiles, five frozen I12 draws, two starting points, and both of the learning rates used in the original I12 experiment. The resulting matrix has 80 fits. The two starting points are the seed-42 pooled KP segmentation checkpoint and the model's Nepal-only initialization.

Within a model, draw, label budget, and rate, the fit pairs use the same ordered Nepal tiles, minibatch shuffling seed, AdamW optimizer, weight decay of 0.01, batch size four, and 60 optimization steps. Training uses deterministic PyTorch operations. The final step supplies the checkpoint, and evaluation uses the same 75 Nepal test tiles with a fixed probability cutoff of 0.50. Prithvi's encoder stays frozen, and the same U-Net layers train in both arms. Both original rates are reported for both starting points.

## Results

KP initialization increased mean forest IoU for Prithvi at both rates and both budgets. At 16 tiles, the mean gain was 2.96 points at 0.0001 and 0.43 points at 0.001. At 0.001 all five 16-tile draws favored KP initialization.

For U-Net, mean initialization differences were smaller than one point throughout. At 16 tiles, the local-only advantage was 0.05 points at 0.00003 and 0.53 points at 0.0003. The paired sample standard deviations were 0.71 and 1.21 points. Both training arms beat the corresponding threshold-only mean across the tested budgets and rates for U-Net. For Prithvi, threshold-only calibration beat the 4-tile local-only arm at the lower rate.

For the paper, use these comparisons to discuss initialization for U-Net and Prithvi. The original unequal-rate results compare complete recipes. DOFA and TerraMind still have only the original recipe comparison in I12.

## Evidence

[Matched-rate report and controls](../../../output/igarss_2027/i12-matched-rate/REPORT.md) · [Ordered draws and recipe](../../../output/igarss_2027/i12-matched-rate/manifest.json) · [Per-draw and per-tile results](../../../output/igarss_2027/i12-matched-rate/results.json) · [Completion record](../../../output/igarss_2027/i12-matched-rate/queue-status.json)
