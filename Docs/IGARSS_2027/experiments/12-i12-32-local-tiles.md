# Phase 12 · I12 extension to 32 local tiles

The five existing 16-tile draws were extended with 16 distinct blocks each, preserving the exact ordered 16-tile prefixes and the fixed 75 western Nepal test tiles. Prithvi and U-Net each ran both initializations and both previously matched learning rates on all five draws. The 40 training trajectories produced checkpoints at steps 60 and 120. The first comparison keeps update count constant with the 16-tile fits. The second keeps the number of passes through the training set at 15. Ten threshold-only controls complete the 90 evaluations.

At the higher shared rates, 32 versus 16 tiles increased Prithvi IoU by 0.51 points with the KP checkpoint and 0.46 with local-only fitting at equal updates. The gains were 1.02 and 1.34 points at equal passes. U-Net changed by −0.02 and −0.71 points at equal updates and −0.03 and −0.50 points at equal passes. With U-Net's lower rate, both arms gained more than one point in the equal-pass comparison. All 40 fitted arms beat cutoff adjustment on their corresponding 32-tile draw at both checkpoints.

[Complete scores](../../../output/igarss_2027/i12-32-tiles/REPORT.md) · [Per-draw results](../../../output/igarss_2027/i12-32-tiles/results.json) · [Draw and training manifest](../../../output/igarss_2027/i12-32-tiles/manifest.json) · [Paper figure](../../../figures/igarss_2027/i12_budget_0_to_32.pdf)
