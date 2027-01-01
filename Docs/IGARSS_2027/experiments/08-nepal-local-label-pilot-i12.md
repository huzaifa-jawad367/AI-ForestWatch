# Phase 8 · I12 western Nepal local-label pilot

**24 training fits and 40 evaluations.** Two models, two local-label budgets (4 and 16 tiles), three paired nested draws, and two trained arms (adapt from KP or train with Nepal labels alone) produced the 24 fits. Twelve threshold-only evaluations used the same local draws. Four source-only controls used the existing KP-trained checkpoints at the fixed and KP-validation cutoffs.

Each draw uses distinct Nepal training blocks and nests the four-tile draw inside the sixteen-tile draw. All arms use the same 75 reserved western Nepal test tiles. Adaptation starts from the seed-42 pooled KP checkpoint. Local-only Prithvi starts with a fresh head on its frozen encoder, and local-only U-Net uses the baseline initialization without supervised KP weights. Each trained arm uses 60 AdamW steps, batch size four, a fixed final-step checkpoint, and a 0.50 cutoff. Test labels do not select the checkpoint or cutoff.

## District-macro results

IoU is mean ± sample standard deviation over the three draws. The other columns give means. Source-only controls each represent one checkpoint.

| Model | Local tiles | Arm | Forest IoU (%) | Precision (%) | Recall (%) | FPR (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Prithvi | 0 | source-only-fixed | 65.08 | 84.36 | 74.98 | 22.14 |
| Prithvi | 0 | source-only-kp-calibrated | 71.28 | 79.85 | 87.95 | 37.08 |
| Prithvi | 4 | threshold-only | 69.62 ± 3.90 | 72.75 | 95.47 | 61.78 |
| Prithvi | 4 | adapted | 73.52 ± 1.00 | 82.45 | 87.48 | 32.91 |
| Prithvi | 4 | local-only | 74.65 ± 0.72 | 82.70 | 88.74 | 30.80 |
| Prithvi | 16 | threshold-only | 71.64 ± 0.22 | 74.23 | 96.18 | 57.69 |
| Prithvi | 16 | adapted | 75.43 ± 0.77 | 79.82 | 93.33 | 40.14 |
| Prithvi | 16 | local-only | 78.36 ± 0.60 | 86.13 | 89.39 | 26.48 |
| U-Net | 0 | source-only-fixed | 66.89 | 67.35 | 99.07 | 75.93 |
| U-Net | 0 | source-only-kp-calibrated | 62.00 | 62.01 | 99.98 | 96.39 |
| U-Net | 4 | threshold-only | 69.12 ± 1.03 | 74.62 | 91.39 | 49.96 |
| U-Net | 4 | adapted | 84.47 ± 1.32 | 90.03 | 93.12 | 15.65 |
| U-Net | 4 | local-only | 84.88 ± 2.29 | 89.50 | 94.62 | 16.20 |
| U-Net | 16 | threshold-only | 69.75 ± 0.31 | 72.29 | 95.52 | 58.06 |
| U-Net | 16 | adapted | 84.16 ± 0.55 | 91.94 | 90.69 | 12.18 |
| U-Net | 16 | local-only | 85.99 ± 1.26 | 91.24 | 93.74 | 13.36 |

## Paired adaptation gain over threshold adjustment

| Model | Local tiles | IoU gain (pp), one per draw |
| --- | ---: | --- |
| Prithvi | 4 | +0.43, +8.85, +2.42 |
| Prithvi | 16 | +4.42, +4.31, +2.65 |
| U-Net | 4 | +17.56, +14.57, +13.92 |
| U-Net | 16 | +14.70, +14.41, +14.12 |

Adaptation beat threshold-only adjustment in all 12 paired model–budget–draw comparisons. At four tiles, U-Net adaptation improved mean IoU by 15.35 points over threshold adjustment and reduced false-positive rate from 49.96% to 15.65%. Local-only U-Net and adapted U-Net reached 84.88% and 84.47%, respectively. The difference is small relative to draw-to-draw variation. The pilot supports training over threshold-only adjustment on this target under the tested recipe. The minimum useful tile budget remains open.

## Evidence

[Pilot report](../../../output/igarss_2027/i12-local-label-pilot/PILOT_REPORT.md) · [All per-draw and per-tile results](../../../output/igarss_2027/i12-local-label-pilot/results.json) · [Frozen draw and optimization recipe](../../../output/igarss_2027/i12-local-label-pilot/manifest.json) · [Checkpoint and completion records](../../../output/igarss_2027/i12-local-label-pilot/queue-status.json)
