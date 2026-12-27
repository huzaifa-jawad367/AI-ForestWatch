# 8. Learning-rate and class-weighting protocol

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](7-sampling-test-and-model69-comparison.md) · [Next](9-learning-rate-and-weighting-results.md)

**Experiment period:** 2026-10-08. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/protocol-lr-weighting-p10/README.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/protocol-lr-weighting-p10). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/protocol-lr-weighting-p10/README.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Lower LRs did not improve the prespecified small-data validation-loss selection. LR 3e-4 was retained. W1 increased Forest recall by 0.151685 and F1 by 0.033880 versus W0, while reducing Forest precision by 0.058519 and slightly reducing mIoU. Weighting changed the operating trade-off rather than solving generalization.

The first UNet-family matrix used LR 3e-4 and W1 weights [10, 16.015226643744583], with dense stride 8 and A1. Larger-data runs later changed sampling and epoch accounting explicitly.

## Recorded protocol, results and evidence

## Final training-protocol ablations

Run or resume the sequential queue from the repository root:

```powershell
.venv\Scripts\python.exe Ablations\Sampling-Strategy\protocol-lr-weighting-p10\run_protocol.py
```

The queue trains fresh Vanilla UNet-MS jobs at LR 3e-4, 1e-4, then 5e-5 with
W0, selects the LR from validation, reuses that exact run as W0, then trains W1
from the same seed-42 initialization. Existing sampling runs have different
patience settings and are not reused. No tests are evaluated during either
selection stage. After selection, it freezes `FINAL_RECIPE.json`, then evaluates
all four distinct candidates on the small stride-8 test, the 117-tile stride-8
test, and the 117-tile non-overlapping full-coverage test (468 quadrants).

All jobs retain dense stride-8 sampling, A1 paired flips, batch 32, dropout 0.6,
FP32, clipping 0.5, AdamW weight decay 1e-4, CosineAnnealingLR T_max=60 and
eta_min=1e-6, the pinned split/normalization/masking, maximum 60 epochs, and
minimum-validation-loss checkpoints. Patience is 10. One epoch is 2,360 updates.

LR selection ranks each minimum-loss checkpoint by validation loss; ties use
Forest F1. Weight selection ranks the two minimum-objective-loss checkpoints by
Forest F1, then mIoU, then common unweighted focal loss; exact ties retain W0.
The two weighted objectives are not treated as directly comparable validation
losses. All precision/recall trade-offs and numerical gains are reported. With
one seed, this is an exploratory protocol choice, not evidence of statistical
significance. A later best epoch alone never affects selection.

`class_weights.json` records full-tile training class counts, counting every
valid pixel once, excluding unknown labels. W1 has alpha proportional to the
inverse square root of class frequency, scaled to non-forest alpha=10; common
scaling cancels in the inherited weighted-mean focal loss. Gamma stays 2.

Per-class diagnostics include class-conditional focal means and both weighted
and unweighted contributions to global focal loss. Weighted contributions sum
to the global weighted mean; common unweighted contributions sum to the common
unweighted mean. The existing batch-aggregated objective used for checkpoint
selection is retained. Train metrics are accumulated online with augmentation
and dropout, while validation runs in evaluation mode.

Each `jobs/<id>/` contains its config, process status, console log, resumable
last/best checkpoints, full epoch metrics, per-class focal diagnostics, RNG and
sampler state, TensorBoard events, and later descriptive test JSON results.
`jobs/weighting-W0/` records the exact selected LR config and reuse provenance.
`SUMMARY.md`, `comparison.csv`, `curves.png`, `precision-recall.png`, and
`loss-contributions.png` refresh during training. `TEST_RESULTS.md` appears after
the validation decisions freeze. `FINAL_RECIPE.json` and `selected_config.json`
record the recommended global recipe without changing the root protocol.
