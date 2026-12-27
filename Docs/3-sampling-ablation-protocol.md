# 3. Sampling ablation protocol

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Next](4-initial-sampling-run.md)

**Experiment period:** 2026-10-04. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/README.md`. [Experiment artifacts](../Ablations/Sampling-Strategy). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/README.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Dense overlap was a plausible contributor to rapid memorization. Random-16 had the best minimum-loss validation Forest IoU among the random variants (0.3823), but all random strategies developed large late train–validation gaps. At 108,560 matched updates their Forest F1 gaps were about 0.40–0.41. This does not support crop overlap as the sole explanation.

This motivated testing LR, class weighting and checkpoint timing. The subsequent small-data protocol search deliberately retained dense stride 8; later Experiment A/B used Random-16. These are separate protocol stages, not one unchanged recipe.

## Recorded protocol, results and evidence

## Sampling strategy ablation: Vanilla UNet-MS, seed 42

All implementation and experiment outputs live in this directory on
`ablations/sampling-strategy`. Root training code is imported, never edited.
The original saved seed-42 config supplies every training hyperparameter.

### Run or resume

The active random-only suite uses maximum sampling epochs 480/960/1,920 and
early-stopping patience 50 **budget epochs**, preserving matched update intervals:

```powershell
.venv\Scripts\python.exe Ablations\Sampling-Strategy\run.py --output Ablations\Sampling-Strategy\max-sampling-p50 --early-stop 50 --strategies random-32 random-16 random-8
```

Its live report is `max-sampling-p50/SUMMARY.md`. The earlier baseline suite was
interrupted at the user's request; its last validation checkpoints remain intact.

From the repository root:

```powershell
.venv\Scripts\python.exe Ablations\Sampling-Strategy\run.py
```

The suite trains baseline, Random-32, Random-16, and Random-8 sequentially on the
GPU. Repeating the command skips completed runs and resumes each incomplete run
from its last validation checkpoint. `--prepare-only` writes the plan/configs;
`--report-only` refreshes the summary and plots. Use `--output` for another
directory **inside this folder** to start a separate suite.

### Matched budgets and epoch definitions

An ordinary baseline epoch has 75,520 crops / batch size 32 = 2,360 updates.
Every **budget epoch** has 2,360 successful optimizer updates in every strategy.
Training stops after at most 60 budget epochs: 141,600 updates and normally
4,531,200 crop exposures. All batches contain 32 crops, including across random
sampling epoch boundaries; no partial batches change the exposure budget.
Fully ignored batches do not count as optimizer updates and are logged.

| Strategy | Crops/tile/sampling epoch | Sampling epochs/budget epoch | Maximum sampling epochs |
| --- | ---: | ---: | ---: |
| baseline | 256 fixed grid | 1 | 60 |
| random-32 | 32 fresh coordinates | 8 | 480 |
| random-16 | 16 fresh coordinates | 16 | 960 |
| random-8 | 8 fresh coordinates | 32 | 1,920 |

The original CosineAnnealingLR (T_max=60, eta_min=1e-6) advances once per budget
epoch. Validation, checkpoint selection (`min val_loss`), and early stopping also
operate once per budget epoch, at matched update positions. Patience defaults to
the saved reference's 60. `--early-stop 10` explicitly applies the documented
finalized patience to **all four** runs; do not change it after a suite starts.
The isolated validator checks positive patience separately from the root v3
patience=10 rule, while retaining every other v3 artifact/semantics check. It does
not depend on the user's pre-existing edits to the root protocol validator.
Independent early stopping can produce different final budgets; the report also
compares the latest shared observed update position, so final checkpoints are
not silently treated as an equal-budget comparison.

### Sampling and unchanged protocol

The source-tile split, frozen validation/test coordinates and their overlap,
normalization artifacts, focal loss (gamma=2, equal weights), unknown masking,
Vanilla UNet-MS architecture, dropout 0.6, FP32, seed 42, AdamW, LR 3e-4,
weight decay 1e-4, batch size 32 and clipping norm 0.5 remain unchanged.
All conditions initialize through the same seed-42 `train.main` code.

Random origins are uniformly selected without replacement per tile per sampling
epoch from all in-bounds 128x128 windows with at least one source pixel labelled
1 or 2. This includes origin 128, whereas the historical grid ends at 120.
No forest/non-forest balancing is added. The coordinate RNG is separate from the
augmentation RNG. Fresh means redrawn each epoch; chance repeats across epochs
are allowed. An insufficient number of eligible origins is a fatal audit error.

Image and mask transforms call the existing `BaseTrainDataset.__getitem__`
directly: the existing A1 horizontal/vertical flips remain paired and unchanged.
No rotations, photometric augmentation, or new loss weighting are introduced.
The reference's num_workers=0 is retained, enabling resumable coordinate state
without worker prefetch. Only optional post-training artwork is disabled; test
sampling and metrics remain unchanged.

### Outputs and interpretation

- `plan.json` and `configs/`: pinned input hashes and exact generated configs.
- `runs/<strategy>/models/.../unet_ms_s42/`: last/best resumable checkpoints,
  `metrics.jsonl`, TensorBoard, `summary.json`, original training log and final
  test metrics. Checkpoints include coordinate ordering/cursor, RNG, scheduler,
  update/exposure counts, patience counter and best-validation metadata.
- `sampling_history.jsonl`: epoch coordinate hashes; `sampling_audit.json`:
  valid-origin counts per source tile.
- `SUMMARY.md`, `summary.csv`, `matched_budget.json`, `curves.png`: live/final
  comparison at the minimum-val-loss checkpoint, final checkpoint, and latest
  shared observed update budget. Full CSV includes train/val loss, Forest F1,
  Forest IoU, mIoU, mean/Forest Boundary IoU and loss/F1/IoU gaps.
- `suite_status.json` and per-strategy `status.json`: running/completed/failed
  states, process IDs and wall-clock runtime including setup/final testing.

Loss gap is validation minus training. F1/IoU gaps are training minus validation.
Train metrics accumulate online with dropout/augmentation; validation uses eval
mode. Boundary IoU is measured on both populations without changing gradients.
Validation/test metrics still count overlapping crop exposures, intentionally.
Summaries explicitly show pending/running rows; do not infer conclusions before
all four conditions have results. Training weights and raw run data are ignored
by Git; small reports/configuration artifacts can be committed.

### Verification

```powershell
.venv\Scripts\python.exe Ablations\Sampling-Strategy/checks.py
```

Checks cover frozen baseline parity, eligible fresh coordinates, per-tile counts,
full matched batches, coordinate/RNG resume, shared image/mask transforms, and
optimizer/scheduler/checkpoint budget accounting on a tiny CPU model.
