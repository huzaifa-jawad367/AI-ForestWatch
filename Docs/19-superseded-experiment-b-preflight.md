# 19. Superseded Experiment B preflight

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](18-experiment-a-test-results.md) · [Next](20-superseded-experiment-b-wrong-split.md)

**Experiment period:** 2026-10-12. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset/experiment_B_preflight.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset/experiment_B_preflight.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

This initial Experiment B used temp_split_seed42 instead of the explicitly requested temp_split_seed42_leakfree. Its runs are excluded from the corrected architecture comparison.

The experiment was restarted against the requested frozen manifest. Keep this preflight/notice for provenance, not as an additional valid architecture result.

## Recorded protocol, results and evidence

## Experiment B preflight

### Dataset and split

- Dataset root: `Data\AI_ForestWatch\Forest-Dataset\pickle_data`; version is the checked-in/on-disk Forest-Dataset inventory.
- Inventory: **1162** `.pkl` sources; inventory equals the manifest source table.
- Source-level split: train **929**, validation **116**, test **117**. All 1,162 source file hashes match the pinned manifest.
- Deterministic split provenance: seed **42**, algorithm `author_single_shuffle_80_10_10_deterministic_v1`. Its source assignments exactly match the Experiment B split artifact.
- Split SHA-256: `0576c10d24e23cd6b7a103db1e7452b3b84e1a575f64d82431be2e7e9ba4d541`. Normalization SHA-256: `3ecb9ec8e82ddde4072d2630bc169efae336179102d82fda1086ca8bacb8f685`.
- Pairwise source overlap: train/validation **0**, train/test **0**, validation/test **0**.
- Source inventory name/size hash from the split provenance: `FDA6DD38AD0347F717F85253ED07198105E089CA7FADC82D318BAA353C80887C`.

### Data checks

- Every tile decodes as 256×256 with **11 raw float32 bands** and a 256×256 uint16 mask. The seven repository indices produce the requested 18 channels in this order: raw bands 1–11, NDVI, EVI, SAVI, MSAVI, NDMI, NBR, NBR2.
- All tiles decoded; no shape errors, non-finite labelled input pixels, unexpected labels, or exact source-content hashes repeated across the current splits.
- Label convention verified from `utils/labels.py`: raw **0** is unknown/ignored, raw **1** maps to Non-Forest (model class 0), and raw **2** maps to Forest (model class 1), with `ignore_index=-100`.
- The pinned train-only normalization was recomputed over the 46,920,757 eligible training pixels. Count matches exactly; maximum mean delta **1.14e-13**, maximum population-std delta **2.94e-10**. Validation/test pixels were excluded.
- Per-split raw label pixel counts (0 / 1 / 2): `{"test": {"0": 2162726, "1": 3907632, "2": 1597354}, "train": {"0": 13890065, "1": 34277891, "2": 12714988}, "val": {"0": 1778599, "1": 4288110, "2": 1535467}}`.
- Filename-prefix region counts are recorded in `preflight_audit.json`. They occur across all splits; **this is not a geographic holdout**.

### Duplicate/leakage audit

- Compared all **369** older small-dataset sources by decoded arrays: **369** have exactly matching 11 raw image bands and **369** have exactly matching masks. These are the same source tiles in the larger inventory, not independent new sources.
- Old small train sources assigned to the large train/val/test: `{"test": 32, "train": 235, "val": 28}`.
- Old small validation sources assigned to the large train/val/test: `{"test": 1, "train": 33, "val": 3}`.
- Old small test sources assigned to the large train/val/test: `{"test": 4, "train": 28, "val": 5}`. This includes **28** old small-test tiles in large training and **4** in the large test set. Historical cross-dataset comparisons and those 4 test tiles are not untouched/independent of prior project evaluation.
- SHA-256 duplicate scan across the current split found **0** repeated full pickle files. A per-band normalized 16×16 spatial-pattern screen found **0** aligned near-duplicate candidates at r≥0.985. This screen does not detect shifted partial overlap; the source data has no geospatial coordinates in these pickle files, so geographic separation and partial-tile adjacency cannot be established.

### Preprocessing and evaluation

- Input clip: **10.0** after applying the train-only mean/std.
- A1 augmentation is the existing paired horizontal/vertical flips, training only. Evaluation is deterministic.
- Validation/test use all four non-overlapping 128×128 quadrants per 256×256 tile. Confusion matrices pool unique valid source pixels exactly once; threshold **0.50**.
- Primary checkpoint: minimum full-validation corrected W1 focal loss. Save best loss, best Forest IoU, best mIoU, and last. Test remains unopened until validation checkpoint selection is locked for the relevant runs.

### Frozen run recipe and compute

- LR 3e-4; AdamW weight decay 1e-4; CosineAnnealingLR T_max 60, eta_min 1e-6, advanced once per budget epoch; W1 weights `[10.0, 16.015226643744583]`; corrected focal gamma 2; batch 32; dropout 0.6; global gradient clipping 0.5; FP32/no AMP/no TF32; max 60 budget epochs; patience 10.
- Random-16 explicitly follows Experiment B's instruction. One sampler epoch selects 16 fresh in-bounds, known-label crop origins per training source, without replacement within each source/epoch, with the existing paired A1 transforms.
- With 929 training sources, each sampler epoch has 14,864 crops. At batch 32, a budget epoch is defined as **465 optimizer updates** (ceil(14,864/32)); scheduler and validation advance at those fixed boundaries. Max budget: **27,900 steps**.
- GPU: NVIDIA GeForce RTX 5070 Ti, 16,303 MiB reported VRAM; strict FP32.
- Repository commit: `77e0b5db27331638df8094c1dd319ed25e124d37` on `ablations/sampling-strategy`; dirty worktree at launch: `True`. Environment versions and architecture smoke metrics will be added to the run report.

### Status

Dataset and artifact preflight passed. The validation/test split has source-level disjointness; the cross-dataset historical overlap above is an interpretation limitation. All three seed-42 architectures passed one-step training, full 116-tile validation, checkpoint serialization/reload, and a resumed optimizer update.
