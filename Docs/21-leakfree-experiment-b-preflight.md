# 21. Larger leak-free Experiment B preflight

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](20-superseded-experiment-b-wrong-split.md) · [Next](22-leakfree-experiment-b-results.md)

**Experiment period:** 2026-10-12. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/experiment_B_preflight.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/experiment_B_preflight.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

On the larger split, useful validation checkpoints occurred well beyond epoch 1. Across three seeds, descriptive test Forest IoU averaged about 0.5278 (Vanilla), 0.5220 (SE), and 0.5206 (MFF+SE). This did not establish an advantage for the added blocks.

This motivated evaluation-mode training measurements, checkpoint-policy checks, shared-error inspection and a targeted dropout follow-up. The later membership audit corrects the earlier old-test mapping to 7 large-train / 13 large-val / 17 large-test sources.

## Recorded protocol, results and evidence

## Experiment B preflight

### Dataset and split

- Dataset root: `Data\AI_ForestWatch\Forest-Dataset\pickle_data`; version is the checked-in/on-disk Forest-Dataset inventory.
- Inventory: **1162** `.pkl` sources; inventory equals the manifest source table.
- Source-level split is taken from the explicitly requested `Data\AI_ForestWatch\Forest-Dataset\temp_split_seed42_leakfree` directory: train **929**, validation **116**, test **117**. All 1,162 source file hashes match the derived v3 manifest.
- Deterministic split provenance: seed **42**, algorithm `author_single_shuffle_80_10_10_deterministic_v1_leakfree_rebalance`. Membership is matched to that directory's `split_membership.csv`.
- Derived v3 split SHA-256: `3d38ae25c6ed9cd17f2069b1d7d6a699b3a8f4feb30bf93d855bd9f8017e55a8`. Train-only normalization SHA-256: `e748073fff167e334b7479539e42ceedd65a0f79225f9733e930cfe308897a70`. The requested source split-manifest SHA-256 is `552c76933195c426b6c96e80d343414fff24a93efd81a2138e5c75d058523caf`; the membership CSV fingerprint is `1f5982dba30244eaa2c1ddcb60135dbb51ef61588815ca6aa7c44bbbeceff0a6`.
- Pairwise source overlap: train/validation **0**, train/test **0**, validation/test **0**.
- Source inventory name/size hash from the split provenance: `FDA6DD38AD0347F717F85253ED07198105E089CA7FADC82D318BAA353C80887C`.

### Data checks

- Every tile decodes as 256×256 with **11 raw float32 bands** and a 256×256 uint16 mask. The seven repository indices produce the requested 18 channels in this order: raw bands 1–11, NDVI, EVI, SAVI, MSAVI, NDMI, NBR, NBR2.
- All tiles decoded; no shape errors, non-finite labelled input pixels, unexpected labels, or exact source-content hashes repeated across the current splits.
- Label convention verified from `utils/labels.py`: raw **0** is unknown/ignored, raw **1** maps to Non-Forest (model class 0), and raw **2** maps to Forest (model class 1), with `ignore_index=-100`.
- Train-only normalization was recomputed over **46,905,233** eligible training pixels using the requested split. Maximum mean delta versus the freshly saved artifact **0**, maximum population-std delta **0**. Validation/test pixels were excluded.
- Per-split raw label pixel counts (0 / 1 / 2): `{"test": {"0": 2034710, "1": 3998108, "2": 1634894}, "train": {"0": 13902222, "1": 34273195, "2": 12707527}, "val": {"0": 1894458, "1": 4202330, "2": 1505388}}`.
- Filename-prefix region counts are recorded in `preflight_audit.json`. They occur across all splits; **this is not a geographic holdout**.

### Duplicate/leakage audit

- Compared all **369** older small-dataset sources by decoded arrays: **369** have exactly matching 11 raw image bands and **369** have exactly matching masks. These are the same source tiles in the larger inventory, not independent new sources.
- The larger inventory contains **793** additional source filenames beyond those exact small-dataset matches. They expand source-tile diversity, but spatial independence is unverified without coordinates.
- Additional source filenames assigned to large train/validation/test are **590 / 103 / 100**.
- Old small train sources assigned to the large train/val/test: `{"train": 295}`.
- Old small validation sources assigned to the large train/val/test: `{"train": 37}`.
- Old small test sources assigned to the requested train/validation/test: `{"test": 17, "train": 7, "val": 13}`. Historical cross-dataset comparisons and any such old small-test tiles in the Experiment B test set are not untouched/independent of prior project evaluation.
- The requested test set contains **17** prior small-set source tiles total (0 old train, 0 old validation, 17 old test). They remain separate from Experiment B training; report scores as descriptive with this historical exposure disclosed.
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

Dataset and artifact preflight passed. The validation/test split has source-level disjointness; the cross-dataset historical overlap above is an interpretation limitation. Three seed-42 architecture smoke checks, including checkpoint reload/resume, are pending.
