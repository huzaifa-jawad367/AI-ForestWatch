# Experiment B — Larger-Dataset Architecture Comparison

## Role and objective

You are the coding agent for the AI-ForestWatch multispectral forest-segmentation repository. Implement and schedule a **controlled comparison of three architectures on the larger ~1,162-source-tile dataset**, testing whether additional independent source diversity helps SE and combined MFF+SE yield reproducible improvements over vanilla UNet.

Read `common_logging_and_evaluation_spec.md` first. Discover and inspect actual dataset contents, manifests, model implementations, and compute availability. **Do not assume the 1,162-tile count, number of usable tiles, split percentages, source regions, or training hyperparameters without verifying them.**

## Model matrix

| Architecture | Initial pilot | Intended replication |
|---|---|---|
| Vanilla `UNet-MS` (18 channels) | Seed 42 | Seeds 123 and 2024 |
| `UNet-SE-MS` | Seed 42 | Seeds 123 and 2024 |
| `UNet-MFF-SE-MS` | Seed 42 | Seeds 123 and 2024 |

Launch the **three seed-42 pilot runs** after passing preflight checks; prepare the other six runs in the queue/configs. Execute all three seeds per architecture when compute allows; **do not condition which architectures get replication on which initial seed looks best**. Do not add MFF-only, SegFormer, FPN, or Mamba to this experiment without explicit authorization.

## Dataset preflight — hard gate before training

1. Verify the exact dataset root, version, inventory and checksums; investigate duplicates and near-duplicates **across** splits, not only matching filenames.
2. Construct or verify **immutable source-tile-level** train/validation/test manifests with zero source overlap; create them deterministically using a recorded split seed and save a manifest hash. Do not silently reuse the small-dataset split or assume it is suitable. Check whether the larger dataset contains tiles duplicated from the smaller dataset or previous training/test sets.
3. Preserve raw source labels **0 = unknown (ignore), 1 and 2 mapped according to the existing verified non-forest/forest convention**; confirm the label mapping from actual code/data. Count invalid and valid pixels, missing/corrupted bands and class prevalence by split. Abort if mapping/feature construction differs unexpectedly.
4. Verify the 18-channel feature construction, derived spectral indices, input scaling, and train-only normalization. Never fit preprocessing statistics using validation/test pixels.
5. Inspect geographic metadata when available, log region identifiers and region/source distribution across splits. **Do not claim geographic holdout**—this is a source-disjoint larger-data experiment. A region-exclusive holdout study is separate and postponed.
6. Audit the evaluation implementation: prefer full-tile coverage and **unique valid-source-pixel** aggregation, not dense overlapping crop aggregates. Apply exactly the same metric code to all models. If outputs require tiled inference, define a deterministic stitching/overlap policy and verify once-per-pixel counting.
7. Preflight one small batch through training and end-to-end evaluation for each architecture; ensure checkpoint serialization and resume work.

If any critical preflight cannot be satisfied, **do not launch**. Report the blocker and the correction needed.

## Training protocol and comparison fairness

- Use the same frozen W1 training recipe **as committed in the repository**, including learning rate, class weights, Random-16 sampler, A1 augmentation, dropout 0.6, AdamW weight decay 1e-4, clipping 0.5, corrected masked focal loss gamma 2, batch size 32, FP32, and scheduler/early-stopping rules. Verify rather than invent numeric settings.
- Maintain the same train/val/test manifests and preprocessing policy across all three architectures and all seeds. Random seeds differ only across the predefined replication axis.
- Keep augmentation restricted to training data; validation/test must be deterministic.
- Log **optimizer steps, cumulative source/crop exposures and unique source count**; budget epochs for the larger dataset may not have the same step meaning as the small dataset.
- Use a **common primary checkpoint policy defined before test inference**, consistent across architectures. Save best validation loss, best Forest IoU, best mIoU and last if supported; distinguish exploratory alternatives from the prespecified primary selection.
- Use threshold 0.50 for the primary model comparison unless the project **prespecifies** a common validation-based threshold-selection procedure for all models before test inference. Validation-optimized thresholds are secondary; never optimize on test.
- Start with short smoke tests, then schedule seed-42 full runs. Do not revise the recipe after seeing test scores. Report pilot results as pilot-only until replications are completed.

## Metrics to log during training, validation and final test

Follow the shared logging specification. At minimum:

- Run metadata: architecture, seed, repo SHA, actual dataset and split hashes, unique source counts, valid pixels and class frequency, normalization fingerprints, sampler settings, optimizer/scheduler, class-weight formula and realized numerical weights.
- Per optimizer step or configured intervals: total/train focal loss, learning rate, preclip gradient norm, clip rate, actual optimizer step, source exposure count, throughput and elapsed time.
- **Full validation** each evaluation: total focal loss, precision/recall/F1/IoU for both classes, mean IoU, accuracy, per-tile metrics and confusion counts; best-loss/best-Forest-IoU/best-mIoU step and epoch.
- **Final held-out test**, evaluated **only after checkpoint and threshold are selected on validation**: same metrics plus unique-pixel confusion matrix, per-tile (and per-region if known) distributions, macro- and pooled summaries, and explicit metric definitions. Where useful, include PR curves from held-out test probabilities as **descriptive only**, not for threshold selection.
- Efficiency (same hardware and input): parameter count, FLOPs/MAC convention, GPU peak memory, batch-1 latency or FPS, hardware/library versions and warm-up policy.
- Qualitative: same prespecified validation/test tile IDs across models; save RGB/spectral visualization, GT, prediction and error overlays with ignore pixels transparent. Do not choose only flattering examples.

## Comparison analysis

1. For each seed, compute paired deltas **SE − vanilla** and **MFF+SE − vanilla** on exactly the same held-out tiles; report mean and SD across seeds as descriptive estimates, not proof of statistical significance.
2. Report raw 0.50-threshold performance and separate validation-threshold-selected performance where prespecified.
3. Contrast training versus validation losses/IoUs to measure overfitting. Ask whether the additional data reduce the generalization gap, but do not assume they will.
4. Compare accuracy, forest F1/IoU, mIoU, non-forest behavior, calibration/precision–recall behavior, boundary metrics if validated, and model cost.
5. If comparing to results from the smaller dataset, **do not attribute score differences to dataset size alone** when test distributions/splits differ. A proper scaling claim requires a controlled nested train-size ablation on a fixed validation/test split; mark that as an optional future study, not part of this run.
6. Distinguish training/evaluation source-disjointness from geographic independence. Avoid the phrase 'leak-free' unless the audited leakage modes are explicitly specified.

## Deliverables

- `experiment_B_preflight.md` and immutable manifest/hash artifacts.
- Reproducible per-seed configs and launch/resume commands; queued-job manifest showing pilot vs planned replications.
- `experiment_B_validation_results.csv`, `experiment_B_final_test_results.csv`, `experiment_B_seed_comparison.csv`, and `experiment_B_summary.md`.
- TensorBoard scalars, checkpoint selection manifest, matched qualitative visualizations, metric curves, and computational-efficiency table.
- Conclude specifically whether there is **consistent, meaningful additional generalization benefit** of SE and/or MFF+SE over vanilla. If differences are tiny/inconsistent, state this; do not change the thesis by inventing a positive result.

## Test-set firewall

Inspect validation repeatedly as specified, but **never** select the training recipe, architecture, epoch, threshold, or seeds using test performance. Test inference belongs to a final held-out reporting phase, after model selection. If the research group is not yet ready for final test evaluation, prepare the command and output schema but leave its status `not_run`.
