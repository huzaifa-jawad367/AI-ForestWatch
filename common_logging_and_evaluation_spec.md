# AI-ForestWatch — Common Logging, Evaluation and Reproducibility Specification

**Scope:** Mandatory shared checklist for Experiment A (early-step validation) and Experiment B (larger-dataset comparison), and reusable for later architecture runs. The agent must inspect canonical repository configurations and actual data. Do not silently manufacture unavailable metrics or invent hyperparameters.

## 0. Core experimental rules

- [ ] Preserve train/validation/test separation at **source-tile level** and document what geographic isolation is or is not guaranteed.
- [ ] No fitting normalization, choosing thresholds, adjusting hyperparameters, choosing epochs, selecting architectures, or deciding which seed to report using held-out test results.
- [ ] Prespecify the primary validation selection criterion and default evaluation threshold; report secondary policies separately.
- [ ] Handle ignored/unknown pixels identically in training, validation, and test. Record source-label mapping and `ignore_index` explicitly.
- [ ] For final primary metrics, count each valid **source-image pixel exactly once** (full-tile or stitched inference). Dense overlapping crop metrics, if retained, must be labelled supplementary and not conflated with unique-pixel results.
- [ ] Define whether each reported metric is **global/micro (pooled confusion matrix)**, **macro/per-tile mean**, or **per-region mean**. Record undefined-class/zero-denominator behavior.
- [ ] Keep original logs/checkpoints immutable; write new artifacts under versioned experiment-specific directories.

## 1. Run identity and reproducibility

- [ ] Experiment ID, architecture and exact architecture config (placement/order of SE and MFF), seed, run state (`queued/running/completed/failed`), start/end timestamps.
- [ ] Git commit SHA, branch, dirty-worktree indicator, software/environment versions, hardware/GPU model and VRAM.
- [ ] Full resolved training config and stable hash: optimizer, initial LR, scheduler and warmup, weight decay, batch size, epochs/step budget, early stopping, dropout, precision mode, clipping, focal loss gamma and **numeric class weights**, checkpoint policy.
- [ ] Actual dataset identity/version, source inventory count, checksums, source-level manifests and hashes; train/validation/test source counts and unique geographic regions where metadata exist.
- [ ] Class mapping, ignore index, number of valid/ignored pixels, per-class counts and prevalence by split. Confirm whether counts refer to unique source pixels or repeated crop exposures.
- [ ] 18-channel feature derivation and order; normalization fit scope, means/stds and fingerprints; train/eval preprocessing differences, if any.
- [ ] Random-16 crop strategy, sampling replacement rules, steps per budget epoch, total optimizer steps, augmentation A1 exact probabilities, dataloader workers and deterministic/reproducibility settings.
- [ ] Resume ancestry and prior checkpoint source; record true global step and budget-epoch mapping even for resumed or interrupted runs.

## 2. Training telemetry

Log at appropriately frequent optimizer-step intervals and aggregate per epoch (do not promise per-step full evaluation if prohibitively expensive):

- [ ] Optimizer global step; budget epoch; epoch count; samples/crops processed; cumulative tile exposures; unique training source count.
- [ ] Training total focal loss and, if implemented, individual class contributions using a documented reduction denominator; finite/nonfinite loss counts.
- [ ] Learning rate per optimizer parameter group; loss-scaler status if used (expected full FP32); scheduler position.
- [ ] Preclip gradient L2 norm, clip threshold, clipped-step fraction, postclip norm if available, skipped optimizer steps, NaN/Inf gradients.
- [ ] Train Forest precision, recall, F1/Dice, IoU; train non-forest equivalents; mIoU and valid-pixel accuracy **with an explicit note whether measured on minibatches vs a fixed full-train evaluation set**.
- [ ] Time/step, steps/sec, data-loader wait time (if available), GPU memory, device utilization (if available) and run interruptions/restarts.

## 3. Validation telemetry and model selection

For every **full-validation checkpoint**, log:

- [ ] Global step, budget epoch, samples/sources seen, evaluation split hash, exact number of valid and ignored pixels.
- [ ] Mean focal loss with documented valid-pixel weighting/reduction.
- [ ] Forest TP/FP/FN/TN and precision, recall, F1/Dice, IoU.
- [ ] Non-forest TP/FP/FN/TN and precision, recall, F1/Dice, IoU.
- [ ] Global/micro mIoU and valid-pixel accuracy. (mIoU is the arithmetic mean of per-class IoU computed from the global confusion matrix; don't call it micro IoU.)
- [ ] Optional separately labelled per-source-tile and per-region metrics; class-absent tile handling.
- [ ] Validation confidence histogram/calibration summaries and threshold-sweep PR/F1/IoU **when explicitly included in the experiment**, with no use of test data for selection.
- [ ] Independent running records for **minimum validation focal loss**, **maximum validation Forest IoU**, **maximum validation mIoU**: selected step, budget epoch, metric value, actual saved-checkpoint path, and deterministic tie-breaking.
- [ ] Which selection criterion is **primary**, and which are exploratory/supplementary; exact primary threshold (default 0.50 unless changed *before* test evaluation).
- [ ] Train–validation gap at matched steps, distinguishing minibatch training numbers from full-dataset evaluation.

## 4. Checkpoint and artifact integrity

- [ ] Save `best_val_loss`, `best_val_forest_iou`, `best_val_miou`, and `last` where the experiment requires them; avoid overwriting distinct epoch checkpoints with a shared filename.
- [ ] Store model state, optimizer/scheduler state, RNG state(s) when practical, resolved config, model architecture, split/normalization fingerprints, step, epoch, seed, and checkpoint-selection criterion.
- [ ] Confirm reload yields identical predictions/metrics within documented numerical tolerance.
- [ ] Handle resumed event files by global step and wall time; deduplicate/reconcile TensorBoard scalar steps; do not confuse best logged epoch with best retained checkpoint.
- [ ] Preserve source paths/tags for TensorBoard scalars; explicitly mark metrics/tags not present instead of imputing them.

## 5. Final held-out test evaluation — separate reporting phase

**Test metrics should be included in the final results, but only after checkpoint/threshold selection is locked on validation.** Do **not** run test inference periodically, choose a threshold on the test set, or revise training decisions based on its results.

- [ ] Final evaluation status: `not_run`, `ready`, `completed`, or `invalidated` with rationale, checkpoint hash, chosen criterion, threshold and frozen protocol version.
- [ ] Exact test manifest/hash, source count, labelled and ignored unique-pixel counts, tile coverage and inference stitching/tiling policy.
- [ ] Test focal loss, confusion matrix (forest/non-forest), valid-pixel accuracy, Forest P/R/F1/Dice/IoU, non-forest P/R/F1/Dice/IoU, and global mIoU.
- [ ] Supplementary macro per-tile means/medians/distributions for Forest IoU and mIoU; note class-absent tiles and denominators.
- [ ] Per-region test performance *if and only if* actual region metadata are present; region source counts and label prevalence.
- [ ] Forest Boundary IoU and mean Boundary IoU **only if metric implementation is verified**; document crop-edge exclusions and ignore-region handling, and do not compare incompatible definitions.
- [ ] Per-tile/source-level confusion counts for paired cross-model comparisons; optional confidence intervals clustered by source/region where data support them.
- [ ] Forest-probability PR curves, calibration plots or threshold tables **descriptive only** at test; never pick the final operating point from test curves.
- [ ] Matched prespecified test examples across architectures: input visualization, target, predicted mask, and TP/FP/FN overlays; ignore pixels clearly marked. Avoid cherry-picking qualitative examples.
- [ ] Report **both** fixed-threshold primary metrics and a predeclared validation-selected-threshold secondary result, if the latter policy was frozen before final test inference. Label each clearly.
- [ ] If previously inspected test data influenced protocol choices, disclose that limitation; where possible designate a truly untouched confirmatory test collection.

## 6. Model efficiency and comparability

- [ ] Number of trainable/total parameters and model size.
- [ ] FLOPs or MACs on declared 18×128×128 input; document counting tool and multiply-add convention.
- [ ] Batch-1 latency and throughput/FPS on identical hardware, input shape, warm-up count, sample count, and synchronization methodology.
- [ ] Peak GPU memory during training and inference (separately), throughput and compute hours/cost if available.
- [ ] Match per-model preprocessing, checkpoint/threshold policy, metric code and test split; distinguish changes in model architecture from changes in data or training budget.

## 7. Data structures and minimum export schema

Keep canonical machine-readable CSV/JSON or Parquet in addition to TensorBoard. Preferred files (adjust to existing repository conventions, but record exact paths):

1. `run_manifest.json`: experiment, run, architecture, seed, git SHA, resolved config/hash, dataset/split/normalization hashes, checkpoint selection policy, execution state.
2. `training_steps.csv`: `experiment_id,run_id,architecture,seed,global_step,budget_epoch,lr,train_loss,grad_norm_preclip,clipped,examples_seen,sources_seen_cumulative,wall_time` plus available telemetry.
3. `validation_metrics.csv`: `run_id,global_step,budget_epoch,checkpoint_id,threshold,val_loss,forest_tp,forest_fp,forest_fn,forest_tn,forest_precision,forest_recall,forest_f1,forest_iou,nonforest_precision,nonforest_recall,nonforest_f1,nonforest_iou,miou,pixel_accuracy,valid_pixels,ignored_pixels,split_hash`.
4. `checkpoint_selection.csv`: `run_id,criterion,selected_step,selected_budget_epoch,criterion_value,checkpoint_path,checkpoint_sha256,threshold`.
5. `test_results.csv`: `run_id,architecture,seed,checkpoint_sha256,selection_criterion,threshold,split_hash,test_loss,forest_precision,forest_recall,forest_f1,forest_iou,nonforest_precision,nonforest_recall,nonforest_f1,nonforest_iou,miou,pixel_accuracy,valid_pixels,ignored_pixels,source_count,aggregation,test_status`.
6. `test_per_tile.csv`: `run_id,source_id,region_id_if_known,valid_pixels,forest_pixels,nonforest_pixels,tp,fp,fn,tn,forest_iou,miou` (define confusion-matrix positive class as Forest).
7. `resource_metrics.csv`, and `qualitative_manifest.csv` for compute and image-selection provenance.

**Note:** `sources_seen_cumulative` measures exposures, not unique sources. Record unique-source counts separately. The exact CSV fields may be extended, but never reuse one field name for incompatible definitions.

## 8. Acceptance audit before calling an experiment complete

- [ ] No split overlap or preprocessing leakage detected within the documented audit scope.
- [ ] Test set untouched until the validation-selected protocol/weights/thresholds were frozen; test status truthfully recorded.
- [ ] Model runs are reproducible from manifest, commit, config, seed and commands.
- [ ] Saved checkpoints exist and correspond to reported selected steps.
- [ ] Every relevant scalar is available, or missing values are explicitly marked and explained.
- [ ] Metrics count valid pixels correctly and aggregation methodology is identical across compared models.
- [ ] Per-seed results and paired comparisons are shown; incomplete/pilot runs clearly labelled.
- [ ] Claims distinguish correlation, hypothesis and demonstrated improvement; no assertion of significance from single-seed differences.
- [ ] `README`/summary reports output paths, errors, deviations, blockers and commands to reproduce the figures/tables.
