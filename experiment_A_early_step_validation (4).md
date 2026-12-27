# Experiment A — Early-Step Validation and Checkpoint Diagnostics

## Role and objective

You are the coding agent for the AI-ForestWatch multispectral forest-segmentation research repository. **Implement and schedule a controlled diagnostic**, testing whether the existing once-per-budget-epoch validation misses better checkpoints during the first ~2,360 optimizer updates. Do not treat a later or earlier optimum as intrinsically better; measure actual validation segmentation performance.

Read `common_logging_and_evaluation_spec.md` and follow it for both new experiments. Inspect the real repository/configurations before acting; **do not assume paths, TensorBoard tags, datamaps, model interfaces, or GPU capacity**. Document any deviation from the frozen recipe rather than silently changing it.

## Runs

- Vanilla `UNet-MS`, seed `42`.
- `UNet-MFF-SE-MS`, seed `42`.
- Use the **existing frozen small-dataset** source-level split, 18-channel feature construction, training-only normalization, label masking, Random-16 sampling, A1 geometric augmentation, and the frozen W1 class-weighting protocol and learning rate as actually recorded in the repo. Do not guess the numerical W1 weights or LR.
- Preserve all frozen settings: batch size 32, FP32 (AMP/TF32 off), AdamW, weight decay 1e-4, dropout 0.6, global-norm clipping 0.5, the corrected focal loss (gamma 2, class weights as frozen), and the existing step-defined scheduler/budget conventions. Verify these against the canonical config.
- **Only change validation frequency and checkpoint retention**. Start from identical initialization/data-order behavior for a given architecture and seed if deterministic replay is supported. Preserve the training RNG stream: validation must not consume/alter the RNG used for training.

## Evaluation schedule

- Evaluate at optimizer steps **100, 250, 500, 750, 1,000, 1,250, 1,500, 1,750, 2,000, 2,360, 3,000, 4,000, and 5,000**, if those steps are reached. Run evaluation with `model.eval()`, no gradients, the full frozen validation population and valid-label masking; then resume `model.train()`.
- If step-level full validation is prohibitively expensive, report a runtime estimate and select a *fixed, representative, source-level validation subset* for frequent diagnostics **plus full validation at the major checkpoints**. Never directly compare subset results with full-validation results, and never select a final checkpoint based only on the diagnostic subset.
- Define a **budget epoch** from the original step-budget convention; record actual optimizer step, example exposures, and source exposures. **Do not reset/modify the LR schedule** when inserting validation.
- Keep the run short (~5,000 updates), not a new 60-epoch hyperparameter search. If the repo already has compatible checkpoint histories at intermediate steps, reuse those and avoid retraining.

## Metrics and model-selection audit

At every full validation, log: loss (proper valid-pixel normalization); forest and non-forest precision, recall, F1/Dice, IoU; mIoU; valid-pixel accuracy; labelled pixel counts; and per-source-tile counts where possible. During training log loss, LR, pre-clip gradient norm, clipping incidence, global step, budget epoch, and elapsed time. Distinguish training-sample metrics from full-training-set evaluation.

Track and save **three independent checkpoints**, selected using full validation only:

1. `best_val_loss` — lowest validation focal loss.
2. `best_val_forest_iou` — highest Forest IoU.
3. `best_val_miou` — highest mean IoU.

Save `last` separately. Each artifact must include the selected optimizer step, budget epoch, seed, full config, git commit, split/normalization fingerprints, and selection metric. A numerical tie must use a documented deterministic rule. Never infer a checkpoint exists merely from a TensorBoard scalar. Maintain the standard 0.50 threshold for primary selection; threshold tuning is a **separate diagnostic**, performed only on validation data, with its own provenance.

## Analyses and deliverables

Produce:

- An epoch-**and** optimizer-step view of all validation and training curves; show the first 2,360 steps in detail.
- A comparison of best-loss, best-Forest-IoU, and best-mIoU **step, actual checkpoint, and corresponding metrics** for each run.
- A comparison with the prior frozen-protocol checkpoint under an **identical evaluation implementation and split**. Clearly label comparisons between different sampling/aggregation methods as non-comparable.
- A determination of whether a much stronger validation checkpoint occurs **before** the previously observed budget epoch 1; whether the benefit differs for vanilla UNet and MFF+SE; and whether the extra validation changes the training trajectory.
- `experiment_A_summary.md`, `experiment_A_step_metrics.csv`, plots, and reproducible command/config files. Use the directory structure in the shared spec.

## Hold-out test policy

**Do not evaluate the test set at every step or use it to choose a checkpoint.** After the diagnostic policy and checkpoints are fixed using validation only, run a **single clearly labelled held-out test evaluation** for the final prespecified checkpoint(s), if this constitutes an authorized final evaluation in the project's experiment plan. Report it in a separate `test_results.csv` / `test_report.md`, without feeding results back into hyperparameter or model selection. If the project reserves test evaluation until the final protocol freeze, implement the test command but leave it unexecuted and explicitly mark test metrics `not_run`.

## Acceptance criteria

The diagnostic can be reproduced, training settings match the frozen recipe, saved-checkpoint provenance is complete, comparisons use the same evaluation population and metrics, and the conclusion separates **rapid optimization**, **early generalization deterioration**, and **checkpoint sampling artifacts**. Do not make claims about geographic independence unsupported by the split manifest.
