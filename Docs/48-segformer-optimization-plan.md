# 48. SegFormer B3 optimization plan

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](47-paired-depth-followup-analysis.md) · [Next](49-segformer-optimization-runbook.md)

**Experiment period:** 2026-10-21. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/PLAN.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/PLAN.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Thirteen 20-epoch screens completed. RGB reference subsequently reached 60 epochs, then the queue stopped at a scheduler consistency assertion. The promoted MS continuation and planned later refinements were not completed. The search itself used validation only.

The modest validation gains led to descriptive frozen-test reporting. Training budgets and the scheduler failure must be disclosed; a planned ten-hour window is not evidence every planned job ran.

## Recorded protocol, results and evidence

## SegFormer B3 optimization plan — seed 42

### Objective and history

Improve Forest IoU/F1 and mIoU on the frozen larger validation population. RGB is primary; an MS transfer sequence checks whether the 18-channel input can benefit from improved optimization and input initialization. This is exploratory validation tuning within a 10-hour scheduling window. The PC's measured throughput determines which optional refinements fit.

The live [REPORT.md](50-segformer-optimization-results.md) inventories **completed** historical runs, their selected validation scores and full config/checkpoint provenance. The established larger-split SegFormer runs are RGB seeds 42 and 123, and MS seed 42. Seed 2024 / MS seed 123 are gaps, but replication follows finding a promising optimization recipe rather than consuming the initial search window. Smoke and queued runs are excluded from historical performance claims.

### Were their training protocols the same?

| Setting | Three historical larger-split SegFormer runs | New optimization |
| --- | --- | --- |
| Source split | 929 train / 116 validation / 117 test, frozen leakfree split | Same, unchanged |
| Inputs | RGB bands 4/3/2 or MS bands 1–18 | Same modalities and ordering |
| Crops, batch | Random-16, 128×128, batch 32 | Same |
| Evaluation | Four nonoverlapping crops covering each complete validation tile; unknown labels ignored | Same, threshold 0.5 |
| Initialization | Pinned ImageNet MiT-B3 encoder, fresh segmentation decoder; random MS input projection | Same reference; identical canonical RGB initialization across trials; explicit MS initialization ablation |
| Sampling RNG | Coordinate seeds independent, shuffle uses shared Torch RNG | Independent paired coordinate/shuffle/A1 streams; every candidate's coordinate ledger checked against reference |
| Normalization | Train-fitted per-channel mean/std, clipping 10 | Same, plus one explicit RGB ImageNet-normalization candidate |
| Objective | Corrected W1 focal, gamma 2 | Same reference; CE and equal-weight one-factor variants |
| Optimizer | AdamW, LR 6e-5 for encoder and decoder; WD 0.01 for all parameters | Explicit parameter-group, encoder/head LR and WD ablations |
| Scheduler | Linear warmup 5%, polynomial decay, 27,900-update horizon | Same reference; one optional 1% warmup variant |
| Clip | 0.5 | Same reference; explicit 1.0 candidate |
| Augmentation | A1 paired horizontal/vertical flips | Same reference; explicit D4 candidate |
| Precision | FP32 | FP32 |
| Stopping | Maximum 60 epochs, patience 10; actual RGB 12/14 and MS 15 epochs | No early stopping; 20-epoch screens, promoted runs continue to 60 |
| Checkpoint | Minimum validation W1 focal loss | Minimum **common W1 focal loss** for every objective variant |

The original UNet and SegFormer recipes differ in optimizer/scheduler, native regularization and pretraining. They must not be described as identical training protocols. Historical small-split or overlapping-evaluation results do not replace the larger, complete-tile validation population here.

Old checkpoints are **reference results only**: the new paired stream and full-budget policy differ, so resuming them as if they were exact matches would be incorrect. Every new trial starts from a pinned canonical initialization; later promotion resumes only that trial's own checkpoint.

### Staged search

#### A. Transfer-learning optimization — RGB

Each screen uses 20 epochs / 9,300 optimizer updates.

1. `rgb-reference`: historical hyperparameters with the new paired stream, no early stop.
2. `rgb-no-decay-norm`: exclude normalization parameters and biases from decay; other settings fixed.
3. `rgb-head10`: from 2, decoder LR multiplier 10 (encoder 6e-5, decoder 6e-4).
4. `rgb-lr2e5`: from 3, encoder 2e-5 / decoder 2e-4.
5. `rgb-lr1e4`: from 3, encoder 1e-4 / decoder 1e-3.
6. `rgb-head3`: from the strongest preceding RGB result, decoder multiplier 3; its actual parent is recorded.

Each row identifies its parent. These are controlled contrasts within a staged search, not one large factorial; a later combined recipe's effect cannot be attributed to a single change relative to the original baseline.

#### B. MS transfer — if reserve permits

- `ms-reference`: same historical optimizer/reference settings, 18-channel random first projection.
- `ms-transfer`: selected Stage-A optimizer settings; same random MS projection and dataset normalization.
- `ms-rgb-preserve`: same as MS transfer, but initialize the input projection with pretrained RGB kernels in MS channels 4/3/2 and zeros in the remaining channels. All extra channels remain trainable. This changes only projection initialization.

MS copies every shape-compatible tensor from the canonical RGB state, including the fresh decoder. A distinct canonical random MS projection is retained for both random-initialization controls. ImageNet normalization is a RGB-only ablation, not applied wholesale to 18 channels.

#### C. One-factor refinements around the selected RGB optimizer

In priority order, as time permits:

1. RGB ImageNet mean/std instead of dataset mean/std. The imagery is already floating-point reflectance: no division by 255 is added, and no resizing/label reduction is silently introduced.
2. Weighted cross-entropy (`gamma=0`) versus focal (`gamma=2`), same W1 ratio.
3. WD 0.001 versus 0.01.
4. Gradient clipping 1.0 versus 0.5.
5. Paired D4 versus A1.
6. Equal class weights versus W1.
7. Warmup 1% versus 5% of the unchanged 27,900-update horizon.

Each refinement begins from the same selected parent spec and canonical initial state. They are independent one-factor changes; improvements are not automatically bundled together without a further controlled run.

#### D. Confirmation

Reserve time to extend `rgb-reference` and the strongest screened non-reference candidate to **60 epochs / 27,900 updates**. The strongest candidate may be RGB or MS. Resume optimizer, sampler, RNG and scheduler state; do not restart training or compress/restart the LR schedule.

The screen boundary is a resource-allocation decision, not early stopping and not a completed 60-epoch result. A slowly improving setting can be missed by screening; report this limitation. No new screening job starts if its estimated runtime would consume the protected confirmation reserve. A started confirmation completes its 60 epochs even if throughput changes and it slightly exceeds the scheduling window.

### Selection, logging and reporting

- Fixed checkpoint criterion across all trials: minimum full-validation **W1 focal loss, gamma 2**, even if the training objective is CE or equal weights. Raw training losses from different objectives are not ranked against each other.
- Trial promotion: Forest IoU at that locked checkpoint, then mIoU, then lower common validation loss. Other saved checkpoint policies are descriptive and do not silently replace the criterion.
- Save configs/specs, parent decisions, pinned pretrained revision and canonical initial weights, resumable last checkpoints, three validation policy checkpoints, optimizer-step logs, sampling histories, exact batch hashes, TensorBoard and convergence curves.
- Report train loss as that run's training objective and also common train W1 focal loss. Log validation common focal loss, per-class precision/recall/F1/IoU, mIoU, accuracy and focal class contributions. Use the common loss for interpretable train–validation loss gaps across objectives.
- Separate 20-epoch screening from full confirmations, and distinguish historical baselines from newly paired controls.
- No test inference, threshold fitting, split changes or label changes. Any promising recipe remains a single-seed, repeatedly validation-tuned result pending replication and an untouched future holdout.

### Why these directions?

The [original NVlabs B3 training configuration](https://github.com/NVlabs/SegFormer/blob/master/local_configs/segformer/B3/segformer.b3.512x512.ade.160k.py) uses a 10× head LR and excludes normalization parameters from weight decay. Our completed runs used a uniform LR and decay, making this an unfilled transfer-learning comparison. This is motivation, not evidence those settings are optimal for Landsat.

[Hugging Face's SegFormer documentation](https://huggingface.co/docs/transformers/model_doc/segformer) specifies the image processor's normalization and rescaling controls. Dataset normalization versus those RGB statistics is a targeted compatibility experiment; reflectance inputs should not be mistakenly rescaled as byte-valued photographs.

### Runtime and queue policy

Historical throughput was approximately 90 seconds per RGB epoch and 119 seconds per MS epoch. Expected screens are roughly 30–40 minutes each; a 20→60 continuation roughly 60–80 minutes. Actual measured throughput replaces estimates during scheduling. Optional screens are skipped rather than stealing the confirmation reserve.

All GPU work is serial. The UNet-control monitor is paused and SE-only is checkpointed at epoch 16 for later resumption. SegFormer outputs stay in this directory. Resume or inspect using `tune.py`; an error stops the search instead of allowing invalid or missing results to determine subsequent parents.
