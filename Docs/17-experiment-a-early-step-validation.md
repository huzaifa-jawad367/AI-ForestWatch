# 17. Experiment A: early-step validation

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](16-first-five-diagnostics-and-pr-curves.md) · [Next](18-experiment-a-test-results.md)

**Experiment period:** 2026-10-12. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-A-early-step/experiment_A_summary.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-A-early-step). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-A-early-step/experiment_A_summary.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

The minimum validation loss occurred at step 2,000 for Vanilla and 1,250 for MFF+SE, before the original 2,360-update epoch boundary. Their Forest-IoU optima occurred at different steps. “Best epoch 1” did not mean the network learned everything possible in one pass.

The next major experiment moved to the larger specified source split and complete-tile unique-pixel evaluation. This was not a nested train-size study, so dataset-size causality cannot be isolated.

## Recorded protocol, results and evidence

## Experiment A — Early-Step Validation and Checkpoint Diagnostics

### Result

The two Random-16, seed-42 runs completed 5,000 optimizer updates each. Full validation used the same 37 frozen validation tiles, evaluated exactly once per source pixel with four nonoverlapping 128×128 quadrants per 256×256 tile. Checkpoint selection was performed on validation only at the fixed 0.50 threshold. Test metrics below were generated only after all six checkpoint choices were locked.

The experiment shows that the validation curve is not represented by a single “best epoch.” In particular, each selection rule can retain a different actual checkpoint. Minimum validation loss occurred before the first 2,360-update budget epoch for both architectures; segmentation IoU optima did not necessarily occur there. This is evidence that sparse once-per-budget-epoch checkpointing can miss a better **loss-selected** checkpoint, while earlier is not uniformly better across segmentation metrics.

#### Scheduled-step checkpoint comparison

| Architecture | Selection rule | Step | Checkpoint epoch | Budget epoch | Val loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU | Nonforest P | Nonforest R | Nonforest F1 | Nonforest IoU | Accuracy | Train−val F1 gap* | Train−val IoU gap* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla UNet-MS | loss | 2000 | 1 | 0.847 | 0.1084 | 0.5680 | 0.6250 | 0.5952 | 0.4236 | 0.6053 | 0.8933 | 0.8686 | 0.8808 | 0.7870 | 0.8158 | 0.0873 | 0.0943 |
| Vanilla UNet-MS | forest_iou | 2360 | 1 | 1.000 | 0.1116 | 0.5236 | 0.7256 | 0.6083 | 0.4371 | 0.5984 | 0.9151 | 0.8175 | 0.8635 | 0.7598 | 0.7976 | 0.0799 | 0.0875 |
| Vanilla UNet-MS | miou | 5000 | 3 | 2.119 | 0.1169 | 0.5770 | 0.6126 | 0.5943 | 0.4228 | 0.6069 | 0.8910 | 0.8758 | 0.8834 | 0.7911 | 0.8188 | 0.1137 | 0.1252 |
| UNet-MFF-SE-MS | loss | 1250 | 1 | 0.530 | 0.1119 | 0.5645 | 0.5701 | 0.5673 | 0.3960 | 0.5905 | 0.8808 | 0.8784 | 0.8796 | 0.7851 | 0.8116 | 0.1076 | 0.1134 |
| UNet-MFF-SE-MS | forest_iou | 4000 | 2 | 1.695 | 0.1186 | 0.5764 | 0.6187 | 0.5968 | 0.4253 | 0.6081 | 0.8924 | 0.8743 | 0.8832 | 0.7909 | 0.8189 | 0.1158 | 0.1282 |
| UNet-MFF-SE-MS | miou | 4000 | 2 | 1.695 | 0.1186 | 0.5764 | 0.6187 | 0.5968 | 0.4253 | 0.6081 | 0.8924 | 0.8743 | 0.8832 | 0.7909 | 0.8189 | 0.1158 | 0.1282 |

Forest / nonforest precision, recall, F1 and IoU are global values from the pooled confusion matrix. mIoU is the arithmetic mean of the two global class IoUs. “Train” curves are minibatch-window summaries from the training crops immediately preceding each validation; they are not a full-train unique-pixel evaluation. The train–validation gaps are therefore descriptive only and are not same-population generalization estimates.

#### When the optimum occurred

- **Vanilla UNet-MS:** minimum validation loss at step 2000 before step 2,360; best Forest IoU across the scheduled grid at step 2360; best mIoU at step 5000.
- **UNet-MFF-SE-MS:** minimum validation loss at step 1250 before step 2,360; best Forest IoU across the scheduled grid at step 4000; best mIoU at step 4000.

The minimum-loss checkpoint is primary. The Forest-IoU and mIoU checkpoints are prespecified secondary checkpoint policies. A model can have its lowest weighted focal loss at one step and its strongest thresholded segmentation overlap at another; a later best epoch by itself is not evidence of a better model.

#### Curves

![Full 5,000-step validation and training curves](assets/Ablations/Sampling-Strategy/experiment-A-early-step/curves_full_5000.png)

![Detail through the first 2,360-update budget epoch](assets/Ablations/Sampling-Strategy/experiment-A-early-step/curves_first_2360.png)

### Comparison to prior frozen W1 checkpoints

The prior W1 checkpoints were re-evaluated using the same unique-pixel validation implementation and same frozen validation split. They were trained with the prior dense-grid sampling history, whereas Experiment A uses Random-16; this makes the training comparisons **non-comparable as a controlled sampling comparison**. Their inference metrics are directly comparable on the same pixels and threshold.

| Prior checkpoint | Epoch | Val loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| prior-W1-vanilla-dense | 1 | 0.1126 | 0.5199 | 0.7168 | 0.6027 | 0.4313 | 0.5945 |
| prior-MFFSE-s42-dense | 1 | 0.1158 | 0.6517 | 0.4551 | 0.5359 | 0.3661 | 0.5883 |

### Held-out test (separate descriptive report)

Validation checkpoint selection was frozen before test inference. Each of the three prespecified checkpoint policies per architecture was evaluated once on all 37 test tiles, with four nonoverlapping 128×128 quadrants per tile (unique pixels), corrected W1 focal loss, and threshold 0.50. No test score was used to select or change a checkpoint. The project has previously reported test evaluations for other runs, so this test collection should not be described as an untouched confirmatory set.

| Run | Validation policy | Selected step | Test loss | Forest P | Forest R | Forest F1 | Forest IoU | Nonforest P | Nonforest R | Nonforest F1 | Nonforest IoU | mIoU | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vanilla-unet-ms-s42 | loss | 2000 | 0.1144 | 0.6497 | 0.7927 | 0.7141 | 0.5553 | 0.9062 | 0.8242 | 0.8632 | 0.7594 | 0.6574 | 0.8150 |
| vanilla-unet-ms-s42 | forest_iou | 2360 | 0.1131 | 0.6153 | 0.8223 | 0.7039 | 0.5431 | 0.9151 | 0.7885 | 0.8471 | 0.7348 | 0.6389 | 0.7983 |
| vanilla-unet-ms-s42 | miou | 5000 | 0.1144 | 0.6740 | 0.7657 | 0.7169 | 0.5588 | 0.8979 | 0.8476 | 0.8720 | 0.7731 | 0.6659 | 0.8237 |
| unet-mff-se-ms-s42 | loss | 1250 | 0.1145 | 0.6567 | 0.7464 | 0.6987 | 0.5369 | 0.8895 | 0.8395 | 0.8637 | 0.7602 | 0.6485 | 0.8123 |
| unet-mff-se-ms-s42 | forest_iou | 4000 | 0.1102 | 0.6460 | 0.8114 | 0.7193 | 0.5617 | 0.9133 | 0.8171 | 0.8625 | 0.7582 | 0.6599 | 0.8154 |
| unet-mff-se-ms-s42 | miou | 4000 | 0.1102 | 0.6460 | 0.8114 | 0.7193 | 0.5617 | 0.9133 | 0.8171 | 0.8625 | 0.7582 | 0.6599 | 0.8154 |

Per-source test confusion counts and macro tile summaries are in `held-out-test/test_per_tile.csv` and `held-out-test/test_macro_tile_summary.csv`. Tile means exclude undefined class scores; the number of contributing tiles is recorded. See [test_report.md](18-experiment-a-test-results.md). Test metrics are descriptive and are not used to declare a winner.

### Training behavior and interpretation

- Both models reached 5,000 updates (160,000 crop exposures, 2.119 budget epochs) with batch size 32. Random-16 samples 16 fresh valid crop coordinates per source tile per sampling epoch; samples are drawn without replacement within a sampling epoch.

| Architecture | Optimizer steps | Budget epochs | Crop exposures | Runtime (s) |
| --- | --- | --- | --- | --- |
| Vanilla UNet-MS | 5000 | 2.119 | 160000 | 1025.3 |
| UNet-MFF-SE-MS | 5000 | 2.119 | 160000 | 1383.5 |

Runtime includes the full-validation passes and log writing.
- The frozen schedule remained AdamW, LR 3e-4, weight decay 1e-4, cosine schedule T_max=60 / eta_min=1e-6 stepped at the original 2,360-update budget boundaries, W1 focal gamma 2 and weights [10.0, 16.015226643744583], dropout 0.6, and global norm clip 0.5. Runs used FP32, no AMP, and TF32 disabled.
- Both initial model state hashes matched their respective prior seed-42 initialization hashes. Validation recorded identical pre/post Python, NumPy, PyTorch CPU and CUDA RNG fingerprints at every scheduled step. Thus validation did not advance the stochastic training stream. No unvalidated control run was repeated, so this establishes RNG neutrality rather than an empirical runtime-matched trajectory comparison.
- Reloading the six selected checkpoints reproduced validation loss and overlap metrics within absolute tolerance 3×10⁻⁵; at most 184 pixels differed across any one confusion-matrix cell (out of 1,921,576 labelled validation pixels), consistent with a small number of probabilities near the 0.50 decision boundary. See `checkpoint_reload_audit.json`.
- Existing A1 transforms remain unchanged: independent random horizontal and vertical flip decisions, applied identically to image and mask. The underlying implementation uses paired operations that are equivalent to each axis being flipped with probability 0.5.
- Training logs are crop-window minibatch metrics. Validation/test primary metrics use complete source tiles with unique-pixel aggregation. Ignored label 0 is excluded (`ignore_index=-100`); source labels 1 and 2 map to Non-Forest and Forest respectively.
- The 18 input channels are the frozen ordered features in bands 1–18, with the pinned training-only normalization and input clipping at 10. Unique-pixel class counts by split are in `split_pixel_counts.csv`:

| Split | Tiles | Valid unique pixels | Ignored unique pixels | Nonforest pixels | Forest pixels | Nonforest % | Forest % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 295 | 14291487 | 5041633 | 10282514 | 4008973 | 71.9% | 28.1% |
| val | 37 | 1921576 | 503256 | 1505322 | 416254 | 78.3% | 21.7% |
| test | 37 | 1656677 | 768155 | 1173772 | 482905 | 70.9% | 29.1% |

- Boundary IoU is omitted here because this run used the shared confusion-matrix evaluator with boundary computation disabled; no boundary score is inferred.
- The source split is frozen at 295 train / 37 validation / 37 test tiles. The split manifest is source-tile disjoint, but that alone does not establish geographic independence.

### Reproducibility and artifacts

- [Step-level telemetry](../Ablations/Sampling-Strategy/experiment-A-early-step/experiment_A_step_metrics.csv) — all 10,000 optimizer updates with sparse validation fields attached.
- [Validation checkpoint comparison](../Ablations/Sampling-Strategy/experiment-A-early-step/checkpoint_selection.csv) and [all validation events](../Ablations/Sampling-Strategy/experiment-A-early-step/validation_metrics.csv).
- [Prior W1 checkpoint re-evaluation](../Ablations/Sampling-Strategy/experiment-A-early-step/prior_checkpoint_validation_comparison.csv).
- [Checkpoint reload consistency audit](../Ablations/Sampling-Strategy/experiment-A-early-step/checkpoint_reload_audit.json).
- Per-run resolved configs, commands, run manifests, initialization hashes, training logs, optimizer steps, sampler coordinate hashes, checkpoints, and per-source validation CSVs are under `vanilla-unet-ms-s42/` and `unet-mff-se-ms-s42/`.
- [Test report](18-experiment-a-test-results.md), global metrics CSV, per-tile confusion CSV, and macro tile summary.
- Git branch/commit and dirty-worktree state are recorded in each run manifest. The worktree already contained unrelated local modifications; no unrelated tracked files were changed by this experiment.
