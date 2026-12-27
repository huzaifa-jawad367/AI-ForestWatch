# Performance analysis

## Reading the tables

Scores are percentages unless marked as loss or steps. Differences are in percentage points (pp) against the listed baseline. Mean ± sample SD describes the recorded seed variation. The cohorts differ in training and evaluation protocol, so they do not form a common leaderboard. Run IDs identify the training run and the adjacent source references identify checkpoint and evaluation policy.

## Small dataset LR and weighting

Dense stride-8 validation, 2,360 updates for every selected row. W0 and W1 used their own objective for checkpoint selection. The loss column uses the common unweighted calculation.

| ID | Trial | Common loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU | Δ Forest IoU vs W0 3e-4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AFW-7e75b59dfbe5d2ad | lr-3e-4 | 0.097919 | 56.23 | 52.91 | 54.52 | 37.47 | 58.31 | +0.00 |
| AFW-8e75a6bb8533cd13 | weighting-W1 | 0.102763 | 50.38 | 68.07 | 57.91 | 40.75 | 58.25 | +3.28 |
| AFW-deeb6f13c48765e1 | lr-1e-4 | 0.099203 | 63.77 | 38.38 | 47.92 | 31.51 | 56.23 | -5.97 |
| AFW-78f919a74d3892ed | lr-5e-5 | 0.101777 | 67.90 | 32.50 | 43.96 | 28.17 | 54.75 | -9.30 |

Evidence: AFW-deeb6f13c48765e1, AFW-7e75b59dfbe5d2ad, AFW-78f919a74d3892ed, AFW-8e75a6bb8533cd13. [Doc 9](../../Docs/9-learning-rate-and-weighting-results.md) · [Doc 10](../../Docs/10-first-frozen-unet-recipe.md)

## Small dataset sampling

Minimum-loss checkpoints occur at different budgets. The late matched-budget snapshot at step 108,560 is the appropriate comparison for persistence of the gap.

| ID | Sampler | Selected epoch | Total updates | Forest IoU | Forest F1 |
| --- | --- | --- | --- | --- | --- |
| AFW-861697b7ade67956 | random-16 | 1 | 120360 | 38.23 | 55.32 |
| AFW-51e3d56e62227883 | random-32 | 1 | 120360 | 35.70 | 52.62 |
| AFW-6f9a5cb39b91ff76 | random-8 | 4 | 108560 | 35.47 | 52.37 |

| Sampler | Train F1 at 108,560 | Val F1 at 108,560 | Gap (pp) |
| --- | --- | --- | --- |
| Random-32 | 88.76 | 48.81 | 39.95 |
| Random-16 | 88.92 | 47.61 | 41.31 |
| Random-8 | 89.00 | 49.47 | 39.53 |

Evidence: AFW-861697b7ade67956, AFW-51e3d56e62227883, AFW-6f9a5cb39b91ff76. [Doc 5](../../Docs/5-random-crop-sampling-results.md)

## Experiment A early checkpoint timing

Both Random-16 runs reached 5,000 updates. Validation and descriptive test each covered 37 source tiles with unique-pixel quadrants. Validation policies were fixed before test inference.

| ID | Run | Validation policy | Step | Val Forest IoU | Val mIoU | Test Forest IoU | Test mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AFW-de247837786e07de | unet-mff-se-ms-s42 | Loss | 1250 | 39.60 | 59.05 | 53.69 | 64.85 |
| AFW-de247837786e07de | unet-mff-se-ms-s42 | Forest IoU | 4000 | 42.53 | 60.81 | 56.17 | 65.99 |
| AFW-de247837786e07de | unet-mff-se-ms-s42 | mIoU | 4000 | 42.53 | 60.81 | 56.17 | 65.99 |
| AFW-9522d7335b363cdb | vanilla-unet-ms-s42 | Loss | 2000 | 42.36 | 60.53 | 55.53 | 65.74 |
| AFW-9522d7335b363cdb | vanilla-unet-ms-s42 | Forest IoU | 2360 | 43.71 | 59.84 | 54.31 | 63.89 |
| AFW-9522d7335b363cdb | vanilla-unet-ms-s42 | mIoU | 5000 | 42.28 | 60.69 | 55.88 | 66.59 |

Evidence: AFW-de247837786e07de, AFW-9522d7335b363cdb. [Doc 17](../../Docs/17-experiment-a-early-step-validation.md) · [Doc 18](../../Docs/18-experiment-a-test-results.md)

## Experiment B corrected split, original MS matrix

Same 117 test sources, four quadrants, threshold 0.50, minimum validation loss. Reported comparisons are between the complete recipes with architecture-dependent stopping.

| ID | Model | Seed | Updates | Accuracy | Forest R | Forest IoU | mIoU | Δ IoU vs same-seed Vanilla |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AFW-01ad0125d35a62ae | UNetMFFSE | 123 | 11160 | 80.84 | 73.89 | 52.81 | 64.21 | +0.42 |
| AFW-1f40370ef0c8310d | UNetMFFSE | 2024 | 9300 | 81.13 | 69.56 | 51.69 | 64.02 | -1.15 |
| AFW-81d0f4bbefe289cf | UNetMFFSE | 42 | 8370 | 81.10 | 69.65 | 51.68 | 64.00 | -1.42 |
| AFW-77e6a21f27c9e457 | UNetSE | 123 | 12090 | 80.75 | 72.53 | 52.23 | 63.92 | -0.17 |
| AFW-b5f316520f817453 | UNetSE | 2024 | 11160 | 80.84 | 72.60 | 52.37 | 64.04 | -0.47 |
| AFW-7159c2b6c44fbe0b | UNetSE | 42 | 10695 | 80.58 | 72.49 | 52.00 | 63.70 | -1.10 |
| AFW-d44a2d52bb09c6bb | UNet | 123 | 19530 | 81.43 | 70.41 | 52.40 | 64.53 | +0.00 |
| AFW-f063e736aa0a4933 | UNet | 2024 | 18135 | 81.28 | 72.26 | 52.84 | 64.58 | +0.00 |
| AFW-3c85f7e896e89962 | UNet | 42 | 15810 | 80.97 | 74.23 | 53.10 | 64.42 | +0.00 |

| Architecture | Accuracy | Forest IoU | mIoU | Paired Δ IoU (pp) |
| --- | --- | --- | --- | --- |
| UNet | 81.23 ± 0.24 | 52.78 ± 0.35 | 64.51 ± 0.08 | 0.00 ± 0.00 |
| UNetSE | 80.72 ± 0.13 | 52.20 ± 0.19 | 63.89 ± 0.17 | -0.58 ± 0.48 |
| UNetMFFSE | 81.02 ± 0.16 | 52.06 ± 0.65 | 64.08 ± 0.12 | -0.72 ± 0.99 |

![Same-source test Forest IoU by seed](experiment_b_seed_comparison.png)

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962. [Doc 22](../../Docs/22-leakfree-experiment-b-results.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)

## Paired 60-epoch validation

Same data stream, compatible shared initialization and 27,900 updates each. Peak and loss-selected values are distinct summaries.

| ID | Run | Min-loss step | IoU there | mIoU there | Observed peak IoU | Peak step | Δ IoU at min loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AFW-a95560debbaf7889 | full-mff-encse-s42 | 6045 | 54.00 | 66.67 | 54.74 | 6510 | -0.41 |
| AFW-3e2a2cfce6b8b7fe | vanilla-s42 | 13020 | 54.41 | 66.25 | 54.93 | 12555 | +0.00 |

![Validation Forest IoU at matched updates](paired_architecture_trajectories.png)

Evidence: AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Doc 44](../../Docs/44-paired-depth-60-epoch-protocol.md) · [Doc 45](../../Docs/45-paired-depth-60-epoch-results.md) · [Doc 47](../../Docs/47-paired-depth-followup-analysis.md)

## SegFormer optimization

Descriptive test results at common-validation-loss-selected checkpoints. Deltas use same-modality reference scores. Search trials were adaptive and often changed several settings relative to the reference. RGB reference reached 60 epochs, retaining its epoch-3 checkpoint. Other rows are 20-epoch screens.

| ID | Trial | Trained epochs | Selected epoch | Accuracy | Forest P | Forest R | Forest IoU | mIoU | Δ IoU vs modality ref |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AFW-d99a87f4b0b8238c | rgb-head10 | 20.0 | 3.0 | 80.24 | 66.27 | 65.02 | 48.85 | 62.25 | -1.07 |
| AFW-a8fea7c2b347fb93 | rgb-head3 | 20.0 | 3.0 | 80.30 | 65.76 | 66.98 | 49.66 | 62.60 | -0.26 |
| AFW-18af9309d3e62894 | rgb-lr1e4 | 20.0 | 3.0 | 80.10 | 65.27 | 67.17 | 49.49 | 62.38 | -0.44 |
| AFW-965a948b7f3d312b | rgb-lr2e5 | 20.0 | 3.0 | 80.16 | 65.09 | 68.27 | 49.97 | 62.62 | +0.05 |
| AFW-d134101efb02be58 | rgb-no-decay-norm | 20.0 | 3.0 | 79.10 | 61.75 | 73.53 | 50.52 | 61.97 | +0.59 |
| AFW-59ce3010bc3f581c | rgb-reference | 60.0 | 3.0 | 80.02 | 64.69 | 68.63 | 49.93 | 62.49 | +0.00 |
| AFW-d7c7e2f36e30b45f | ms-reference | 20.0 | 3.0 | 80.25 | 64.76 | 70.07 | 50.73 | 62.97 | +0.00 |
| AFW-aedf8a92e9bcc526 | ms-rgb-preserve | 20.0 | 3.0 | 81.09 | 67.24 | 67.95 | 51.05 | 63.75 | +0.32 |
| AFW-6e5c6e162575dff3 | ms-transfer | 20.0 | 7.0 | 80.53 | 65.96 | 68.02 | 50.34 | 63.04 | -0.38 |
| AFW-5b27f21775714704 | refine-ce | 20.0 | 1.0 | 78.53 | 61.73 | 68.47 | 48.06 | 60.63 | -1.86 |
| AFW-125e15fb1ecf35e0 | refine-clip1 | 20.0 | 3.0 | 79.74 | 63.83 | 69.64 | 49.94 | 62.27 | +0.01 |
| AFW-fab8e3a74428385c | refine-imagenet | 20.0 | 3.0 | 79.88 | 63.80 | 70.87 | 50.55 | 62.61 | +0.62 |
| AFW-57d1db9ee613d1e3 | refine-wd1e3 | 20.0 | 3.0 | 80.28 | 65.57 | 67.48 | 49.83 | 62.65 | -0.10 |

Evidence: AFW-d99a87f4b0b8238c, AFW-a8fea7c2b347fb93, AFW-18af9309d3e62894, AFW-965a948b7f3d312b, AFW-d134101efb02be58, AFW-59ce3010bc3f581c, AFW-d7c7e2f36e30b45f, AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-5b27f21775714704, AFW-125e15fb1ecf35e0, AFW-fab8e3a74428385c, AFW-57d1db9ee613d1e3. [Doc 48](../../Docs/48-segformer-optimization-plan.md) · [Doc 50](../../Docs/50-segformer-optimization-results.md) · [Doc 51](../../Docs/51-segformer-frozen-test-comparison.md) · [Doc 52](../../Docs/52-validation-accuracy-checkpoint-audit.md)

## Latest eight runs on the same test population

Each comparison within a row uses weights from the same full-run trajectory. Across architectures, SegFormer and UNet use different recipes.

| ID | Run | Loss epoch | Acc. | Forest R | Forest IoU | Acc. epoch | Acc. | Forest R | Forest IoU | Δ Acc. | Δ IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AFW-631767e8af9ec181 | segformer-b3-ms-s42 | 3.0 | 80.87 | 67.60 | 50.63 | 50.0 | 81.30 | 60.28 | 48.33 | +0.43 | -2.30 |
| AFW-ddbb0a8f2873c16d | segformer-b3-rgb-s42 | 3.0 | 79.95 | 68.89 | 49.92 | 18.0 | 81.19 | 60.38 | 48.23 | +1.25 | -1.69 |
| AFW-a9174676d2b56642 | unet-mff-se-ms-s42 | 13.0 | 81.51 | 69.32 | 52.12 | 31.0 | 81.78 | 61.96 | 49.67 | +0.27 | -2.44 |
| AFW-93e66787b7d94cb6 | unet-mff-se-rgb-s42 | 31.0 | 80.34 | 69.63 | 50.69 | 42.0 | 80.69 | 69.42 | 51.06 | +0.35 | +0.37 |
| AFW-2efbdf80e00587e6 | unet-ms-s42 | 28.0 | 80.98 | 75.08 | 53.40 | 15.0 | 81.50 | 64.12 | 50.14 | +0.51 | -3.26 |
| AFW-e66a14cb51de06bf | unet-rgb-s42 | 39.0 | 80.19 | 73.17 | 51.74 | 16.0 | 80.70 | 58.87 | 46.96 | +0.51 | -4.78 |
| AFW-7de44853671109de | unet-se-ms-s42 | 13.0 | 80.94 | 72.43 | 52.45 | 36.0 | 81.36 | 69.32 | 51.90 | +0.42 | -0.55 |
| AFW-94ad6412bc964580 | unet-se-rgb-s42 | 39.0 | 80.89 | 70.08 | 51.56 | 37.0 | 81.35 | 66.28 | 50.77 | +0.46 | -0.79 |

![Test metric changes after switching validation checkpoint criterion](checkpoint_policy_tradeoff.png)

Evidence: AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 54](../../Docs/54-eight-model-latest-retraining-plan.md) · [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md)

## Latest oracle and inference-time combinations

Rows use the same eight registered runs. Compare each policy within its own split. Oracle rows use true labels.

| Split | Checkpoint policy | Rule | Accuracy | Forest R | Forest IoU | mIoU |
| --- | --- | --- | --- | --- | --- | --- |
| val | best_val_loss | oracle_perfect_selector | 90.78 | 85.88 | 71.08 | 79.58 |
| val | best_val_loss | majority_vote_ties_nonforest | 83.88 | 74.03 | 54.77 | 67.37 |
| val | best_val_loss | mean_probability_0p5 | 83.71 | 75.07 | 54.86 | 67.27 |
| val | best_val_accuracy | oracle_perfect_selector | 92.81 | 84.26 | 75.55 | 83.15 |
| val | best_val_accuracy | majority_vote_ties_nonforest | 84.74 | 67.82 | 53.97 | 67.69 |
| val | best_val_accuracy | mean_probability_0p5 | 84.87 | 69.21 | 54.68 | 68.09 |
| test | best_val_loss | oracle_perfect_selector | 90.32 | 84.95 | 71.82 | 79.49 |
| test | best_val_loss | majority_vote_ties_nonforest | 81.76 | 69.46 | 52.50 | 64.83 |
| test | best_val_loss | mean_probability_0p5 | 81.65 | 70.85 | 52.84 | 64.87 |
| test | best_val_accuracy | oracle_perfect_selector | 92.03 | 82.43 | 75.00 | 82.26 |
| test | best_val_accuracy | majority_vote_ties_nonforest | 82.37 | 62.66 | 50.78 | 64.62 |
| test | best_val_accuracy | mean_probability_0p5 | 82.51 | 64.32 | 51.63 | 65.06 |

Evidence: AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 56](../../Docs/56-eight-model-oracle-and-regional-analysis.md)
