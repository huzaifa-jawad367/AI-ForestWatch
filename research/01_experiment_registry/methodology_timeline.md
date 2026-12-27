# Methodology timeline

This is a record of documented protocol changes and comparability boundaries. Dates and run order follow the source records. A dataset version, training split, evaluation population, evaluation geometry, metric aggregation, and checkpoint policy must all be identified before comparing results.

| Period and phase | Dataset, split, and preprocessing | Training and checkpoint changes | Evaluation |
| --- | --- | --- | --- |
| July–September 2026, saved legacy attempts | Original and larger dataset roots both appear. Split identity is taken from saved configs or left unverified. Historical Model69 has unknown training exposure. | Architecture/seed runs and precision pilots predate the frozen recipes. FP32, FP16 and BF16 attempts remain separately indexed. Corrected runs introduced normalized inputs and unknown masking. | Legacy metric and masking behavior varies. Re-evaluation of a historical checkpoint under a newer evaluator does not change its training provenance. |
| October 3, original memorization run | Original 369-source collection. Frozen 295 train, 37 validation and 37 test. | 18-channel Vanilla UNet, fixed dense stride 8, 128 crops, batch 32, 2,360 updates per epoch. | Dense crop pooling. Saved curves show divergence of training and validation. |
| October 4–7, sampling ablations | Keep the same small manifest and fitted normalization. | Compare dense baseline and fresh Random-32/16/8. Matched reporting intervals count 2,360 updates, independent of sampling-cycle length. The run families have distinct patience and interruption histories. | Retain historical evaluation during training. Later compare both fixed stride-8 pooling and four-quadrant inference using identified test sets. |
| October 8–9, LR and weighting | Frozen small split. W1 frequencies estimated on unique valid training source pixels. | AdamW LR screen at 3e-4, 1e-4, 5e-5. W0 equal weights and W1 square-root inverse frequency, gamma 2. Freeze LR 3e-4 and W1 after validation selection. | Score tables include small stride 8 and both stride 8 and four quadrants on the 117-source larger test. Objective-specific weighted loss values require qualification. |
| October 11–12, small architecture and Experiment A | Still the original frozen small split. | Small architecture matrix retains dense training. Experiment A switches to Random-16, with planned observations inside the first original 2,360-update interval and separate checkpoint policies. | Experiment A validation and held-out test cover four disjoint quadrants per source. Logs retain earlier dense metrics under their own protocols. |
| October 12, superseded Experiment B | Larger 1,162-source inventory. Used `temp_split_seed42`, source counts 929/116/117 and manifest prefix `0576c10d`. | Vanilla and partial SE plus smoke jobs trained under a split other than the requested one. | Superseded and excluded from corrected Experiment B. Source disjointness within one manifest does not make it interchangeable with another split. |
| October 12–17, corrected Experiment B | Same large inventory, explicitly prescribed `temp_split_seed42_leakfree`, derived manifest prefix `3d38ae25`, normalization prefix `e748073f`. Membership is pinned to the rebalanced source split. | Random-16, A1 paired flips, batch 32, FP32, corrected W1 focal, UNet AdamW 3e-4, cosine schedule. Reporting intervals are 465 updates. Patience 10 and 60-epoch maximum. | Complete-tile evaluation at 0.5, 116 validation / 117 test. Four 128×128 quadrants cover each 256×256 source once, with unknown labels excluded. |
| October 17–18, diagnostics and architecture pilots | Large corrected split except eight-source tiny-fit diagnostic, which uses training sources exclusively. | Dropout, compact/full-width MFF, SE placement, residual/identity, D4 and paired spectral perturbations have run-specific configs. The tiny fit turns off augmentation, dropout and weight decay. | Evaluation-mode train measurements, alternate validation checkpoint policies, grouped PR curves and shared-error evidence. Tiny-fit scores are in-sample. |
| October 18, RGB and SegFormer extension | Large corrected split. RGB order [4,3,2], MS channels 1–18. | UNet recipe retained. SegFormer uses ImageNet MiT-B3 encoder, fresh decoder, AdamW 6e-5, WD .01, warmup/poly. MS input projection differs from RGB. | Common complete-tile evaluation. The matrix was interrupted for the audit. |
| October 18–20, leakage and pipeline audits | Exact first-11-band and mask matching found 7 old small-test sources in large train, 13 in large validation and 17 in large test. All 295 old train and 37 old validation sources occur in large train. This supersedes 28/5/4. | Reproduce retained checkpoints, inspect branch sensitivity and audit pairing/initialization. | Large-trained models on old small test have confirmed training exposure. The four-quadrant and dense stride-8 cross-collection evaluations are descriptive. Model69 exposure is unknown. |
| October 20–21, paired full training | Large corrected split, fixed normalization and matched crop/order/flip stream. | Copy compatible initialization, full-width MFF and encoder-only SE, 60 intervals of 465 updates with no early stopping. Later isolate SE and MFF with separate jobs. | Validation and branch diagnostics at matched updates. The follow-up SE was paused at epoch 16 and the MFF-only job remained pending. |
| October 21–25, SegFormer search | Large corrected split. Fitted normalization except the explicit ImageNet candidate. | Twenty-epoch screens within a 27,900-step scheduler horizon. Differential encoder/head LR, parameter-group decay, CE, clipping and MS projection tests. Common W1 validation loss retained for checkpoint choice. RGB reference reached 60 epochs before scheduler assertion failure. | Fixed validation-selected test evaluation. Maximum validation accuracy was logged without saving those checkpoint weights. |
| November 7–8, eight-model retraining and oracle | Same corrected large split and paired Random-16/A1 training stream. | All eight RGB/MS models ran 60 epochs. Preserved minimum validation loss and maximum validation accuracy checkpoints as distinct policies. | Four nonoverlapping quadrants per source. Compare individuals, majority vote, uniform probabilities and label-assisted oracle separately for each policy. The oracle uses labels at every pixel. |

## Leakage boundary

The corrected Experiment B split was verified for disjoint source membership and exact-content overlap checks. The records do not establish geographic blocks, shifted partial overlap, tile adjacency, or independence across acquisition dates. Treat the name `leakfree` as the artifact name and report the verified scope of the checks. The confirmed leakage in the old small test concerns models trained on the larger split. It does not establish the original small split leaked within its own population.

## Geometry and metric boundary

- Historical stride-8 reports pool overlapping 128×128 crop pixels. Origins 0 through 120 exclude endpoint 128 for 256×256 tiles. Overlapping interior pixels receive repeated weight.
- Four quadrants use origins 0 and 128 on both axes. Pooled confusion counts include each valid source pixel once. This is a different population weighting and context pattern from dense stride-8 crop pooling.
- Random-16 determines training coordinates and exposures. It does not specify inference sampling. Accuracy, Forest overlap metrics, boundary metrics, and macro tile or regional summaries require their recorded aggregation.
- Sliding-window evaluation for comparison with the earlier paper is a requested future protocol. Exact paper window geometry, overlap or stitching, edge handling, and metric aggregation remain to be verified. This phase records the distinction and performs no new evaluation.

## Sources

- [Historical baseline and curves](../../Docs/2-original-small-dataset-memorization.md)
- [Sampling test geometry](../../Docs/7-sampling-test-and-model69-comparison.md)
- [Weighting test results](../../Docs/11-learning-rate-and-weighting-test-results.md)
- [Early-step validation](../../Docs/17-experiment-a-early-step-validation.md)
- [Superseded Experiment B preflight](../../Docs/19-superseded-experiment-b-preflight.md)
- [Wrong-split exclusion](../../Docs/20-superseded-experiment-b-wrong-split.md)
- [Corrected Experiment B split](../../Docs/21-leakfree-experiment-b-preflight.md)
- [Content-based membership and exposure](../../Docs/41-small-large-membership-and-provenance.md)
- [Pipeline audit](../../Docs/43-training-pipeline-audit.md)
- [SegFormer optimization](../../Docs/50-segformer-optimization-results.md)
- [Eight-model retraining](../../Docs/55-eight-model-latest-retraining-results.md)
- [Oracle and regional analysis](../../Docs/56-eight-model-oracle-and-regional-analysis.md)
