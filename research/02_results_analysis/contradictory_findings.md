# Contradictory findings

Each entry describes a reversal or tension and identifies what changed between the observations.

## C01 A sampler can win checkpoint selection and lose the late comparison

Random-16 led Random-32 and Random-8 at their minimum-loss checkpoints (38.23%, 35.70%, 35.47% Forest IoU). At 108,560 matched updates Random-16 instead had the lowest validation Forest IoU (31.24% versus 32.28% and 32.87%). Timing and selection rule matter. Random-8 was interrupted and its own selected checkpoint occurred at a later budget.

Evidence: AFW-861697b7ade67956, AFW-51e3d56e62227883, AFW-6f9a5cb39b91ff76. [Doc 5](../../Docs/5-random-crop-sampling-results.md)

## C02 Small-data MFF+SE disadvantage depends on checkpoint and threshold

Stock MFF+SE seed 42 had Forest F1 50.72% at threshold 0.50 versus Vanilla 57.91%. A retrospectively selected 0.40 threshold yielded 58.55% for MFF+SE. Its logged peak Forest IoU was 40.52%, near Vanilla’s loss-selected 40.75%. Each optimized value reuses validation and does not predict a held-out gain.

Evidence: AFW-8e75a6bb8533cd13, AFW-c99a5f320f9bf3c8, AFW-8ab4f0bd6019c6db, AFW-6726b15dd75d42e2, AFW-d8b1d172fbb9c05b, AFW-987877c15cfa7fc7. [Doc 13](../../Docs/13-small-dataset-architecture-results.md) · [Doc 14](../../Docs/14-small-dataset-architecture-comparison-snapshot.md) · [Doc 16](../../Docs/16-first-five-diagnostics-and-pr-curves.md)

## C03 Original MFF+SE reverses between seeds

In the original large test matrix, paired Forest IoU deltas were approximately −1.42, +0.42 and −1.15 pp in seeds 42, 123 and 2024. Validation showed the same direction pattern for MFF+SE. The same split and stopped recipes support a seed-dependent contrast. There are only three seeds.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962. [Doc 22](../../Docs/22-leakfree-experiment-b-results.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)

## C04 Dropout improvement on train did not carry to validation

Dropout 0.2 versus 0.6 increased evaluation-mode train Forest IoU from 53.30% to 54.34% and lowered selected validation loss from 0.1014 to 0.1008. Validation Forest IoU dropped from 54.29% to 53.86% and recall from 75.04% to 74.40%. Recorded differences can follow increased fit and a shifted probability operating point. This is a single configuration pair.

Evidence: AFW-81d0f4bbefe289cf, AFW-185a4d03f186c2ba. [Doc 25](../../Docs/25-dropout-followup-results.md) · [Doc 43](../../Docs/43-training-pipeline-audit.md)

## C05 Accuracy and Forest IoU favor different checkpoints on the same sources

On the latest MS MFF+SE trajectory, the maximum-validation-accuracy checkpoint had the highest individual test accuracy (81.78%) while its test Forest IoU was 49.67%. Vanilla MS at its minimum-loss checkpoint had 80.98% test accuracy and 53.40% Forest IoU. The within-run criterion effect and the between-architecture comparison answer separate questions. Similar trade-offs appear in probability averaging across the two checkpoint groups.

Evidence: AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md) · [Doc 56](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

## C06 The RGB-preserving MS projection improves overlap while recall falls

Within the MS optimizer-transfer pair, RGB-preserving initialization increased descriptive test Forest IoU from 50.34% to 51.05% and accuracy from 80.53% to 81.09%, while Forest recall slipped from 68.02% to 67.95%. Against MS reference recall fell more (70.07% to 67.95%), but that comparison also changes optimizer settings. Both comparisons use the same test support and own minimum-loss checkpoints.

Evidence: AFW-d7c7e2f36e30b45f, AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3. [Doc 48](../../Docs/48-segformer-optimization-plan.md) · [Doc 50](../../Docs/50-segformer-optimization-results.md) · [Doc 51](../../Docs/51-segformer-frozen-test-comparison.md)

## C07 Similar architecture labels refer to different experiments

The earlier stock MFF+SE comparison uses 64-channel compressed fused outputs and encoder/decoder SE. The later paired full-width comparison restores native skip widths and uses encoder-only SE. The latest full retraining changes the pairing and recipe again. A higher accuracy in one arm cannot retrospectively reverse a Forest IoU result on a different run, split or checkpoint policy.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 22](../../Docs/22-leakfree-experiment-b-results.md) · [Doc 43](../../Docs/43-training-pipeline-audit.md) · [Doc 44](../../Docs/44-paired-depth-60-epoch-protocol.md) · [Doc 54](../../Docs/54-eight-model-latest-retraining-plan.md) · [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md)
