# Hypotheses rejected within the tested scope

These are bounded rejections. Where the evidence only failed to show a gain, the claim rejected is the specific expected outcome on the recorded runs. Small effects, changed recipes and broader population claims remain open.

## F01 Randomized crops alone eliminate memorization

All three random crop budgets retained a roughly 40 pp Forest F1 gap at the late matched update. Randomizing crop origins and reducing the number of crops per sampling cycle was insufficient in this setting. The separate size of the effect attributable to overlap is unmeasured.

Evidence: AFW-861697b7ade67956, AFW-51e3d56e62227883, AFW-6f9a5cb39b91ff76. [Doc 5](../../Docs/5-random-crop-sampling-results.md)

## F02 Lower LR would improve the tested small W0 loss optimum

Both lower rates had worse minimum validation loss and worse Forest IoU than 3e-4 at their selected checkpoints. This rejects a monotonic improvement within the tested three-rate seed-42 screen. It leaves other schedules and rates outside the tested grid open.

Evidence: AFW-deeb6f13c48765e1, AFW-7e75b59dfbe5d2ad, AFW-78f919a74d3892ed. [Doc 9](../../Docs/9-learning-rate-and-weighting-results.md) · [Doc 10](../../Docs/10-first-frozen-unet-recipe.md)

## F03 Stock MFF+SE would deliver a consistent Forest IoU improvement

Two of three matched-seed test contrasts against Vanilla were negative, and the mean was negative. The predicted across-seed improvement did not occur. This does not resolve the sign of a small population-level effect or isolate the MFF block from skip-width and SE-placement changes.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962. [Doc 22](../../Docs/22-leakfree-experiment-b-results.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md) · [Doc 43](../../Docs/43-training-pipeline-audit.md)

## F04 The original deepest MFF output is strongly used at the saved checkpoints

Three direct zero interventions changed at most two of 5,707,718 predictions per original MS checkpoint. The shallow-route control had a large effect. This rejects strong functional dependence on the specific tested output at these checkpoints and threshold.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962. [Doc 43](../../Docs/43-training-pipeline-audit.md)

## F05 The weak deepest MFF output implies no use of deep encoder information

In the paired full-width model, perturbing encoder4 or its contributions to fusion changed predictions through the remaining routes. The selected checkpoint's encoder4 shuffle changed more than 200,000 predictions and lowered Forest IoU. This bounds the inference from mff4 ablation to the measured route.

Evidence: AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Doc 45](../../Docs/45-paired-depth-60-epoch-results.md) · [Doc 47](../../Docs/47-paired-depth-followup-analysis.md)

## F06 Neither model can fit the selected cases

Both fitting runs exceeded the prespecified 0.97 train Forest IoU target with regularization disabled. This rejects inability to fit those eight training tiles under that diagnostic recipe. It does not establish clean labels or global optimization adequacy.

Evidence: AFW-98089777f6cb8f55, AFW-56678848209d1e7e. [Doc 29](../../Docs/29-tiny-data-fitting-diagnostic.md)

## F07 Early stopping alone explains the paired run's selected architecture order

The offline patience-10 replay retains checkpoints 28 (Vanilla) and 13 (full-width MFF+SE), exactly the minimum-loss choices from 60 epochs. Vanilla retained the higher peak observed Forest IoU after the full budget. These two trajectories rule out the proposed selection explanation within this pair.

Evidence: AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Doc 45](../../Docs/45-paired-depth-60-epoch-results.md) · [Doc 47](../../Docs/47-paired-depth-followup-analysis.md)

## F08 Uniform voting or averaging realizes the measured oracle accuracy

On the latest test cohort at the same fixed policies, both rules stayed around 82% accuracy, while the label-assisted selector reached 90–92%. The tested rules do not recover most of the available complementary errors. This is evidence about those fixed rules only.

Evidence: AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 56](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

## F09 All-zero reflectance accounts for most common errors

Only 0.17% of the all-model shared validation errors intersected the measured all-zero physical-band support. The observed coverage contradicts the proposed dominant explanation. Other image quality or annotation mechanisms remain open.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-96611fd5a78299a1, AFW-7cb1500c26cd28c7, AFW-f2b7098ff5f7494a, AFW-1be30fc7a4a6a9c9, AFW-87231692bbbc2ff4, AFW-849121fcdb797f23, AFW-a342093f2182c844. [Doc 40](../../Docs/40-raw-input-validity-definitions.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)
