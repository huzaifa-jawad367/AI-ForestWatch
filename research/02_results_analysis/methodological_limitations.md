# Methodological limitations

Use the constraints below when deciding which evidence is admissible for the Result Debate.

## M01 Dataset membership and leakage

Keep original 369-source train/validation/test (295/37/37), superseded large 929/116/117, and corrected large 929/116/117 separately keyed by manifest. Larger-trained models were exposed to seven exact old test source contents during training. Of the remaining old test contents, 13 map to large validation and 17 to large test. The corrected split establishes source disjointness and a duplicate-screen result, with geographic and temporal independence unresolved. Model69 has unknown training exposure and historical preprocessing, so treat it as descriptive.

Evidence: AFW-5477d53a2e6165fa, AFW-52da415847f52307, AFW-3c85f7e896e89962, AFW-b5e8d7dfa8ae66bc. [Doc 7](../../Docs/7-sampling-test-and-model69-comparison.md) · [Doc 19](../../Docs/19-superseded-experiment-b-preflight.md) · [Doc 20](../../Docs/20-superseded-experiment-b-wrong-split.md) · [Doc 21](../../Docs/21-leakfree-experiment-b-preflight.md) · [Doc 38](../../Docs/38-model69-training-provenance.md) · [Doc 41](../../Docs/41-small-large-membership-and-provenance.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)

## M02 Evaluation geometry and class coverage

Historical stride-8 aggregate counts overlapping crop pixels repeatedly and excludes the last tile edges under its origin convention. Four quadrants count every valid source pixel once. A stitched sliding-window prediction would be a third estimand unless its method reproduces historical pooling. Random-16 is a training sampler. Future paper matching requires source verification of stride, edge handling, aggregation and normalization.

Evidence: AFW-5477d53a2e6165fa, AFW-861697b7ade67956, AFW-7e75b59dfbe5d2ad, AFW-8e75a6bb8533cd13, AFW-3c85f7e896e89962, AFW-2efbdf80e00587e6, AFW-395cf3b1b82f5cbe. [Doc 7](../../Docs/7-sampling-test-and-model69-comparison.md) · [Doc 11](../../Docs/11-learning-rate-and-weighting-test-results.md) · [Doc 21](../../Docs/21-leakfree-experiment-b-preflight.md) · [Doc 54](../../Docs/54-eight-model-latest-retraining-plan.md) · [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md) · [Doc 56](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

## M03 Matched seed does not ensure matched minibatches or initialization

Original model variants consumed RNG differently and used different skip widths and SE placements. Stopping additionally changed update counts. The later paired runs align compatible state tensors and batch streams, but architecture-specific tensors and gradient trajectories differ. Latest two SegFormer recipes retain explicit modality-specific clipping, so avoid pure channel-causality claims for that pair.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 43](../../Docs/43-training-pipeline-audit.md) · [Doc 44](../../Docs/44-paired-depth-60-epoch-protocol.md) · [Doc 54](../../Docs/54-eight-model-latest-retraining-plan.md)

## M04 Checkpoint selection and threshold reuse

Minimum focal loss, maximum validation accuracy, and maximum Forest IoU select different decision functions. Use observed maxima as logs unless saved checkpoint provenance exists. Older SegFormer accuracy maxima lacked weights. Validation threshold sweeps are retrospective. Fixed-policy test comparisons are descriptive, and selecting models or checkpoint policies using these reported test scores would consume the test as a selection set.

Evidence: AFW-de247837786e07de, AFW-9522d7335b363cdb, AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-d99a87f4b0b8238c, AFW-a8fea7c2b347fb93, AFW-18af9309d3e62894, AFW-965a948b7f3d312b, AFW-d134101efb02be58, AFW-59ce3010bc3f581c, AFW-d7c7e2f36e30b45f, AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-5b27f21775714704, AFW-125e15fb1ecf35e0, AFW-fab8e3a74428385c, AFW-57d1db9ee613d1e3, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 16](../../Docs/16-first-five-diagnostics-and-pr-curves.md) · [Doc 17](../../Docs/17-experiment-a-early-step-validation.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md) · [Doc 52](../../Docs/52-validation-accuracy-checkpoint-audit.md) · [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md) · [Doc 56](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

## M05 Seed and source uncertainty

Three seeds support a descriptive repeatability check. The unified source-tile bootstrap resamples paired sources, whereas a prefix-cluster sensitivity groups by names and does not establish independent geographic blocks. Millions of correlated pixels, overlapping crops, multiple checkpoints and predictions from related seeds provide no corresponding number of independent observations. Single-seed contrasts and adaptive screens lack confirmation.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe, AFW-d99a87f4b0b8238c, AFW-a8fea7c2b347fb93, AFW-18af9309d3e62894, AFW-965a948b7f3d312b, AFW-d134101efb02be58, AFW-59ce3010bc3f581c, AFW-d7c7e2f36e30b45f, AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-5b27f21775714704, AFW-125e15fb1ecf35e0, AFW-fab8e3a74428385c, AFW-57d1db9ee613d1e3, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 22](../../Docs/22-leakfree-experiment-b-results.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md) · [Doc 45](../../Docs/45-paired-depth-60-epoch-results.md) · [Doc 50](../../Docs/50-segformer-optimization-results.md) · [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md)

## M06 Training and validation metrics are measured in different modes

The small dense trajectory compares online scores with validation. On the corrected large dataset the matching evaluation-mode train/validation Forest F1 gaps for seed-42 Vanilla, SE and MFF+SE were +0.304, −0.456 and −0.839 pp. Smaller measured gaps at selected checkpoints do not prove the larger dataset independently solved overfitting. Selection policy, distribution, sampler and evaluator changed alongside dataset size.

Evidence: AFW-5477d53a2e6165fa, AFW-861697b7ade67956, AFW-81d0f4bbefe289cf, AFW-7159c2b6c44fbe0b, AFW-3c85f7e896e89962. [Doc 2](../../Docs/2-original-small-dataset-memorization.md) · [Doc 5](../../Docs/5-random-crop-sampling-results.md) · [Doc 22](../../Docs/22-leakfree-experiment-b-results.md) · [Doc 23](../../Docs/23-large-dataset-architecture-diagnostics.md) · [Doc 43](../../Docs/43-training-pipeline-audit.md)

## M07 Missing evidence and incomplete schedules

Keep startup-only attempts and planned configurations outside performance summaries. The older SegFormer reference logged 60 epochs and failed its final scheduler assertion. The MS trial finished its screen without promotion. Some older precision attempts logged nonfinite loss, missing terminal evidence or interrupted execution. Treat only specific documented finite checkpoints and statuses as recovered. [FP16 failure report](../../saved/precision_benchmarks/campaigns/amp_bigdata_full60_fp16_20260828_103959/RESULTS.md)

Evidence: AFW-d99a87f4b0b8238c, AFW-a8fea7c2b347fb93, AFW-18af9309d3e62894, AFW-965a948b7f3d312b, AFW-d134101efb02be58, AFW-59ce3010bc3f581c, AFW-d7c7e2f36e30b45f, AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-39720138c1909985, AFW-1f50a9fbdffa104f, AFW-037eb6c5f899a5a1, AFW-950d1ab943e2007e, AFW-fc6d3d8f5fe6da5f, AFW-d4f4f63fff86c3cf, AFW-5388a3893205900c. [Doc 48](../../Docs/48-segformer-optimization-plan.md) · [Doc 49](../../Docs/49-segformer-optimization-runbook.md) · [Doc 50](../../Docs/50-segformer-optimization-results.md) · [Doc 52](../../Docs/52-validation-accuracy-checkpoint-audit.md)
