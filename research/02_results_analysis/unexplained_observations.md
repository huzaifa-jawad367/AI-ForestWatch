# Unexplained observations

Each entry records what is reproducible and which explanation still lacks discriminating evidence.

## U01 Why does mff4 exert so little influence?

The original mff4 ablation is nearly inert, and the paired full-width trajectory remains weak on that specific route. Deeper encoder interventions still matter. Redundant routes, downstream attenuation, weak optimization of a branch or reliance on other scales are plausible interpretations. Existing interventions and the isolated gradient probe do not distinguish their training causes.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe, AFW-cd072c9aa6e5b055. [Doc 43](../../Docs/43-training-pipeline-audit.md) · [Doc 45](../../Docs/45-paired-depth-60-epoch-results.md) · [Doc 47](../../Docs/47-paired-depth-followup-analysis.md)

## U02 Why does the paired model reach good IoU sooner without a higher peak?

The paired MFF+SE run crosses the chosen IoU threshold at 6,510 steps, over 6,000 steps before Vanilla. Vanilla eventually has the higher observed maximum, and the loss-selected rankings differ between Forest IoU and mIoU. Early feature reuse, initialization of new branches and different operating points remain possibilities. One trajectory per model cannot separate stable kinetics from seed-specific dynamics.

Evidence: AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Doc 44](../../Docs/44-paired-depth-60-epoch-protocol.md) · [Doc 45](../../Docs/45-paired-depth-60-epoch-results.md) · [Doc 47](../../Docs/47-paired-depth-followup-analysis.md)

## U03 Why do global and regional threshold effects differ so sharply?

Mean optimized Karak F1 gains over threshold 0.50 are much larger than global gains. Hangu remains weak even when the threshold is optimized locally. Prevalence, class-conditional score separation, geographic appearance and annotation quality could contribute. The region examples and score sweeps bracket the observable phenomenon without identifying a cause.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-96611fd5a78299a1, AFW-7cb1500c26cd28c7, AFW-f2b7098ff5f7494a, AFW-1be30fc7a4a6a9c9, AFW-87231692bbbc2ff4, AFW-849121fcdb797f23, AFW-a342093f2182c844. [Doc 27](../../Docs/27-regional-imagery-and-mask-audit.md) · [Doc 30](../../Docs/30-large-dataset-validation-pr-analysis.md) · [Doc 34](../../Docs/34-mff-se-complete-investigation.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)

## U04 Why do early SegFormer loss minima and later accuracy maxima diverge?

The older tuning suite frequently retained epoch-3 checkpoints. Logged accuracy maxima occurred as late as epoch 40 and were not retained. The latest 60-epoch tuned MS SegFormer moved from epoch 3 (loss) to epoch 50 (accuracy), increasing test accuracy from 80.87% to 81.30% while Forest recall fell from 67.60% to 60.28%. Score calibration, prevalence and class trade-offs explain why the metrics can disagree, but the training mechanism moving the scores is unidentified.

Evidence: AFW-d99a87f4b0b8238c, AFW-a8fea7c2b347fb93, AFW-18af9309d3e62894, AFW-965a948b7f3d312b, AFW-d134101efb02be58, AFW-59ce3010bc3f581c, AFW-d7c7e2f36e30b45f, AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-5b27f21775714704, AFW-125e15fb1ecf35e0, AFW-fab8e3a74428385c, AFW-57d1db9ee613d1e3, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 50](../../Docs/50-segformer-optimization-results.md) · [Doc 52](../../Docs/52-validation-accuracy-checkpoint-audit.md) · [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md)

## U05 Why do shared errors survive multiple model classes?

The nine original MS checkpoints shared 594,847 errors. The all-available intersection remains 371,688 on the same labelled validation support. Greater model count mechanically reduces the intersection. Border ambiguity and common cues are possibilities, but all-zero inputs cover only a small fraction and shared errors cannot certify annotation issues.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-96611fd5a78299a1, AFW-7cb1500c26cd28c7, AFW-f2b7098ff5f7494a, AFW-1be30fc7a4a6a9c9, AFW-87231692bbbc2ff4, AFW-849121fcdb797f23, AFW-a342093f2182c844. [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md) · [Doc 43](../../Docs/43-training-pipeline-audit.md)

## U06 Why does changing evaluation geometry move metrics in different directions?

On the same 117 large test sources, the original dense-trained checkpoint had accuracy 78.95% under stride-8 crop pooling and 80.12% under four quadrants. Random-16 had 79.54% and 80.68%. Different context at crop positions and repeated central-pixel weighting both change the result. The comparisons do not isolate weighting from prediction differences.

Evidence: AFW-5477d53a2e6165fa, AFW-861697b7ade67956. [Doc 7](../../Docs/7-sampling-test-and-model69-comparison.md)
