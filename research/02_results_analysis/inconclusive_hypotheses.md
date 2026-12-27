# Inconclusive and untested hypotheses

These questions record limits of existing hypotheses. They are inputs to a later debate. No new experimental proposal or decision is made here.

## I01 Changing feature fusion can give a useful and reproducible gain

Compact to full-width encoder-SE improved validation Forest IoU from 54.21% to 54.54% in the earlier iteration. The full-width factorial showed a small positive interaction on the seed-42 values, while all reported modified Forest IoUs were below the reused Vanilla reference. Residual, identity and augmentation trials lacked replicated benefits. The later stronger paired factorial was paused with SE-only at 16 epochs and MFF-only pending. The older and newer factorials have distinct initialization and budget controls.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-a9ed93cbb16842eb, AFW-339f4a1fe3a86a0e, AFW-0daaeee35abc4ff0, AFW-e174ae0e0ea74df7, AFW-99ad7def2932a7e5, AFW-666f0130d5d64d48, AFW-2473babe5cfb3461, AFW-2c889e77f9604738, AFW-3d7abf5e86cd42f0, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe, AFW-cd072c9aa6e5b055. [Doc 31](../../Docs/31-mff-se-iteration-decision-log.md) · [Doc 34](../../Docs/34-mff-se-complete-investigation.md) · [Doc 44](../../Docs/44-paired-depth-60-epoch-protocol.md) · [Doc 47](../../Docs/47-paired-depth-followup-analysis.md)

## I02 Reduced dropout, paired rotations or spectral jitter help under another operating point

The dropout pilot lowered selected loss but reduced validation Forest IoU. D4 and spectral trials had no consistent gain against the original reference, and each uses one seed. They cannot exclude benefits under different strengths, populations or policies. Existing evidence favors a limited conclusion about the tried settings.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-185a4d03f186c2ba, AFW-99ad7def2932a7e5, AFW-666f0130d5d64d48, AFW-2473babe5cfb3461, AFW-2c889e77f9604738, AFW-3d7abf5e86cd42f0. [Doc 25](../../Docs/25-dropout-followup-results.md) · [Doc 31](../../Docs/31-mff-se-iteration-decision-log.md) · [Doc 34](../../Docs/34-mff-se-complete-investigation.md)

## I03 Input modality or pretraining explains the architecture ranking

RGB/MS effects differ by architecture and checkpoint policy. Matched UNet variant pairs can compare their respective channel inputs on the same test set. SegFormer MS and RGB also differ in projection initialization and, in the latest recipes, clipping. SegFormer versus UNet additionally changes pretrained coverage and optimization. The older RGB matrix is incomplete and latest pairs have one seed.

Evidence: AFW-96611fd5a78299a1, AFW-7cb1500c26cd28c7, AFW-f2b7098ff5f7494a, AFW-1be30fc7a4a6a9c9, AFW-87231692bbbc2ff4, AFW-849121fcdb797f23, AFW-a342093f2182c844, AFW-d7c7e2f36e30b45f, AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-5b27f21775714704, AFW-125e15fb1ecf35e0, AFW-fab8e3a74428385c, AFW-57d1db9ee613d1e3, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 35](../../Docs/35-rgb-ms-and-segformer-b3-results.md) · [Doc 48](../../Docs/48-segformer-optimization-plan.md) · [Doc 54](../../Docs/54-eight-model-latest-retraining-plan.md) · [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md)

## I04 Generalization is limited by regional label or imagery problems

Karak and Hangu failures, image bands, label patterns and missing original rasters support investigation but cannot establish actual annotation defects. Cohort variation in prevalence, valid coverage, texture or acquisition could explain some differences. The content audit verifies alignment among models’ evaluation pixels rather than registration against independent ground truth.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-96611fd5a78299a1, AFW-7cb1500c26cd28c7, AFW-f2b7098ff5f7494a, AFW-1be30fc7a4a6a9c9, AFW-87231692bbbc2ff4, AFW-849121fcdb797f23, AFW-a342093f2182c844. [Doc 27](../../Docs/27-regional-imagery-and-mask-audit.md) · [Doc 28](../../Docs/28-regional-source-provenance-followup.md) · [Doc 39](../../Docs/39-image-quality-proxy-definitions.md) · [Doc 40](../../Docs/40-raw-input-validity-definitions.md) · [Doc 41](../../Docs/41-small-large-membership-and-provenance.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)

## I05 Local thresholds improve held-out performance

The historical Karak validation sweep has substantial retrospective F1 headroom. Hangu shows less room under a threshold change, consistent with a different ranking or error problem. Optimizing on six sources per group and checking on those same sources leaves held-out benefit unresolved. No regional policy transfer is established.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962. [Doc 30](../../Docs/30-large-dataset-validation-pr-analysis.md) · [Doc 34](../../Docs/34-mff-se-complete-investigation.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)

## I06 Learnable fusion or distillation can recover the oracle gap

No measured trainable selector or student is registered for the latest eight models. Oracle correctness is conditional on true labels. Fixed probability averaging provides a small accuracy lift in the max-accuracy cohort, while its Forest IoU is lower than that of several individuals in the loss-selected cohort. The retrospective region/tile pattern does not demonstrate deployable routing.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md) · [Doc 56](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

## I07 More context, class-balanced sampling or spatially separated splits improve transfer

The recorded data streams predominantly use 128-pixel crops, dense stride-8 or uniform Random-16. The audit flags edge exposure, minimum known-pixel eligibility and unbalanced region/prevalence. The registry contains no adequately controlled comparison isolating larger context, these balancing rules or verified geographic blocking.

Evidence: AFW-5477d53a2e6165fa, AFW-861697b7ade67956, AFW-51e3d56e62227883, AFW-6f9a5cb39b91ff76, AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 3](../../Docs/3-sampling-ablation-protocol.md) · [Doc 21](../../Docs/21-leakfree-experiment-b-preflight.md) · [Doc 41](../../Docs/41-small-large-membership-and-provenance.md) · [Doc 43](../../Docs/43-training-pipeline-audit.md) · [Doc 54](../../Docs/54-eight-model-latest-retraining-plan.md)

## I08 SegFormer optimization deserves a broader negative or positive verdict

The first adaptive screen covered 13 configurations. The MS confirmation was interrupted at the queue level and optional D4, equal-weight and warmup variants lacked execution evidence. Latest retraining evaluates two chosen recipes, not a jointly paired hyperparameter matrix. The early common-loss choices and missing older accuracy checkpoints further bound the claims.

Evidence: AFW-d99a87f4b0b8238c, AFW-a8fea7c2b347fb93, AFW-18af9309d3e62894, AFW-965a948b7f3d312b, AFW-d134101efb02be58, AFW-59ce3010bc3f581c, AFW-d7c7e2f36e30b45f, AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-5b27f21775714704, AFW-125e15fb1ecf35e0, AFW-fab8e3a74428385c, AFW-57d1db9ee613d1e3, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 48](../../Docs/48-segformer-optimization-plan.md) · [Doc 50](../../Docs/50-segformer-optimization-results.md) · [Doc 51](../../Docs/51-segformer-frozen-test-comparison.md) · [Doc 52](../../Docs/52-validation-accuracy-checkpoint-audit.md) · [Doc 54](../../Docs/54-eight-model-latest-retraining-plan.md) · [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md)
