# Missing information

147 records have 536 flagged field instances. Includes metrics intentionally omitted by the original protocol and proposed runs with no execution evidence.

| Field or issue | Records |
| --- | ---: |
| committed optimizer-update count | 40 |
| execution evidence | 39 |
| explicit focal gamma/class weighting | 65 |
| explicit run-level hypothesis | 110 |
| per-run validation trajectory | 50 |
| quantitative run metrics | 49 |
| resolved training configuration | 5 |
| terminal execution status | 40 |
| test metrics or intentionally omitted test | 83 |
| verified training split identity or exposure | 55 |

## Interpretation limits and unresolved lineage

- Model69 has a weights-only checkpoint. Original split, train/test exposure, hyperparameters, and training outcomes remain unknown.
- The corrected Experiment B manifest demonstrates source separation within the chosen split. Spatial and temporal independence of nearby source tiles and original label provenance remain unresolved.
- Old small-test evaluation of larger-trained models contains seven exact source matches to large training. The historical 28/5/4 estimate was superseded by the content-based 7/13/17 mapping.
- The early interrupted dense baseline and the later patience-20 dense run have separate artifact roots. Their epoch-one values agree. No resume relationship is asserted without a source linking their state.
- The optimization RGB reference reached 60 epochs, but the queue logged a final scheduler consistency assertion failure. Preserve the failure and measured checkpoint results together. The MS promotion did not run.
- Missing best-accuracy weights in the older SegFormer search mean the logged accuracy maxima cannot be evaluated retrospectively from the existing weights.
- A historical checkpoint or a log tail without a final summary does not establish successful completion. Planned slots are listed as such.
- Patch-level dense stride-8 pooling and whole-tile or stitched unique-pixel evaluation have different pixel support. The previous paper’s exact stitching, stride, border and aggregation settings still require source verification before a replication.

## Run-level gaps

| ID | Run | Fields or evidence unavailable |
| --- | --- | --- |
| AFW-5477d53a2e6165fa | unet_ms_s42_complete_2 | explicit run-level hypothesis, explicit focal gamma/class weighting |
| AFW-4437a0582250c8b3 | baseline | test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-bf5516f578eb24cc | random-16 | per-run validation trajectory, quantitative run metrics, execution evidence, explicit focal gamma/class weighting |
| AFW-1b3ce684ae32c2e9 | random-32 | per-run validation trajectory, quantitative run metrics, execution evidence, explicit focal gamma/class weighting |
| AFW-d58896752cb86fa1 | random-8 | per-run validation trajectory, quantitative run metrics, execution evidence, explicit focal gamma/class weighting |
| AFW-861697b7ade67956 | random-16 | explicit focal gamma/class weighting |
| AFW-51e3d56e62227883 | random-32 | explicit focal gamma/class weighting |
| AFW-6f9a5cb39b91ff76 | random-8 | test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-a8648bb6b2935278 | baseline | explicit run-level hypothesis, explicit focal gamma/class weighting |
| AFW-c99a5f320f9bf3c8 | mff-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-8ab4f0bd6019c6db | mffse-s123 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-6726b15dd75d42e2 | mffse-s2024 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-d8b1d172fbb9c05b | mffse-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-987877c15cfa7fc7 | se-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-290d4c3650d33849 | unet-mff-se-ms-s42-preflight6 | test metrics or intentionally omitted test |
| AFW-7fe188bd220439e6 | vanilla-unet-ms-s42-preflight | per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-18cac0f8adfe8ba4 | vanilla-unet-ms-s42-preflight2 | per-run validation trajectory, quantitative run metrics, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test |
| AFW-b8cad065657eaabb | vanilla-unet-ms-s42-preflight3 | per-run validation trajectory, quantitative run metrics, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test |
| AFW-8988265f368a9f23 | vanilla-unet-ms-s42-preflight4 | terminal execution status, test metrics or intentionally omitted test |
| AFW-5919921bf8c75732 | vanilla-unet-ms-s42-preflight5 | terminal execution status, test metrics or intentionally omitted test |
| AFW-2982bea7662b221d | vanilla-unet-ms-s42-preflight6 | test metrics or intentionally omitted test |
| AFW-9c369dec7511f181 | unet-mff-se-ms-s123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-8de12f2ec7d6dd90 | unet-mff-se-ms-s2024 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-3f418caf36919efc | unet-mff-se-ms-s42 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-3b33532368a04b1c | unet-mff-se-ms-s42-smoke | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-ae0c4af989b3b764 | unet-se-ms-s123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-548931acf87ba2bc | unet-se-ms-s2024 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-485eb668dea1a236 | unet-se-ms-s42-smoke | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-d0bf1a1d670597b1 | unet-se-ms-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-ce0adf0813eeaa37 | vanilla-unet-ms-s123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-9679a1364b274e9b | vanilla-unet-ms-s2024 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-93eaa3bf854c873e | vanilla-unet-ms-s42-smoke-failed1 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-0a8195874a03effb | vanilla-unet-ms-s42-smoke | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-52da415847f52307 | vanilla-unet-ms-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-01ad0125d35a62ae | unet-mff-se-ms-s123 | explicit run-level hypothesis |
| AFW-1f40370ef0c8310d | unet-mff-se-ms-s2024 | explicit run-level hypothesis |
| AFW-840e465aa71d9edf | unet-mff-se-ms-s42-smoke | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-81d0f4bbefe289cf | unet-mff-se-ms-s42 | explicit run-level hypothesis |
| AFW-77e6a21f27c9e457 | unet-se-ms-s123 | explicit run-level hypothesis |
| AFW-b5f316520f817453 | unet-se-ms-s2024 | explicit run-level hypothesis |
| AFW-43b97806cb0fd6fe | unet-se-ms-s42-smoke | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-7159c2b6c44fbe0b | unet-se-ms-s42 | explicit run-level hypothesis |
| AFW-d44a2d52bb09c6bb | vanilla-unet-ms-s123 | explicit run-level hypothesis |
| AFW-f063e736aa0a4933 | vanilla-unet-ms-s2024 | explicit run-level hypothesis |
| AFW-d577d68362f87563 | vanilla-unet-ms-s42-smoke | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-3c85f7e896e89962 | vanilla-unet-ms-s42 | explicit run-level hypothesis |
| AFW-98089777f6cb8f55 | stock-mffse | test metrics or intentionally omitted test |
| AFW-56678848209d1e7e | vanilla | test metrics or intentionally omitted test |
| AFW-96611fd5a78299a1 | unet-rgb-s123 | explicit run-level hypothesis |
| AFW-6e0b4f59c1ee33e2 | unet-rgb-s2024 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-7cb1500c26cd28c7 | unet-rgb-s42 | explicit run-level hypothesis |
| AFW-f33c5fe47b49ce3a | unetmffse-rgb-s123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-46d1068b60ce418f | unetmffse-rgb-s2024 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-f2b7098ff5f7494a | unetmffse-rgb-s42 | explicit run-level hypothesis |
| AFW-f39e0ddbb0ad05df | unetse-rgb-s123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-59712e156263281c | unetse-rgb-s2024 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-1be30fc7a4a6a9c9 | unetse-rgb-s42 | explicit run-level hypothesis |
| AFW-3262db4868ff5650 | unet-rgb-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-c4180210ae1ec2af | unetmffse-rgb-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-f7983373fedf6f77 | unetse-rgb-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-e3928bf07e8fe9c3 | segformerb3-rgb-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-20f44c360f967151 | segformerb3-ms-s123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-78a737e0e65efec7 | segformerb3-ms-s2024 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-87231692bbbc2ff4 | segformerb3-ms-s42 | explicit run-level hypothesis |
| AFW-849121fcdb797f23 | segformerb3-rgb-s123 | explicit run-level hypothesis |
| AFW-679ff1e4ae3efa03 | segformerb3-rgb-s2024 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence |
| AFW-a342093f2182c844 | segformerb3-rgb-s42 | explicit run-level hypothesis |
| AFW-96ff63c273bccaf5 | segformerb3-ms-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-c68f4785b56f05ab | segformerb3-rgb-s42 | explicit run-level hypothesis, test metrics or intentionally omitted test |
| AFW-b5e8d7dfa8ae66bc | historical-model69 | resolved training configuration, explicit run-level hypothesis, per-run validation trajectory, verified training split identity or exposure, committed optimizer-update count, terminal execution status |
| AFW-a95560debbaf7889 | full-mff-encse-s42 | test metrics or intentionally omitted test |
| AFW-3e2a2cfce6b8b7fe | vanilla-s42 | test metrics or intentionally omitted test |
| AFW-1f1e759f33f8be9f | full-mff-encse-s42 | test metrics or intentionally omitted test |
| AFW-ce1c6eb0d9c6cd59 | vanilla-s42 | test metrics or intentionally omitted test |
| AFW-4731c58866fcf5cf | vanilla-s42 | per-run validation trajectory, quantitative run metrics, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test |
| AFW-8c418ea06bc0f3da | full-mff-only-s42 | resolved training configuration, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence |
| AFW-cd072c9aa6e5b055 | se-only-s42 | test metrics or intentionally omitted test |
| AFW-feab5ca771585760 | se-only-s42 | test metrics or intentionally omitted test |
| AFW-5af9bf534151024b | matrix_fp32_seed042_20260919_045700 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-27291921b71425f6 | matrix_fp32_seed042_20260919_045955 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-b0a9e74bc2f4cdc0 | segformer_rgb_s42 | explicit run-level hypothesis, terminal execution status, explicit focal gamma/class weighting |
| AFW-b5e50728e51bb6ec | rgb-grouped-smoke | test metrics or intentionally omitted test |
| AFW-9381803976f81c17 | rgb-reference | test metrics or intentionally omitted test |
| AFW-63c6b4b65cc0ea6a | refine-d4 | resolved training configuration, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence |
| AFW-d3cc3b81f72a8f54 | refine-equal-weights | resolved training configuration, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence |
| AFW-be466c50dee44f60 | refine-warmup1pct | resolved training configuration, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence |
| AFW-2c6ab8b3a3803c17 | segformer-b3-ms-s42 | test metrics or intentionally omitted test |
| AFW-d7c70885b2189d4f | segformer-b3-rgb-s42 | test metrics or intentionally omitted test |
| AFW-0ba7604f0b45df2e | unet-mff-se-ms-s42 | test metrics or intentionally omitted test |
| AFW-74d9ac52218d803f | unet-mff-se-rgb-s42 | test metrics or intentionally omitted test |
| AFW-395cf3b1b82f5cbe | unet-ms-s42 | test metrics or intentionally omitted test |
| AFW-8fb3a2f6362c36be | unet-rgb-s42 | test metrics or intentionally omitted test |
| AFW-3d8347950797db2d | unet-se-ms-s42 | test metrics or intentionally omitted test |
| AFW-c1fac28c4a3cd9b0 | unet-se-rgb-s42 | test metrics or intentionally omitted test |
| AFW-226ec59909328a1f | matrix_fp32_seed123_20260821_113205 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-3a855aabadd986cc | unet_se_ms_s42 | explicit run-level hypothesis, terminal execution status, explicit focal gamma/class weighting |
| AFW-fa7f91ef14392998 | matrix_fp32_seed042_20260918_222412 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-4493f57a6395a343 | clip0p5_fp32_seed042_20260924_014208 | explicit run-level hypothesis, terminal execution status, explicit focal gamma/class weighting |
| AFW-84c4c63a81153813 | corrected_unet_ms_fp32_seed042_20260922_1605b | explicit run-level hypothesis, committed optimizer-update count, terminal execution status, explicit focal gamma/class weighting |
| AFW-7f5176511d925829 | unet_ms_s42 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, execution evidence, explicit focal gamma/class weighting |
| AFW-3dec3553952fe6f6 | unet_ms_s42_complete | explicit run-level hypothesis, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-7ac2e46d3a8ba9ee | 0727_090037 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-2fc990e31b033e8f | 0726_174130 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-37ce3f21e2ce568f | 0723_200724 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-5333ada8c1a031c0 | 0727_203714 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-3fe9521d57a8fa97 | 0723_200710 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-d3b0842d5952e0f0 | 0727_082853 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-a3d5a196ada409e8 | 0727_062006 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-9ebae3b211f3ed96 | 0723_200646 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-66f4ed12a9772624 | 0726_173926 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-a2239ae619d73dd1 | 0728_163319 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-062a530502281fba | 0729_205756 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-3a845c79a6bf3ee8 | 0729_221822 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-456f42bebc27849f | 0726_174147 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-739a2759ad2863d5 | 0723_054418 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-6f3716516a9f2eae | matrix_fp32_seed042_20260820_065515 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-88bb08fd70884f1d | matrix_fp32_seed042_20260820_070040 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-5605b08ec711e3ae | bigdata_fp32_seed123_20260823_123037 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-a7aa937e49da6886 | bigdata_fp32_seed123_20260823_124105 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-39e282601cfb9f52 | bigdata_fp32_unet_ms_seed042_20260919_113532 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-25f4c4a3233c4170 | bigdata_fp32_seed123_20260823_123032 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-6ee86a9ecd5b3d84 | normmask_fp32_seed042_20260922_001600Z | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-59e0f80ed1176620 | dropout06_fp32_seed042_20260922_114058Z | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-ac9088a638d322d7 | masked_fp32_seed042_20260920_083739 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-0e999049a2bf934c | normalized_fp32_seed042_20260919_054303 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-39720138c1909985 | bigdata_full60_bf16_seed123_20260828 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, committed optimizer-update count, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-1f50a9fbdffa104f | bigdata_full60_bf16_seed123_20260828_231941 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, terminal execution status, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-037eb6c5f899a5a1 | bigdata_full60_fp16_seed123_20260828 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-950d1ab943e2007e | full60_fp16_seed123_20260828 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, committed optimizer-update count, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-c686643d2b2d0849 | full60_fp16_seed123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-29d83b378962a711 | full60_fp16_seed42 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-2d9d4b705f196e0c | full60_fp16_seed456 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-7d28fca48ff50b9a | full60_fp32_seed123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-7eb7f179bd9f97b5 | full60_fp32_seed42 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-0aec50413290b24a | full60_fp32_seed456 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-fae5b6df706e901f | pilot5_fp16_seed123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-e7f2291b901da987 | pilot5_fp32_seed123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-b2cc85fc6308e1b5 | full60_fp16_seed123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-4ac2c7ababc39349 | full60_fp16_seed42 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-6751430473c1c956 | full60_fp16_seed456 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-556292fa5e810b2c | full60_fp32_seed123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-bc54d176d93e78ca | full60_fp32_seed42 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-73dcc819c17506d7 | full60_fp32_seed456 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-64c1345fb89676f1 | pilot5_fp16_seed123 | explicit run-level hypothesis, per-run validation trajectory, quantitative run metrics, verified training split identity or exposure, execution evidence, explicit focal gamma/class weighting |
| AFW-fc6d3d8f5fe6da5f | pilot5_fp32_seed123 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-d4f4f63fff86c3cf | short2_fp16_seed123 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
| AFW-5388a3893205900c | short2_bf16_seed123 | explicit run-level hypothesis, verified training split identity or exposure, committed optimizer-update count, test metrics or intentionally omitted test, explicit focal gamma/class weighting |
