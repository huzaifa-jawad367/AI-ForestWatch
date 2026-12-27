# Established empirical findings

Statements describe the observed runs and evaluation populations. Replicated directions, single-run contrasts and inference interventions carry different scope. Effect sizes are percentage points unless otherwise stated.

## E01 Severe small-data memorization persisted with fresh crops

The original dense run moved from 62.73% to 90.78% train Forest F1 between reporting epochs 1 and 60, while validation Forest F1 moved from 54.52% to 47.30% and validation loss from 0.0979 to 0.1975. Random-32, Random-16 and Random-8 still showed gaps of 39.53–41.31 pp at the same 108,560 updates. This is a repeated qualitative result within the small source split. Online training and fixed validation use different sampling and model modes.

Evidence: AFW-5477d53a2e6165fa, AFW-861697b7ade67956, AFW-51e3d56e62227883, AFW-6f9a5cb39b91ff76. [Doc 2](../../Docs/2-original-small-dataset-memorization.md) · [Doc 5](../../Docs/5-random-crop-sampling-results.md)

## E02 LR and weighting changed different outcomes

For the small dense W0 screen, reducing the LR from 3e-4 to 1e-4 and 5e-5 worsened minimum validation focal loss (0.09792, 0.09920, 0.10178) and reduced Forest recall (52.91%, 38.38%, 32.50%). At 3e-4, W1 increased recall by 15.17 pp and Forest IoU by 3.28 pp while reducing precision by 5.85 pp and leaving mIoU nearly flat. Each weighting used its own loss-selected checkpoint. These are seed-42 effects on the small split.

Evidence: AFW-deeb6f13c48765e1, AFW-7e75b59dfbe5d2ad, AFW-78f919a74d3892ed, AFW-8e75a6bb8533cd13. [Doc 9](../../Docs/9-learning-rate-and-weighting-results.md) · [Doc 10](../../Docs/10-first-frozen-unet-recipe.md)

## E03 The original large MS architecture matrix did not establish a consistent gain

On 117 matched test sources, mean Forest IoU over seeds 42, 123 and 2024 was 52.78% for Vanilla, 52.20% for SE and 52.06% for stock MFF+SE. SE's paired test delta was negative in all three seeds. MFF+SE improved in seed 123 and dropped in seeds 42 and 2024. The reported validation source-tile bootstrap intervals for Forest IoU included zero in every primary paired comparison. Training stopped at different budgets, and these effects describe the full recipes.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962. [Doc 22](../../Docs/22-leakfree-experiment-b-results.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)

## E04 Full-width MFF+SE reached useful validation performance earlier

At matched seed, data stream, compatible shared initialization and full 27,900-step budgets, full-width MFF+SE first crossed 54.5% validation Forest IoU at 6,510 steps and 40.58 minutes. Vanilla crossed at 12,555 steps and 54.04 minutes. Vanilla had the higher observed peak, 54.935% versus 54.740%. At minimum loss, the MFF+SE checkpoint gave 0.41 pp lower Forest IoU and 0.42 pp higher mIoU. This is a single-seed speed and metric trade-off.

Evidence: AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Doc 44](../../Docs/44-paired-depth-60-epoch-protocol.md) · [Doc 45](../../Docs/45-paired-depth-60-epoch-results.md) · [Doc 47](../../Docs/47-paired-depth-followup-analysis.md)

## E05 The shallow and deep routes have different measured influence

In the original MS MFF+SE models, zeroing mff4 changed 0, 0 and 2 pixels across the three selected checkpoints. At seed 42, zeroing mff1 changed 1,471,759 pixels and reduced Forest IoU from 54.29% to 10.87%. For the later paired full-width MFF+SE, shuffling encoder4 at its selected checkpoint reduced Forest IoU from 54.01% to 53.35%. Encoder features can affect predictions through routes other than the deepest fusion output.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Doc 43](../../Docs/43-training-pipeline-audit.md) · [Doc 45](../../Docs/45-paired-depth-60-epoch-results.md) · [Doc 47](../../Docs/47-paired-depth-followup-analysis.md)

## E06 The two tiny fitting runs demonstrated capacity on selected tiles

With regularization disabled, Vanilla reached train Forest IoU 98.35% in 150 updates and stock MFF+SE reached 97.24% in 100 updates on the same eight training sources. This is in-sample evidence. The targets were reached at different update counts, so neither value establishes generalization or a fair ranking of final fit.

Evidence: AFW-98089777f6cb8f55, AFW-56678848209d1e7e. [Doc 29](../../Docs/29-tiny-data-fitting-diagnostic.md)

## E07 The checkpoint selection objective changes the test operating point

In the latest eight full runs, selecting by maximum validation accuracy improved test accuracy in 8/8 and reduced test Forest IoU in 7/8. Vanilla MS gained 0.51 pp accuracy and lost 3.26 pp Forest IoU. Full-width MFF+SE RGB was the exception and gained 0.37 pp Forest IoU. This is a paired comparison of saved checkpoints within each trajectory.

Evidence: AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 54](../../Docs/54-eight-model-latest-retraining-plan.md) · [Doc 55](../../Docs/55-eight-model-latest-retraining-results.md)

## E08 Oracle headroom coexists with shared errors and modest fixed fusion gains

On latest test with maximum-validation-accuracy checkpoints, oracle accuracy was 92.03%, probability averaging 82.51% and majority voting 82.37%. Under minimum loss, averaging had 52.84% Forest IoU versus 51.63% for the maximum-accuracy group. The label-assisted oracle quantifies error complementarity conditional on the available model outputs. Earlier, nine original MS models shared 594,847 validation errors, 10.42% of valid pixels and 42.07% of their union of errors.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md) · [Doc 56](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

## E09 Region changes the error profile

For original MS Vanilla on validation, mean Forest F1 across seeds was 14.56% in Karak, 27.93% in Hangu and 81.50% in Kohistan at 0.50. Retrospective threshold sweeps raised Karak's mean best F1 to 41.66% and Hangu's only to 29.78%. Groups use filename prefixes with six validation sources in each of Karak and Hangu. Scores distinguish contrasting observed failure patterns on these sources.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962. [Doc 27](../../Docs/27-regional-imagery-and-mask-audit.md) · [Doc 30](../../Docs/30-large-dataset-validation-pr-analysis.md) · [Doc 34](../../Docs/34-mff-se-complete-investigation.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)

## E10 Missing physical inputs explain only a small documented share

The unified audit found 629 of 371,688 all-model shared validation errors on labelled all-zero physical-band inputs (0.17%), and no labelled nonfinite physical-band inputs. The missing-input mechanism tested here has low coverage of the observed shared errors. Broader image or annotation quality remains unresolved.

Evidence: AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-81d0f4bbefe289cf, AFW-77e6a21f27c9e457, AFW-b5f316520f817453, AFW-7159c2b6c44fbe0b, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-3c85f7e896e89962, AFW-96611fd5a78299a1, AFW-7cb1500c26cd28c7, AFW-f2b7098ff5f7494a, AFW-1be30fc7a4a6a9c9, AFW-87231692bbbc2ff4, AFW-849121fcdb797f23, AFW-a342093f2182c844. [Doc 37](../../Docs/37-unified-audit-checkpoint-inventory.md) · [Doc 40](../../Docs/40-raw-input-validity-definitions.md) · [Doc 42](../../Docs/42-unified-cross-model-failure-audit.md)
