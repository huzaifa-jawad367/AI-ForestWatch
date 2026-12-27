# Phase 1 Historical experiment registry

## Scope and counts

The requested documentation archive is `Docs/`. The collection read the numbered chapters, technical notes and preserved source reports. Supporting logs, configurations, plans and prior evaluation artifacts were reconciled at run level. A phase is a distinct work package, including evaluation and audit packages. Chapter count and training run count measure different things.

| Audit item | Count |
| --- | ---: |
| Numbered chapters | 56 |
| Other Markdown files in Docs | 2 |
| Archived original report texts | 50 |
| Total files read in Docs | 108 |
| Supplemental saved Markdown files | 18 |
| Documented work packages | 46 |
| Work packages with recorded training or diagnostic attempts | 31 |
| Main training run records with saved execution evidence | 109 |
| Diagnostic attempts with saved execution evidence | 35 |
| Of the above training and diagnostic attempts, startup-log-only | 9 |
| Planned or config-only records | 39 |
| Historical checkpoint with unknown training history | 1 |
| Registry records | 184 |
| Records with quantitative evidence | 135 |
| Records with unresolved or unavailable fields | 147 |
| Run-field gap instances | 536 |

Started runs with unverified completion remain in the registry. Diagnostic attempts include startup/preflight, smoke tests and tiny fitting. A resume belongs to the same run when the job continued from its own checkpoint. A preserved failed attempt with its own model directory is recorded separately. Evaluation tables, checkpoints, oracles, and reuse of W0 or reference models do not create new training runs. Identical metrics or configuration values alone do not establish common run ancestry.

## Reading the CSV

IDs use a stable hash of the repository-relative run path. Blank fields indicate unavailable values. Structured fields are JSON cells. Quantitative records preserve source metric names and precision, plus the population, geometry and policy where they are documented. Per-region and per-tile tables stay linked in the source reports. The observed metric extrema describe logged checkpoints and do not assert that weights were saved. The historical conclusions are attributed phase excerpts. The question field captures documented experimental intent where available.

[Registry CSV](experiment_registry.csv) · [Missing information](missing_information.md) · [Methodology timeline](methodology_timeline.md)

## Experiment phases and runs

### P01 History and scope

[1-experiment-history-and-current-assessment.md](../../Docs/1-experiment-history-and-current-assessment.md) · [53-experiment-figure-atlas.md](../../Docs/53-experiment-figure-atlas.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P02 Original memorization baseline

Quantify the observed train/validation divergence.

[2-original-small-dataset-memorization.md](../../Docs/2-original-small-dataset-memorization.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-5477d53a2e6165fa | unet_ms_s42_complete_2 | training_run | 60_epochs_logged | 60 | 141600.0 | [2-original-small-dataset-memorization.md](../../Docs/2-original-small-dataset-memorization.md) |

### P03 Initial dense/random sampling suite

Test whether dense overlap drives memorization at matched update/exposure budgets.

[3-sampling-ablation-protocol.md](../../Docs/3-sampling-ablation-protocol.md) · [4-initial-sampling-run.md](../../Docs/4-initial-sampling-run.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-4437a0582250c8b3 | baseline | training_run | interrupted | 3 | 7080 | [4-initial-sampling-run.md](../../Docs/4-initial-sampling-run.md) |
| AFW-bf5516f578eb24cc | random-16 | planned_or_config_only | no_execution_evidence |  |  | [4-initial-sampling-run.md](../../Docs/4-initial-sampling-run.md) |
| AFW-1b3ce684ae32c2e9 | random-32 | planned_or_config_only | no_execution_evidence |  |  | [4-initial-sampling-run.md](../../Docs/4-initial-sampling-run.md) |
| AFW-d58896752cb86fa1 | random-8 | planned_or_config_only | no_execution_evidence |  |  | [4-initial-sampling-run.md](../../Docs/4-initial-sampling-run.md) |

### P04 Random crop count comparison

Compare fresh Random-32, Random-16 and Random-8 under matched budget intervals.

[5-random-crop-sampling-results.md](../../Docs/5-random-crop-sampling-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-861697b7ade67956 | random-16 | training_run | completed | 51 | 120360 | [5-random-crop-sampling-results.md](../../Docs/5-random-crop-sampling-results.md) |
| AFW-51e3d56e62227883 | random-32 | training_run | completed | 51 | 120360 | [5-random-crop-sampling-results.md](../../Docs/5-random-crop-sampling-results.md) |
| AFW-6f9a5cb39b91ff76 | random-8 | training_run | interrupted | 46 | 108560 | [5-random-crop-sampling-results.md](../../Docs/5-random-crop-sampling-results.md) |

### P05 Dense baseline patience 20

Obtain a dense reference with lower stopping patience.

[6-dense-baseline-patience-20.md](../../Docs/6-dense-baseline-patience-20.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-a8648bb6b2935278 | baseline | training_run | completed | 21 | 49560 | [6-dense-baseline-patience-20.md](../../Docs/6-dense-baseline-patience-20.md) |

### P06 Sampling checkpoint re-evaluation

[7-sampling-test-and-model69-comparison.md](../../Docs/7-sampling-test-and-model69-comparison.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P07 Learning rate screen

Test whether a lower learning rate improves validation generalization.

[8-learning-rate-and-weighting-protocol.md](../../Docs/8-learning-rate-and-weighting-protocol.md) · [9-learning-rate-and-weighting-results.md](../../Docs/9-learning-rate-and-weighting-results.md) · [11-learning-rate-and-weighting-test-results.md](../../Docs/11-learning-rate-and-weighting-test-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-deeb6f13c48765e1 | lr-1e-4 | training_run | completed | 11 | 25960 | [11-learning-rate-and-weighting-test-results.md](../../Docs/11-learning-rate-and-weighting-test-results.md) |
| AFW-7e75b59dfbe5d2ad | lr-3e-4 | training_run | completed | 11 | 25960 | [11-learning-rate-and-weighting-test-results.md](../../Docs/11-learning-rate-and-weighting-test-results.md) |
| AFW-78f919a74d3892ed | lr-5e-5 | training_run | completed | 11 | 25960 | [11-learning-rate-and-weighting-test-results.md](../../Docs/11-learning-rate-and-weighting-test-results.md) |

### P08 Focal weighting and recipe freeze

Test square-root inverse-frequency weighting and document the Forest precision/recall trade-off.

[8-learning-rate-and-weighting-protocol.md](../../Docs/8-learning-rate-and-weighting-protocol.md) · [9-learning-rate-and-weighting-results.md](../../Docs/9-learning-rate-and-weighting-results.md) · [10-first-frozen-unet-recipe.md](../../Docs/10-first-frozen-unet-recipe.md) · [11-learning-rate-and-weighting-test-results.md](../../Docs/11-learning-rate-and-weighting-test-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-8e75a6bb8533cd13 | weighting-W1 | training_run | completed | 11 | 25960 | [11-learning-rate-and-weighting-test-results.md](../../Docs/11-learning-rate-and-weighting-test-results.md) |

### P09 Small MS architecture matrix

Compare MFF, encoder SE and MFF+SE under the frozen small-data recipe.

[12-small-dataset-architecture-protocol.md](../../Docs/12-small-dataset-architecture-protocol.md) · [13-small-dataset-architecture-results.md](../../Docs/13-small-dataset-architecture-results.md) · [14-small-dataset-architecture-comparison-snapshot.md](../../Docs/14-small-dataset-architecture-comparison-snapshot.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-c99a5f320f9bf3c8 | mff-s42 | training_run | completed | 11 | 25960 | [14-small-dataset-architecture-comparison-snapshot.md](../../Docs/14-small-dataset-architecture-comparison-snapshot.md) |
| AFW-8ab4f0bd6019c6db | mffse-s123 | training_run | completed | 11 | 25960 | [14-small-dataset-architecture-comparison-snapshot.md](../../Docs/14-small-dataset-architecture-comparison-snapshot.md) |
| AFW-6726b15dd75d42e2 | mffse-s2024 | training_run | completed | 11 | 25960 | [14-small-dataset-architecture-comparison-snapshot.md](../../Docs/14-small-dataset-architecture-comparison-snapshot.md) |
| AFW-d8b1d172fbb9c05b | mffse-s42 | training_run | completed | 11 | 25960 | [14-small-dataset-architecture-comparison-snapshot.md](../../Docs/14-small-dataset-architecture-comparison-snapshot.md) |
| AFW-987877c15cfa7fc7 | se-s42 | training_run | completed | 13 | 30680 | [14-small-dataset-architecture-comparison-snapshot.md](../../Docs/14-small-dataset-architecture-comparison-snapshot.md) |

### P10 Small MS precision/recall diagnostics

[15-first-five-diagnostics-protocol.md](../../Docs/15-first-five-diagnostics-protocol.md) · [16-first-five-diagnostics-and-pr-curves.md](../../Docs/16-first-five-diagnostics-and-pr-curves.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P11 Experiment A early checkpoint timing

Check whether once-per-budget-epoch validation misses a better checkpoint.

[17-experiment-a-early-step-validation.md](../../Docs/17-experiment-a-early-step-validation.md) · [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-290d4c3650d33849 | unet-mff-se-ms-s42-preflight6 | diagnostic_attempt | completed | 0.000423728813559322 | 1 | [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) |
| AFW-de247837786e07de | unet-mff-se-ms-s42 | training_run | completed | 2.1186440677966103 | 5000 | [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) |
| AFW-7fe188bd220439e6 | vanilla-unet-ms-s42-preflight | planned_or_config_only | no_execution_evidence |  |  | [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) |
| AFW-18cac0f8adfe8ba4 | vanilla-unet-ms-s42-preflight2 | diagnostic_attempt | startup_outcome_unverified |  |  | [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) |
| AFW-b8cad065657eaabb | vanilla-unet-ms-s42-preflight3 | diagnostic_attempt | startup_outcome_unverified |  |  | [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) |
| AFW-8988265f368a9f23 | vanilla-unet-ms-s42-preflight4 | diagnostic_attempt | validation_logged_completion_unverified | 0.000423728813559322 | 1 | [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) |
| AFW-5919921bf8c75732 | vanilla-unet-ms-s42-preflight5 | diagnostic_attempt | validation_logged_completion_unverified | 0.000423728813559322 | 1 | [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) |
| AFW-2982bea7662b221d | vanilla-unet-ms-s42-preflight6 | diagnostic_attempt | completed | 0.000423728813559322 | 1 | [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) |
| AFW-9522d7335b363cdb | vanilla-unet-ms-s42 | training_run | completed | 2.1186440677966103 | 5000 | [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) |

### P12 Experiment B superseded split

Compare architectures on the larger collection.

[19-superseded-experiment-b-preflight.md](../../Docs/19-superseded-experiment-b-preflight.md) · [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-9c369dec7511f181 | unet-mff-se-ms-s123 | planned_or_config_only | no_execution_evidence |  |  | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-8de12f2ec7d6dd90 | unet-mff-se-ms-s2024 | planned_or_config_only | no_execution_evidence |  |  | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-3f418caf36919efc | unet-mff-se-ms-s42 | planned_or_config_only | no_execution_evidence |  |  | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-3b33532368a04b1c | unet-mff-se-ms-s42-smoke | diagnostic_attempt | superseded_wrong_split; completed | 0.004301075268817204 | 2 | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-ae0c4af989b3b764 | unet-se-ms-s123 | planned_or_config_only | no_execution_evidence |  |  | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-548931acf87ba2bc | unet-se-ms-s2024 | planned_or_config_only | no_execution_evidence |  |  | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-485eb668dea1a236 | unet-se-ms-s42-smoke | diagnostic_attempt | superseded_wrong_split; completed | 0.004301075268817204 | 2 | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-d0bf1a1d670597b1 | unet-se-ms-s42 | training_run | superseded_wrong_split; interrupted | 17.0 | 7905 | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-ce0adf0813eeaa37 | vanilla-unet-ms-s123 | planned_or_config_only | no_execution_evidence |  |  | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-9679a1364b274e9b | vanilla-unet-ms-s2024 | planned_or_config_only | no_execution_evidence |  |  | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-93eaa3bf854c873e | vanilla-unet-ms-s42-smoke-failed1 | diagnostic_attempt | superseded_wrong_split; startup_failed | 0.002150537634408602 | 1 | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-0a8195874a03effb | vanilla-unet-ms-s42-smoke | diagnostic_attempt | superseded_wrong_split; completed | 0.004301075268817204 | 2 | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |
| AFW-52da415847f52307 | vanilla-unet-ms-s42 | training_run | superseded_wrong_split; completed | 34.0 | 15810 | [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) |

### P13 Experiment B corrected split

Compare architectures on the specified leakfree source split.

[21-leakfree-experiment-b-preflight.md](../../Docs/21-leakfree-experiment-b-preflight.md) · [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-01ad0125d35a62ae | unet-mff-se-ms-s123 | training_run | completed | 24.0 | 11160 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-1f40370ef0c8310d | unet-mff-se-ms-s2024 | training_run | completed | 20.0 | 9300 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-840e465aa71d9edf | unet-mff-se-ms-s42-smoke | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-81d0f4bbefe289cf | unet-mff-se-ms-s42 | training_run | completed | 18.0 | 8370 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-77e6a21f27c9e457 | unet-se-ms-s123 | training_run | completed | 26.0 | 12090 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-b5f316520f817453 | unet-se-ms-s2024 | training_run | completed | 24.0 | 11160 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-43b97806cb0fd6fe | unet-se-ms-s42-smoke | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-7159c2b6c44fbe0b | unet-se-ms-s42 | training_run | completed | 23.0 | 10695 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-d44a2d52bb09c6bb | vanilla-unet-ms-s123 | training_run | completed | 42.0 | 19530 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-f063e736aa0a4933 | vanilla-unet-ms-s2024 | training_run | completed | 39.0 | 18135 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-d577d68362f87563 | vanilla-unet-ms-s42-smoke | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |
| AFW-3c85f7e896e89962 | vanilla-unet-ms-s42 | training_run | completed | 34.0 | 15810 | [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) |

### P14 Evaluation-mode and checkpoint controls

[22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) · [23-large-dataset-architecture-diagnostics.md](../../Docs/23-large-dataset-architecture-diagnostics.md) · [24-shared-error-inspection-notes.md](../../Docs/24-shared-error-inspection-notes.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P15 Dropout follow-up

Test reduced dropout as a single change in MFF+SE.

[25-dropout-followup-results.md](../../Docs/25-dropout-followup-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-185a4d03f186c2ba | followup-dropout02 | training_run | completed | 23.0 | 10695 | [25-dropout-followup-results.md](../../Docs/25-dropout-followup-results.md) |

### P16 Regional imagery and provenance audit

[26-mff-se-investigation-plan.md](../../Docs/26-mff-se-investigation-plan.md) · [27-regional-imagery-and-mask-audit.md](../../Docs/27-regional-imagery-and-mask-audit.md) · [28-regional-source-provenance-followup.md](../../Docs/28-regional-source-provenance-followup.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P17 Tiny fixed-tile fitting

Check whether Vanilla and stock MFF+SE can fit selected training tiles with regularization disabled.

[29-tiny-data-fitting-diagnostic.md](../../Docs/29-tiny-data-fitting-diagnostic.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-98089777f6cb8f55 | stock-mffse | diagnostic_attempt | completed |  | 100 | [29-tiny-data-fitting-diagnostic.md](../../Docs/29-tiny-data-fitting-diagnostic.md) |
| AFW-56678848209d1e7e | vanilla | diagnostic_attempt | completed |  | 150 | [29-tiny-data-fitting-diagnostic.md](../../Docs/29-tiny-data-fitting-diagnostic.md) |

### P18 Larger validation PR analysis

[30-large-dataset-validation-pr-analysis.md](../../Docs/30-large-dataset-validation-pr-analysis.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P19 Compact MFF placement control

Match encoder-only SE while retaining compact fused skips.

[31-mff-se-iteration-decision-log.md](../../Docs/31-mff-se-iteration-decision-log.md) · [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-a9ed93cbb16842eb | compact-mff-encse-s42 | training_run | completed | 32.0 | 14880 | [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) |

### P20 Full-width factorial

Restore native skip widths and separate MFF from encoder SE.

[31-mff-se-iteration-decision-log.md](../../Docs/31-mff-se-iteration-decision-log.md) · [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-339f4a1fe3a86a0e | full-mff-encse-s42 | training_run | completed | 24.0 | 11160 | [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) |
| AFW-0daaeee35abc4ff0 | full-mff-only-s42 | training_run | completed | 35.0 | 16275 | [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) |

### P21 Residual MFF

Preserve original skips through initially zero-scaled residual fusion.

[31-mff-se-iteration-decision-log.md](../../Docs/31-mff-se-iteration-decision-log.md) · [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-e174ae0e0ea74df7 | residual-mff-encse-s42 | training_run | completed | 28.0 | 13020 | [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) |

### P22 Identity SE

Preserve initial feature amplitudes while learning residual fusion.

[31-mff-se-iteration-decision-log.md](../../Docs/31-mff-se-iteration-decision-log.md) · [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-99ad7def2932a7e5 | residual-mff-identityse-s42 | training_run | completed | 26.0 | 12090 | [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) |

### P23 D4 augmentation pilots

Test paired rotations with a matched Vanilla control.

[31-mff-se-iteration-decision-log.md](../../Docs/31-mff-se-iteration-decision-log.md) · [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-666f0130d5d64d48 | residual-mff-identityse-d4-s42 | training_run | completed | 27.0 | 12555 | [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) |
| AFW-2473babe5cfb3461 | vanilla-d4-s42 | training_run | completed | 34.0 | 15810 | [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) |

### P24 Spectral augmentation pilots

Test mild raw reflectance perturbations with derived indices recomputed.

[31-mff-se-iteration-decision-log.md](../../Docs/31-mff-se-iteration-decision-log.md) · [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-2c889e77f9604738 | residual-mff-identityse-spectral-s42 | training_run | completed | 24.0 | 11160 | [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) |
| AFW-3d7abf5e86cd42f0 | vanilla-spectral-s42 | training_run | completed | 45.0 | 20925 | [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) |

### P25 Improvement bundle test and conclusion

[32-mff-se-descriptive-test-comparison.md](../../Docs/32-mff-se-descriptive-test-comparison.md) · [33-mff-se-investigation-conclusion.md](../../Docs/33-mff-se-investigation-conclusion.md) · [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P26 RGB UNet-family reproduction

Compare channel modalities under the documented training recipes.

[35-rgb-ms-and-segformer-b3-results.md](../../Docs/35-rgb-ms-and-segformer-b3-results.md) · [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-96611fd5a78299a1 | unet-rgb-s123 | training_run | interrupted_for_audit | 31.0 | 14415 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-6e0b4f59c1ee33e2 | unet-rgb-s2024 | planned_or_config_only | no_execution_evidence |  |  | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-7cb1500c26cd28c7 | unet-rgb-s42 | training_run | completed | 30.0 | 13950 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-f33c5fe47b49ce3a | unetmffse-rgb-s123 | planned_or_config_only | no_execution_evidence |  |  | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-46d1068b60ce418f | unetmffse-rgb-s2024 | planned_or_config_only | no_execution_evidence |  |  | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-f2b7098ff5f7494a | unetmffse-rgb-s42 | training_run | completed | 36.0 | 16740 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-f39e0ddbb0ad05df | unetse-rgb-s123 | planned_or_config_only | no_execution_evidence |  |  | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-59712e156263281c | unetse-rgb-s2024 | planned_or_config_only | no_execution_evidence |  |  | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-1be30fc7a4a6a9c9 | unetse-rgb-s42 | training_run | completed | 50.0 | 23250 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-3262db4868ff5650 | unet-rgb-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-c4180210ae1ec2af | unetmffse-rgb-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-f7983373fedf6f77 | unetse-rgb-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |

### P27 SegFormer B3 extension

Compare pretrained MiT-B3 across RGB and MS inputs.

[35-rgb-ms-and-segformer-b3-results.md](../../Docs/35-rgb-ms-and-segformer-b3-results.md) · [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-e3928bf07e8fe9c3 | segformerb3-rgb-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-20f44c360f967151 | segformerb3-ms-s123 | planned_or_config_only | no_execution_evidence |  |  | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-78a737e0e65efec7 | segformerb3-ms-s2024 | planned_or_config_only | no_execution_evidence |  |  | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-87231692bbbc2ff4 | segformerb3-ms-s42 | training_run | completed | 15.0 | 6975 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-849121fcdb797f23 | segformerb3-rgb-s123 | training_run | completed | 14.0 | 6510 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-679ff1e4ae3efa03 | segformerb3-rgb-s2024 | planned_or_config_only | no_execution_evidence |  |  | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-a342093f2182c844 | segformerb3-rgb-s42 | training_run | completed | 12.0 | 5580 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-96ff63c273bccaf5 | segformerb3-ms-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |
| AFW-c68f4785b56f05ab | segformerb3-rgb-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) |

### P28 Unified audit inventory and provenance

[37-unified-audit-checkpoint-inventory.md](../../Docs/37-unified-audit-checkpoint-inventory.md) · [38-model69-training-provenance.md](../../Docs/38-model69-training-provenance.md) · [39-image-quality-proxy-definitions.md](../../Docs/39-image-quality-proxy-definitions.md) · [40-raw-input-validity-definitions.md](../../Docs/40-raw-input-validity-definitions.md) · [41-small-large-membership-and-provenance.md](../../Docs/41-small-large-membership-and-provenance.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-b5e8d7dfa8ae66bc | historical-model69 | historical_checkpoint_only | training_provenance_unknown |  |  | [38-model69-training-provenance.md](../../Docs/38-model69-training-provenance.md) |

### P29 Unified cross-model failure audit

[42-unified-cross-model-failure-audit.md](../../Docs/42-unified-cross-model-failure-audit.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P30 Training pipeline audit

[43-training-pipeline-audit.md](../../Docs/43-training-pipeline-audit.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P31 Paired full 60 epochs

Control input order and compatible initialization while comparing Vanilla with full-width MFF and encoder SE.

[44-paired-depth-60-epoch-protocol.md](../../Docs/44-paired-depth-60-epoch-protocol.md) · [45-paired-depth-60-epoch-results.md](../../Docs/45-paired-depth-60-epoch-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-a95560debbaf7889 | full-mff-encse-s42 | training_run | completed | 60.0 | 27900 | [45-paired-depth-60-epoch-results.md](../../Docs/45-paired-depth-60-epoch-results.md) |
| AFW-3e2a2cfce6b8b7fe | vanilla-s42 | training_run | completed | 60.0 | 27900 | [45-paired-depth-60-epoch-results.md](../../Docs/45-paired-depth-60-epoch-results.md) |
| AFW-1f1e759f33f8be9f | full-mff-encse-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [45-paired-depth-60-epoch-results.md](../../Docs/45-paired-depth-60-epoch-results.md) |
| AFW-ce1c6eb0d9c6cd59 | vanilla-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [45-paired-depth-60-epoch-results.md](../../Docs/45-paired-depth-60-epoch-results.md) |
| AFW-4731c58866fcf5cf | vanilla-s42 | diagnostic_attempt | startup_outcome_unverified |  |  | [45-paired-depth-60-epoch-results.md](../../Docs/45-paired-depth-60-epoch-results.md) |

### P32 Paired factorial continuation

Separate MFF and SE effects after the deeper route sensitivity audit.

[46-paired-depth-monitoring-and-followup-plan.md](../../Docs/46-paired-depth-monitoring-and-followup-plan.md) · [47-paired-depth-followup-analysis.md](../../Docs/47-paired-depth-followup-analysis.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-8c418ea06bc0f3da | full-mff-only-s42 | planned_or_config_only | no_execution_evidence |  |  | [47-paired-depth-followup-analysis.md](../../Docs/47-paired-depth-followup-analysis.md) |
| AFW-cd072c9aa6e5b055 | se-only-s42 | training_run | paused_at_epoch_16 | 16.0 | 7440 | [47-paired-depth-followup-analysis.md](../../Docs/47-paired-depth-followup-analysis.md) |
| AFW-feab5ca771585760 | se-only-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [47-paired-depth-followup-analysis.md](../../Docs/47-paired-depth-followup-analysis.md) |

### P33 SegFormer legacy references

Establish reference recipes and identify artifacts available for comparison.

[48-segformer-optimization-plan.md](../../Docs/48-segformer-optimization-plan.md) · [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-5af9bf534151024b | matrix_fp32_seed042_20260919_045700 | training_run | startup_outcome_unverified |  |  | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-27291921b71425f6 | matrix_fp32_seed042_20260919_045955 | training_run | startup_outcome_unverified |  |  | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-b0a9e74bc2f4cdc0 | segformer_rgb_s42 | training_run | validation_logged_completion_unverified | 11 | 25960.0 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |

### P34 SegFormer RGB optimizer search

Test parameter-group decay and encoder/decoder learning rates.

[48-segformer-optimization-plan.md](../../Docs/48-segformer-optimization-plan.md) · [49-segformer-optimization-runbook.md](../../Docs/49-segformer-optimization-runbook.md) · [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-d99a87f4b0b8238c | rgb-head10 | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-a8fea7c2b347fb93 | rgb-head3 | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-18af9309d3e62894 | rgb-lr1e4 | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-965a948b7f3d312b | rgb-lr2e5 | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-d134101efb02be58 | rgb-no-decay-norm | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-59ce3010bc3f581c | rgb-reference | training_run | 60_epochs_logged; final_scheduler_assertion_failed | 60.0 | 27900 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-b5e50728e51bb6ec | rgb-grouped-smoke | diagnostic_attempt | screened | 0.004301075268817204 | 2 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-9381803976f81c17 | rgb-reference | diagnostic_attempt | screened | 0.004301075268817204 | 2 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |

### P35 SegFormer MS transfer search

Test whether transfer of the RGB optimizer and projection initialization improves MS validation.

[48-segformer-optimization-plan.md](../../Docs/48-segformer-optimization-plan.md) · [49-segformer-optimization-runbook.md](../../Docs/49-segformer-optimization-runbook.md) · [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-d7c7e2f36e30b45f | ms-reference | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-aedf8a92e9bcc526 | ms-rgb-preserve | training_run | 20_epoch_screen_completed; promotion_not_run | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-6e5c6e162575dff3 | ms-transfer | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |

### P36 SegFormer objective and normalization refinements

Screen single changes around the validation-selected RGB parent.

[48-segformer-optimization-plan.md](../../Docs/48-segformer-optimization-plan.md) · [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-5b27f21775714704 | refine-ce | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-125e15fb1ecf35e0 | refine-clip1 | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-63c6b4b65cc0ea6a | refine-d4 | planned_or_config_only | no_execution_evidence |  |  | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-d3cc3b81f72a8f54 | refine-equal-weights | planned_or_config_only | no_execution_evidence |  |  | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-fab8e3a74428385c | refine-imagenet | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-be466c50dee44f60 | refine-warmup1pct | planned_or_config_only | no_execution_evidence |  |  | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |
| AFW-57d1db9ee613d1e3 | refine-wd1e3 | training_run | screened | 20.0 | 9300 | [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) |

### P37 SegFormer full-budget confirmation

Continue qualifying screens on their own optimizer and sampler state.

[48-segformer-optimization-plan.md](../../Docs/48-segformer-optimization-plan.md) · [49-segformer-optimization-runbook.md](../../Docs/49-segformer-optimization-runbook.md) · [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P38 SegFormer frozen test comparison

[51-segformer-frozen-test-comparison.md](../../Docs/51-segformer-frozen-test-comparison.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P39 Validation accuracy checkpoint audit

[52-validation-accuracy-checkpoint-audit.md](../../Docs/52-validation-accuracy-checkpoint-audit.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P40 Latest eight-model paired RGB/MS retraining

Retrain updated RGB/MS bases on the same data stream and retain both validation checkpoint policies.

[54-eight-model-latest-retraining-plan.md](../../Docs/54-eight-model-latest-retraining-plan.md) · [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md)

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-631767e8af9ec181 | segformer-b3-ms-s42 | training_run | completed | 60.0 | 27900 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-ddbb0a8f2873c16d | segformer-b3-rgb-s42 | training_run | completed | 60.0 | 27900 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-a9174676d2b56642 | unet-mff-se-ms-s42 | training_run | completed | 60.0 | 27900 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-93e66787b7d94cb6 | unet-mff-se-rgb-s42 | training_run | completed | 60.0 | 27900 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-2efbdf80e00587e6 | unet-ms-s42 | training_run | completed | 60.0 | 27900 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-e66a14cb51de06bf | unet-rgb-s42 | training_run | completed | 60.0 | 27900 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-7de44853671109de | unet-se-ms-s42 | training_run | completed | 60.0 | 27900 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-94ad6412bc964580 | unet-se-rgb-s42 | training_run | completed | 60.0 | 27900 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-2c6ab8b3a3803c17 | segformer-b3-ms-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-d7c70885b2189d4f | segformer-b3-rgb-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-0ba7604f0b45df2e | unet-mff-se-ms-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-74d9ac52218d803f | unet-mff-se-rgb-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-395cf3b1b82f5cbe | unet-ms-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-8fb3a2f6362c36be | unet-rgb-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-3d8347950797db2d | unet-se-ms-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |
| AFW-c1fac28c4a3cd9b0 | unet-se-rgb-s42 | diagnostic_attempt | completed | 0.004301075268817204 | 2 | [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) |

### P41 Eight-model regional oracle diagnostics

[56-eight-model-oracle-and-regional-analysis.md](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P42 Technical data flow and patch-size notes

This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.

### P43 Supplemental saved legacy architecture attempts

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-226ec59909328a1f | matrix_fp32_seed123_20260821_113205 | training_run | validation_logged_completion_unverified | 60 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-3a855aabadd986cc | unet_se_ms_s42 | training_run | validation_logged_completion_unverified | 13 | 30680.0 | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-fa7f91ef14392998 | matrix_fp32_seed042_20260918_222412 | training_run | validation_logged_completion_unverified | 60 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-4493f57a6395a343 | clip0p5_fp32_seed042_20260924_014208 | training_run | validation_logged_completion_unverified | 11 | 25960.0 | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-84c4c63a81153813 | corrected_unet_ms_fp32_seed042_20260922_1605b | training_run | validation_logged_completion_unverified | 60 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-7f5176511d925829 | unet_ms_s42 | planned_or_config_only | no_execution_evidence |  |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-3dec3553952fe6f6 | unet_ms_s42_complete | training_run | validation_logged_completion_unverified | 25 | 59000.0 | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-7ac2e46d3a8ba9ee | 0727_090037 | training_run | startup_outcome_unverified |  |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-2fc990e31b033e8f | 0726_174130 | training_run | validation_logged_completion_unverified | 60 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-37ce3f21e2ce568f | 0723_200724 | training_run | validation_logged_completion_unverified | 18 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-5333ada8c1a031c0 | 0727_203714 | training_run | validation_logged_completion_unverified | 60 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-3fe9521d57a8fa97 | 0723_200710 | training_run | startup_outcome_unverified |  |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-d3b0842d5952e0f0 | 0727_082853 | training_run | validation_logged_completion_unverified | 1 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-a3d5a196ada409e8 | 0727_062006 | training_run | validation_logged_completion_unverified | 60 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-9ebae3b211f3ed96 | 0723_200646 | training_run | validation_logged_completion_unverified | 22 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-66f4ed12a9772624 | 0726_173926 | training_run | validation_logged_completion_unverified | 60 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-a2239ae619d73dd1 | 0728_163319 | training_run | validation_logged_completion_unverified | 22 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-062a530502281fba | 0729_205756 | training_run | validation_logged_completion_unverified | 28 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-3a845c79a6bf3ee8 | 0729_221822 | training_run | validation_logged_completion_unverified | 50 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-456f42bebc27849f | 0726_174147 | training_run | validation_logged_completion_unverified | 60 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-739a2759ad2863d5 | 0723_054418 | training_run | validation_logged_completion_unverified | 60 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-6f3716516a9f2eae | matrix_fp32_seed042_20260820_065515 | training_run | validation_logged_completion_unverified | 35 |  | [README.md](../../saved/experiments_3seeds/README.md) |
| AFW-88bb08fd70884f1d | matrix_fp32_seed042_20260820_070040 | training_run | validation_logged_completion_unverified | 40 |  | [README.md](../../saved/experiments_3seeds/README.md) |

### P44 Supplemental saved large-data attempts

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-5605b08ec711e3ae | bigdata_fp32_seed123_20260823_123037 | training_run | startup_outcome_unverified |  |  | [README.md](../../saved/experiments_big_dataset/README.md) |
| AFW-a7aa937e49da6886 | bigdata_fp32_seed123_20260823_124105 | training_run | validation_logged_completion_unverified | 17 |  | [README.md](../../saved/experiments_big_dataset/README.md) |
| AFW-39e282601cfb9f52 | bigdata_fp32_unet_ms_seed042_20260919_113532 | training_run | validation_logged_completion_unverified | 54 |  | [README.md](../../saved/experiments_big_dataset/README.md) |
| AFW-25f4c4a3233c4170 | bigdata_fp32_seed123_20260823_123032 | training_run | validation_logged_completion_unverified | 36 |  | [README.md](../../saved/experiments_big_dataset/README.md) |

### P45 Supplemental saved normalization and corrected protocol attempts

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-6ee86a9ecd5b3d84 | normmask_fp32_seed042_20260922_001600Z | training_run | validation_logged_completion_unverified | 60 |  | [training_log.txt](../../saved/corrected_protocol/models/Landsat8_UNetMFFSE_MS_Normalized_Masked/UNetMFFSE/normmask_fp32_seed042_20260922_001600Z/training_log.txt) |
| AFW-59e0f80ed1176620 | dropout06_fp32_seed042_20260922_114058Z | training_run | validation_logged_completion_unverified | 31 |  | [training_log.txt](../../saved/corrected_protocol/models/Landsat8_UNetMFFSE_MS_Normalized_Masked_Dropout06/UNetMFFSE/dropout06_fp32_seed042_20260922_114058Z/training_log.txt) |
| AFW-ac9088a638d322d7 | masked_fp32_seed042_20260920_083739 | training_run | validation_logged_completion_unverified | 60 |  | [masked_fp32_seed042_20260920_083739_new_eval.md](../../saved/corrected_protocol/evaluations/masked_fp32_seed042_20260920_083739_new_eval.md) |
| AFW-0e999049a2bf934c | normalized_fp32_seed042_20260919_054303 | training_run | validation_logged_completion_unverified | 60 |  | [training_log.txt](../../saved/normalization_benchmarks/models/Landsat8_UNet_MS_Normalized/UNet/normalized_fp32_seed042_20260919_054303/training_log.txt) |

### P46 Supplemental saved precision benchmark attempts

| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |
| --- | --- | --- | --- | ---: | ---: | --- |
| AFW-39720138c1909985 | bigdata_full60_bf16_seed123_20260828 | training_run | interrupted |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_bigdata_full60_bf16_20260828_202958/RESULTS.md) |
| AFW-1f50a9fbdffa104f | bigdata_full60_bf16_seed123_20260828_231941 | training_run | validation_logged_completion_unverified | 28 |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_bigdata_full60_bf16_20260828_202958/RESULTS.md) |
| AFW-037eb6c5f899a5a1 | bigdata_full60_fp16_seed123_20260828 | training_run | numerical_integrity_failure; interrupted | 1 |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_bigdata_full60_fp16_20260828_103959/RESULTS.md) |
| AFW-950d1ab943e2007e | full60_fp16_seed123_20260828 | training_run | interrupted |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_full60_fp16_20260828_100816/RESULTS.md) |
| AFW-c686643d2b2d0849 | full60_fp16_seed123 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/RESULTS.md) |
| AFW-29d83b378962a711 | full60_fp16_seed42 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/RESULTS.md) |
| AFW-2d9d4b705f196e0c | full60_fp16_seed456 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/RESULTS.md) |
| AFW-7d28fca48ff50b9a | full60_fp32_seed123 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/RESULTS.md) |
| AFW-7eb7f179bd9f97b5 | full60_fp32_seed42 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/RESULTS.md) |
| AFW-0aec50413290b24a | full60_fp32_seed456 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/RESULTS.md) |
| AFW-fae5b6df706e901f | pilot5_fp16_seed123 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/RESULTS.md) |
| AFW-e7f2291b901da987 | pilot5_fp32_seed123 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/RESULTS.md) |
| AFW-b2cc85fc6308e1b5 | full60_fp16_seed123 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/RESULTS.md) |
| AFW-4ac2c7ababc39349 | full60_fp16_seed42 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/RESULTS.md) |
| AFW-6751430473c1c956 | full60_fp16_seed456 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/RESULTS.md) |
| AFW-556292fa5e810b2c | full60_fp32_seed123 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/RESULTS.md) |
| AFW-bc54d176d93e78ca | full60_fp32_seed42 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/RESULTS.md) |
| AFW-73dcc819c17506d7 | full60_fp32_seed456 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/RESULTS.md) |
| AFW-64c1345fb89676f1 | pilot5_fp16_seed123 | planned_or_config_only | no_execution_evidence |  |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/RESULTS.md) |
| AFW-fc6d3d8f5fe6da5f | pilot5_fp32_seed123 | training_run | interrupted | 2 |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/RESULTS.md) |
| AFW-d4f4f63fff86c3cf | short2_fp16_seed123 | training_run | completed | 2 |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_short2_20260828_090151/RESULTS.md) |
| AFW-5388a3893205900c | short2_bf16_seed123 | training_run | completed | 2 |  | [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_short2_bf16_20260828_100816/RESULTS.md) |

## Completeness audit

All numbered files are mapped to at least one work package. Each retained model-directory configuration has one registry record. The unified audit inventory resolves to existing registry rows, including Model69. Each row has a resolvable original documentation link. Duplicate launcher configs and checkpoint backups were reconciled with their originating run. The original reports and notes passed a byte-hash preservation check.

### Documentation checklist

| Source | Contents reviewed |
| --- | --- |
| [1-experiment-history-and-current-assessment.md](../../Docs/1-experiment-history-and-current-assessment.md) | P01 |
| [10-first-frozen-unet-recipe.md](../../Docs/10-first-frozen-unet-recipe.md) | P08 |
| [11-learning-rate-and-weighting-test-results.md](../../Docs/11-learning-rate-and-weighting-test-results.md) | P07, P08 |
| [12-small-dataset-architecture-protocol.md](../../Docs/12-small-dataset-architecture-protocol.md) | P09 |
| [13-small-dataset-architecture-results.md](../../Docs/13-small-dataset-architecture-results.md) | P09 |
| [14-small-dataset-architecture-comparison-snapshot.md](../../Docs/14-small-dataset-architecture-comparison-snapshot.md) | P09 |
| [15-first-five-diagnostics-protocol.md](../../Docs/15-first-five-diagnostics-protocol.md) | P10 |
| [16-first-five-diagnostics-and-pr-curves.md](../../Docs/16-first-five-diagnostics-and-pr-curves.md) | P10 |
| [17-experiment-a-early-step-validation.md](../../Docs/17-experiment-a-early-step-validation.md) | P11 |
| [18-experiment-a-test-results.md](../../Docs/18-experiment-a-test-results.md) | P11 |
| [19-superseded-experiment-b-preflight.md](../../Docs/19-superseded-experiment-b-preflight.md) | P12 |
| [2-original-small-dataset-memorization.md](../../Docs/2-original-small-dataset-memorization.md) | P02 |
| [20-superseded-experiment-b-wrong-split.md](../../Docs/20-superseded-experiment-b-wrong-split.md) | P12 |
| [21-leakfree-experiment-b-preflight.md](../../Docs/21-leakfree-experiment-b-preflight.md) | P13 |
| [22-leakfree-experiment-b-results.md](../../Docs/22-leakfree-experiment-b-results.md) | P13, P14 |
| [23-large-dataset-architecture-diagnostics.md](../../Docs/23-large-dataset-architecture-diagnostics.md) | P14 |
| [24-shared-error-inspection-notes.md](../../Docs/24-shared-error-inspection-notes.md) | P14 |
| [25-dropout-followup-results.md](../../Docs/25-dropout-followup-results.md) | P15 |
| [26-mff-se-investigation-plan.md](../../Docs/26-mff-se-investigation-plan.md) | P16 |
| [27-regional-imagery-and-mask-audit.md](../../Docs/27-regional-imagery-and-mask-audit.md) | P16 |
| [28-regional-source-provenance-followup.md](../../Docs/28-regional-source-provenance-followup.md) | P16 |
| [29-tiny-data-fitting-diagnostic.md](../../Docs/29-tiny-data-fitting-diagnostic.md) | P17 |
| [3-sampling-ablation-protocol.md](../../Docs/3-sampling-ablation-protocol.md) | P03 |
| [30-large-dataset-validation-pr-analysis.md](../../Docs/30-large-dataset-validation-pr-analysis.md) | P18 |
| [31-mff-se-iteration-decision-log.md](../../Docs/31-mff-se-iteration-decision-log.md) | P19, P20, P21, P22, P23, P24 |
| [32-mff-se-descriptive-test-comparison.md](../../Docs/32-mff-se-descriptive-test-comparison.md) | P25 |
| [33-mff-se-investigation-conclusion.md](../../Docs/33-mff-se-investigation-conclusion.md) | P25 |
| [34-mff-se-complete-investigation.md](../../Docs/34-mff-se-complete-investigation.md) | P19, P20, P21, P22, P23, P24, P25 |
| [35-rgb-ms-and-segformer-b3-results.md](../../Docs/35-rgb-ms-and-segformer-b3-results.md) | P26, P27 |
| [36-rgb-ms-shared-error-diagnostics.md](../../Docs/36-rgb-ms-shared-error-diagnostics.md) | P26, P27 |
| [37-unified-audit-checkpoint-inventory.md](../../Docs/37-unified-audit-checkpoint-inventory.md) | P28 |
| [38-model69-training-provenance.md](../../Docs/38-model69-training-provenance.md) | P28 |
| [39-image-quality-proxy-definitions.md](../../Docs/39-image-quality-proxy-definitions.md) | P28 |
| [4-initial-sampling-run.md](../../Docs/4-initial-sampling-run.md) | P03 |
| [40-raw-input-validity-definitions.md](../../Docs/40-raw-input-validity-definitions.md) | P28 |
| [41-small-large-membership-and-provenance.md](../../Docs/41-small-large-membership-and-provenance.md) | P28 |
| [42-unified-cross-model-failure-audit.md](../../Docs/42-unified-cross-model-failure-audit.md) | P29 |
| [43-training-pipeline-audit.md](../../Docs/43-training-pipeline-audit.md) | P30 |
| [44-paired-depth-60-epoch-protocol.md](../../Docs/44-paired-depth-60-epoch-protocol.md) | P31 |
| [45-paired-depth-60-epoch-results.md](../../Docs/45-paired-depth-60-epoch-results.md) | P31 |
| [46-paired-depth-monitoring-and-followup-plan.md](../../Docs/46-paired-depth-monitoring-and-followup-plan.md) | P32 |
| [47-paired-depth-followup-analysis.md](../../Docs/47-paired-depth-followup-analysis.md) | P32 |
| [48-segformer-optimization-plan.md](../../Docs/48-segformer-optimization-plan.md) | P33, P34, P35, P36, P37 |
| [49-segformer-optimization-runbook.md](../../Docs/49-segformer-optimization-runbook.md) | P34, P35, P37 |
| [5-random-crop-sampling-results.md](../../Docs/5-random-crop-sampling-results.md) | P04 |
| [50-segformer-optimization-results.md](../../Docs/50-segformer-optimization-results.md) | P33, P34, P35, P36, P37 |
| [51-segformer-frozen-test-comparison.md](../../Docs/51-segformer-frozen-test-comparison.md) | P38 |
| [52-validation-accuracy-checkpoint-audit.md](../../Docs/52-validation-accuracy-checkpoint-audit.md) | P39 |
| [53-experiment-figure-atlas.md](../../Docs/53-experiment-figure-atlas.md) | P01 |
| [54-eight-model-latest-retraining-plan.md](../../Docs/54-eight-model-latest-retraining-plan.md) | P40 |
| [55-eight-model-latest-retraining-results.md](../../Docs/55-eight-model-latest-retraining-results.md) | P40 |
| [56-eight-model-oracle-and-regional-analysis.md](../../Docs/56-eight-model-oracle-and-regional-analysis.md) | P41 |
| [6-dense-baseline-patience-20.md](../../Docs/6-dense-baseline-patience-20.md) | P05 |
| [7-sampling-test-and-model69-comparison.md](../../Docs/7-sampling-test-and-model69-comparison.md) | P06 |
| [8-learning-rate-and-weighting-protocol.md](../../Docs/8-learning-rate-and-weighting-protocol.md) | P07, P08 |
| [9-learning-rate-and-weighting-results.md](../../Docs/9-learning-rate-and-weighting-results.md) | P07, P08 |
| [data_flow_analysis.md](../../Docs/data_flow_analysis.md) | P42 technical context |
| [segformer_128x128_analysis.md](../../Docs/segformer_128x128_analysis.md) | P42 technical context |

### Preserved original reports

- [README.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/architecture-diagnostics-first5/README.txt)
- [architecture_diagnostics.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/architecture-diagnostics-first5/results/architecture_diagnostics.txt)
- [ARCHITECTURE_COMPARISON.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/architecture-ms-final/ARCHITECTURE_COMPARISON.txt)
- [README.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/architecture-ms-final/README.txt)
- [SUMMARY.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/architecture-ms-final/SUMMARY.txt)
- [SUMMARY.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/baseline-p20/SUMMARY.txt)
- [experiment_A_summary.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-A-early-step/experiment_A_summary.txt)
- [test_report.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-A-early-step/held-out-test/test_report.txt)
- [experiment_B_preflight.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset/experiment_B_preflight.txt)
- [SUPERSEDED.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset/SUPERSEDED.txt)
- [audit.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit.txt)
- [audit_provenance.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit_provenance.txt)
- [conclusion.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/conclusion.txt)
- [iterations.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/iterations.txt)
- [pr_analysis.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/pr_analysis.txt)
- [REPORT.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/REPORT.txt)
- [report_intro.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/report_intro.txt)
- [RESULTS.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/test-report/RESULTS.txt)
- [tiny_fit.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny_fit.txt)
- [followup_report.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/followup_report.txt)
- [inspection_notes.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/inspection_notes.txt)
- [REPORT.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/REPORT.txt)
- [experiment_B_preflight.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/experiment_B_preflight.txt)
- [experiment_B_summary.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/experiment_B_summary.txt)
- [FOLLOWUP_ANALYSIS.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/FOLLOWUP_ANALYSIS.txt)
- [MONITOR_PLAN.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/MONITOR_PLAN.txt)
- [README.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/README.txt)
- [REPORT.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/REPORT.txt)
- [DIAGNOSTICS.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/DIAGNOSTICS.txt)
- [REPORT.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/rgb-segformer/REPORT.txt)
- [PLAN.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/PLAN.txt)
- [README.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/README.txt)
- [REPORT.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/REPORT.txt)
- [RESULTS.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison/RESULTS.txt)
- [VAL_ACCURACY_SELECTION.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/test-comparison/VAL_ACCURACY_SELECTION.txt)
- [SUMMARY.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/max-sampling-p50/SUMMARY.txt)
- [RESULTS.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/max-sampling-p50/test-comparison/RESULTS.txt)
- [FINAL_PROTOCOL.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/protocol-lr-weighting-p10/FINAL_PROTOCOL.txt)
- [README.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/protocol-lr-weighting-p10/README.txt)
- [SUMMARY.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/protocol-lr-weighting-p10/SUMMARY.txt)
- [TEST_RESULTS.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/protocol-lr-weighting-p10/TEST_RESULTS.txt)
- [README.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/README.txt)
- [SUMMARY.txt](../../Docs/assets/report-sources/Ablations/Sampling-Strategy/SUMMARY.txt)
- [image_quality_notes.txt](../../Docs/assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/image_quality_notes.txt)
- [INVENTORY.txt](../../Docs/assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/INVENTORY.txt)
- [model69_provenance.txt](../../Docs/assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/model69_provenance.txt)
- [provenance_findings.txt](../../Docs/assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/provenance_findings.txt)
- [raw_input_notes.txt](../../Docs/assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/raw_input_notes.txt)
- [REPORT.txt](../../Docs/assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/REPORT.txt)
- [TRAINING_PIPELINE_AUDIT.txt](../../Docs/assets/report-sources/analysis/unified_failure_audit/20261018T204448Z/TRAINING_PIPELINE_AUDIT.txt)

### Supplemental saved reports

- [masked_fp32_seed042_20260920_083739_new_eval.md](../../saved/corrected_protocol/evaluations/masked_fp32_seed042_20260920_083739_new_eval.md)
- [README.md](../../saved/experiments_3seeds/README.md)
- [split_non_overlap_audit_20260919.md](../../saved/experiments_big_dataset/audits/split_non_overlap_audit_20260919.md)
- [README.md](../../saved/experiments_big_dataset/README.md)
- [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_bigdata_full60_bf16_20260828_202958/RESULTS.md)
- [STEPS.md](../../saved/precision_benchmarks/campaigns/amp_bigdata_full60_bf16_20260828_202958/STEPS.md)
- [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_bigdata_full60_fp16_20260828_103959/RESULTS.md)
- [STEPS.md](../../saved/precision_benchmarks/campaigns/amp_bigdata_full60_fp16_20260828_103959/STEPS.md)
- [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_full60_fp16_20260828_100816/RESULTS.md)
- [STEPS.md](../../saved/precision_benchmarks/campaigns/amp_full60_fp16_20260828_100816/STEPS.md)
- [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/RESULTS.md)
- [STEPS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235000/STEPS.md)
- [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/RESULTS.md)
- [STEPS.md](../../saved/precision_benchmarks/campaigns/amp_rigorous_20260827_235921/STEPS.md)
- [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_short2_20260828_090151/RESULTS.md)
- [STEPS.md](../../saved/precision_benchmarks/campaigns/amp_short2_20260828_090151/STEPS.md)
- [RESULTS.md](../../saved/precision_benchmarks/campaigns/amp_short2_bf16_20260828_100816/RESULTS.md)
- [STEPS.md](../../saved/precision_benchmarks/campaigns/amp_short2_bf16_20260828_100816/STEPS.md)

## Phase 6 retrospective probes

The original 184-row historical inventory above is preserved. Eight additional rows P6-01–P6-08 are CPU-only analysis probes appended to the [combined CSV](experiment_registry.csv), for 192 entries total. They are distinct from training and confirmatory experiments. All source hashes, method configs, evidence tables and costs are in the [Phase 6 probe registry](../06_hypothesis_validation/empirical_evidence_registry.csv) and [results](../06_hypothesis_validation/empirical_probe_results.md). The historical builder regenerates the original inventory. After rebuilding, run the [idempotent Phase 6 append script](../06_hypothesis_validation/scripts/register_probes.py) to restore the probe rows.

## Track A extension

Six [retrospective statistical experiments](../08_track_a/track_a_registry.csv) were executed and appended to the machine-readable registry. These are separate from the historical training and Phase 6 probe counts. [Track A report](../08_track_a/track_a_report.md)
