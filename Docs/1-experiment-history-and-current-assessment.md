# 1. Experiment history and current assessment

**Documentation consolidated: 2026-10-28.** Start here, then read the numbered chapters in order. This collection begins with the original small-dataset memorization problem and follows the decisions through sampling, protocol selection, the larger split, architecture diagnostics, the pipeline audit and SegFormer tuning.

## Where we stand

- The original 60-epoch small-data run showed improving training metrics while validation loss worsened. One dense epoch already represented 2,360 updates and 75,520 overlapping crop exposures; “epoch 1” was not one view of each source.
- Reducing crop density did not remove the late train–validation gap. Random-16 was a useful sampling choice, not a demonstrated cure for memorization.
- Moderate Forest weighting improved recall on the small validation set, with a precision and nonforest-recall cost. Lower LRs did not win that protocol search.
- On the larger frozen split, useful checkpoints occurred much later than epoch 1. Vanilla remained competitive with SE/MFF+SE. These experiments do not establish that the dataset or any architecture has reached an irreducible ceiling.
- The pipeline audit found comparison confounds and a weak deepest MFF output route, but no demonstrated loss/label/gradient bug explaining the plateau. Later paired training showed that MFF+SE reached useful IoU sooner without attaining a higher observed peak, and deep encoder information still mattered through other routes.
- SegFormer tuning produced modest differences. Across 13 minimum-validation-loss checkpoints, the highest measured test accuracy was 81.09% for MS RGB-preserving initialization. Its Forest recall was lower than the MS reference. This is not the maximum test accuracy over all epochs.
- Maximum-validation-accuracy epoch weights were not retained for any of the 13 SegFormer trials. Their test scores remain unknown. The MS 60-epoch confirmation and the paired SE-only/MFF-only controls remain incomplete.

## Read results with the correct scope

| Distinction | What this archive means |
| --- | --- |
| Validation versus test | Checkpoints and tuning decisions use the documented validation policy. Subsequent test tables are descriptive. Test accuracy is never substituted for validation accuracy. |
| Historical small collection versus larger split | Small-test evaluation of larger-trained models **had leakage**. Corrected membership is 7 large-train, 13 large-validation and 17 large-test sources. Earlier 28/5/4 counts are superseded. Model69 training exposure is unknown. |
| Dense stride 8 versus complete-tile evaluation | Historical dense origins end at 120 and repeatedly count central pixels. Complete coverage uses four quadrants at origins 0/128, counting every source pixel once. Their metrics must not be mixed. |
| Epoch definitions | Small dense reference: 2,360 updates/epoch; random sampling cycles were shorter. Larger-data reporting interval: 465 updates; a Random-16 sampling cycle is 464.5 batches and streams across full batches. Compare updates/exposures as well as epochs. |
| Train metrics | Online augmented/dropout minibatch metrics differ from evaluation-mode unique-source train metrics. Only the latter supports a direct comparison under matched inference conditions. |
| Protocol stages | The first frozen small-data recipe used dense stride 8. Experiment A/B and later paired work used Random-16. SegFormer additionally used its own pretrained-encoder optimizer/schedule. There was no single unchanged recipe across the whole history. |
| Negative experiments | A negative tested intervention narrows that hypothesis. It does not prove incorrect annotations, unused network depth, or an irreducible generalization ceiling. |
| Old plans and live wording | The original reports are preserved. The conclusion at the top of each chapter supplies retrospective status; a planned matrix is not a completed matrix. |

## Chronological investigation and decision chain

| Period / chapters | Question and observation | Decision that followed |
| --- | --- | --- |
| Oct 3–7 · [2–7](2-original-small-dataset-memorization.md) | Dense crops memorized quickly; Random-16 improved its selected validation score modestly but gaps persisted. | Test LR/weighting and disambiguate epoch/update budgets. |
| Oct 8–9 · [8–11](8-learning-rate-and-weighting-protocol.md) | Lower LR reduced Forest recall; W1 improved recall/F1 at a precision cost. | Freeze LR 3e-4/W1 for the first UNet-family matrix. |
| Oct 11–12 · [12–16](12-small-dataset-architecture-protocol.md) | Added blocks did not consistently improve the small-data results. | Audit PR behavior, TensorBoard and checkpoint selection. |
| Oct 12 · [17–18](17-experiment-a-early-step-validation.md) | Loss optima could occur before one dense budget epoch; IoU optima differed. | Measure early steps explicitly and evaluate the larger requested split. |
| Oct 12 · [19–20](19-superseded-experiment-b-preflight.md) | Initial larger-data jobs used the wrong split directory. | Exclude those runs and restart on the specified leak-free manifest. |
| Oct 12–17 · [21–25](21-leakfree-experiment-b-preflight.md) | Larger runs improved past epoch 1; stock blocks remained close to or below Vanilla. Saved validation scores reproduced. | Inspect shared failures and test one dropout intervention. |
| Oct 17–18 · [26–34](26-mff-se-investigation-plan.md) | Tiny fitting worked; provenance remained unresolved; architecture/augmentation pilots did not deliver a qualifying replicated gain. | Reproduce RGB/MS and audit shared cross-model errors. |
| Oct 18 · [35–36](35-rgb-ms-and-segformer-b3-results.md) | Partial RGB/MS/SegFormer matrix yielded no clear broad improvement. | Pause training and conduct the unified audit. |
| Oct 18–20 · [37–43](37-unified-audit-checkpoint-inventory.md) | Aligned-pixel reproduction, leakage counts, design confounds and deep-route sensitivity were measured. | Use canonical shared weights, identical inputs, full-width skips, matched SE and full 60-epoch runs. |
| Oct 20–21 · [44–47](44-paired-depth-60-epoch-protocol.md) | MFF+SE reached useful IoU earlier; Vanilla had a higher observed peak; full training retained the same loss-selected epochs as patience-10 replay. | Separate MFF/SE effects; controls were paused when priority shifted to SegFormer. |
| Oct 21–25 · [48–52](48-segformer-optimization-plan.md) | Thirteen screens completed, RGB reference reached 60, then a scheduler check stopped the queue. Descriptive tests showed only modest changes. | Preserve actual budgets and record the missing maximum-validation-accuracy checkpoints. |

Dates follow experiment periods and recorded decision logs, not file modification times. Reports that accumulated later sections remain beside their original experiment; supplemental notes follow their parent study. The unified-audit folder name uses a UTC timestamp. The ordering is the investigation sequence, not an assertion of exact local start times.

## Full chapter index

| # | Period | Document |
| --- | --- | --- |
| 2 | Oct 3 | [Original small-dataset memorization](2-original-small-dataset-memorization.md) |
| 3 | 2026-10-04 | [Sampling ablation protocol](3-sampling-ablation-protocol.md) |
| 4 | 2026-10-04 | [Initial interrupted sampling run](4-initial-sampling-run.md) |
| 5 | 2026-10-04–06 | [Random-32, Random-16 and Random-8 results](5-random-crop-sampling-results.md) |
| 6 | 2026-10-06–07 | [Dense baseline with patience 20](6-dense-baseline-patience-20.md) |
| 7 | 2026-10-06–07 | [Sampling test protocols and Model69 comparison](7-sampling-test-and-model69-comparison.md) |
| 8 | 2026-10-08 | [Learning-rate and class-weighting protocol](8-learning-rate-and-weighting-protocol.md) |
| 9 | 2026-10-08–09 | [Learning-rate and class-weighting results](9-learning-rate-and-weighting-results.md) |
| 10 | 2026-10-09 | [First frozen UNet-family recipe](10-first-frozen-unet-recipe.md) |
| 11 | 2026-10-09 | [Protocol ablation descriptive test results](11-learning-rate-and-weighting-test-results.md) |
| 12 | 2026-10-11 | [Small-dataset MS architecture protocol](12-small-dataset-architecture-protocol.md) |
| 13 | 2026-10-11–12 | [Small-dataset MS architecture results](13-small-dataset-architecture-results.md) |
| 14 | 2026-10-11 | [Small-dataset architecture comparison snapshot](14-small-dataset-architecture-comparison-snapshot.md) |
| 15 | 2026-10-12 | [First-five architecture diagnostics protocol](15-first-five-diagnostics-protocol.md) |
| 16 | 2026-10-12 | [First-five diagnostics and precision–recall curves](16-first-five-diagnostics-and-pr-curves.md) |
| 17 | 2026-10-12 | [Experiment A: early-step validation](17-experiment-a-early-step-validation.md) |
| 18 | 2026-10-12 | [Experiment A: descriptive held-out test results](18-experiment-a-test-results.md) |
| 19 | 2026-10-12 | [Superseded Experiment B preflight](19-superseded-experiment-b-preflight.md) |
| 20 | 2026-10-12 | [Experiment B wrong-split run exclusion](20-superseded-experiment-b-wrong-split.md) |
| 21 | 2026-10-12 | [Larger leak-free Experiment B preflight](21-leakfree-experiment-b-preflight.md) |
| 22 | 2026-10-12–17 | [Larger leak-free Experiment B results](22-leakfree-experiment-b-results.md) |
| 23 | 2026-10-17 | [Larger-dataset architecture diagnostics](23-large-dataset-architecture-diagnostics.md) |
| 24 | 2026-10-17 | [Shared-error inspection and checkpoint reproduction](24-shared-error-inspection-notes.md) |
| 25 | 2026-10-17 | [Targeted dropout 0.6 versus 0.2 follow-up](25-dropout-followup-results.md) |
| 26 | 2026-10-17 | [MFF+SE improvement investigation plan](26-mff-se-investigation-plan.md) |
| 27 | 2026-10-17 | [Karak, Hangu and Kohistan imagery/mask audit](27-regional-imagery-and-mask-audit.md) |
| 28 | 2026-10-17 | [Regional source-provenance follow-up](28-regional-source-provenance-followup.md) |
| 29 | 2026-10-17 | [Tiny-data fitting diagnostic](29-tiny-data-fitting-diagnostic.md) |
| 30 | 2026-10-17 | [Larger-dataset validation precision–recall analysis](30-large-dataset-validation-pr-analysis.md) |
| 31 | 2026-10-17–18 | [MFF+SE iteration decision log](31-mff-se-iteration-decision-log.md) |
| 32 | 2026-10-18 | [MFF+SE investigation descriptive test comparison](32-mff-se-descriptive-test-comparison.md) |
| 33 | 2026-10-18 | [MFF+SE investigation conclusion](33-mff-se-investigation-conclusion.md) |
| 34 | 2026-10-17–18 | [Complete MFF+SE improvement investigation](34-mff-se-complete-investigation.md) |
| 35 | 2026-10-18 | [RGB/MS UNet-family and SegFormer B3 results](35-rgb-ms-and-segformer-b3-results.md) |
| 36 | 2026-10-18 | [RGB/MS shared errors and PR diagnostics](36-rgb-ms-shared-error-diagnostics.md) |
| 37 | 2026-10-18 | [Unified failure audit checkpoint inventory](37-unified-audit-checkpoint-inventory.md) |
| 38 | 2026-10-18–19 | [Model69 training-provenance limitations](38-model69-training-provenance.md) |
| 39 | 2026-10-18–19 | [Image-quality proxy definitions](39-image-quality-proxy-definitions.md) |
| 40 | 2026-10-18–19 | [Raw-input validity definitions](40-raw-input-validity-definitions.md) |
| 41 | 2026-10-18–19 | [Corrected small/large membership and provenance](41-small-large-membership-and-provenance.md) |
| 42 | 2026-10-18–20 | [Unified cross-model failure audit](42-unified-cross-model-failure-audit.md) |
| 43 | 2026-10-20 | [Training-pipeline audit and paired-comparison design](43-training-pipeline-audit.md) |
| 44 | 2026-10-20 | [Paired depth experiment: 60-epoch protocol](44-paired-depth-60-epoch-protocol.md) |
| 45 | 2026-10-20–21 | [Paired Vanilla versus full-width MFF+SE results](45-paired-depth-60-epoch-results.md) |
| 46 | 2026-10-20–21 | [Paired-depth monitoring and follow-up routing](46-paired-depth-monitoring-and-followup-plan.md) |
| 47 | 2026-10-21 | [Paired-depth interpretation and factorial follow-ups](47-paired-depth-followup-analysis.md) |
| 48 | 2026-10-21 | [SegFormer B3 optimization plan](48-segformer-optimization-plan.md) |
| 49 | 2026-10-21–22 | [SegFormer optimization runbook and queue repair](49-segformer-optimization-runbook.md) |
| 50 | 2026-10-21–22 | [SegFormer optimization results and actual run status](50-segformer-optimization-results.md) |
| 51 | 2026-10-25 | [SegFormer optimization frozen test comparison](51-segformer-frozen-test-comparison.md) |
| 52 | 2026-10-25 | [Maximum-validation-accuracy checkpoint availability](52-validation-accuracy-checkpoint-audit.md) |
| 53 | Figure appendix | [Complete saved-figure atlas](53-experiment-figure-atlas.md) |

## Preservation and reproducibility

All 50 Markdown reports/notes from the two requested experiment trees were moved here. Their original text is retained under `assets/report-sources/` with SHA-256 hashes in [document_manifest.json](document_manifest.json). Figures are copied under `assets/` with original directory structure; original run outputs, checkpoints, CSVs, configs, image galleries and provenance snapshots remain at their experiment paths and are linked from the chapters. No training or test inference was launched for this documentation task.

The two pre-existing technical reference notes in `Docs/` are outside the moved experiment collection and remain available: [data flow](data_flow_analysis.md) and [SegFormer patch-size notes](segformer_128x128_analysis.md). They are background notes, not experimental evidence.

To republish reports recreated by future generators, run `python Docs/tools/organize_experiment_reports.py --refresh`, then `python Docs/tools/build_reading_guide.py` and `python Docs/tools/validate_experiment_docs.py`. Historical generator reads can fall back to the preserved source texts. Republish only after an experiment deliberately updates its native report; do not infer that the consolidated archive is a live training dashboard.

## Subsequent experiment — 2026-11-07

A new eight-model seed-42 RGB/MS retraining queue follows the latest supported architecture/optimizer recipes. This is new work after the historical consolidation above; its results are not part of the older oracle scores.

- [54. Eight-model latest-protocol retraining plan](54-eight-model-latest-retraining-plan.md)
- [55. Eight-model latest-protocol live results](55-eight-model-latest-retraining-results.md)

- [56. Eight-model validation/test oracle and regional analysis](56-eight-model-oracle-and-regional-analysis.md)
