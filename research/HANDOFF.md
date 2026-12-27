# AI Forest Watch research handoff

Start here when switching tools or agents. Earlier planning documents retain their historical scope and priorities.

**Track A follow-up:** The author approved execution. See the [approved design](08_track_a/track_a_followup_plan.md) and [execution directory](08_track_a/followup/) for the frozen calibration replay, evaluation logs and final results when available.

**Track B completion update.** All 45 checkpoints now have quadrant and stitched stride-8 evaluations. Use the [completed qualitative and quantitative audit](09_track_b/results_portfolio/QUALITATIVE_AUDIT.md) and [updated presentation](../output/presentations/AI_Forest_Watch_IGARSS_2027_Complete_Track_B.pptx). The earlier run snapshot preserves its original capture state.

## Current IGARSS direction

**Working title** — Regional Recoverability and Geographic Adaptation in Multispectral Forest Segmentation.

Ask when a geographic Forest recall deficit can be recovered by changing the decision threshold at an acceptable false-positive rate (FPR), and when the model needs better score ranking. Compare recall and realized FPR at a threshold fitted elsewhere with the retrospective recall ceiling on the same frozen scores. The ceiling uses evaluation labels. A deployable rule fits on separate calibration sources and must beat equal-information pooling under the same realized FPR constraint.

The existing data are the full evidence base for this submission. Plans to acquire new data are superseded. The existing ForTy/GVFT analysis corroborates threshold-transfer problems on another score product. It does not validate an AFW checkpoint or adaptation rule. Freeze experiments **December 30, 2026**, reserve December 31 for verification, and aim for a draft January 6 and submission January 11. [Four-track roadmap](igarss_2027/regional_recoverability_research_direction.md) · [Venue record](igarss_2027/venue_requirements.md)

| Track | Evidence and status | Next work |
| --- | --- | --- |
| **A · Recoverability and calibration** | A1–A6 complete. Regional differences persisted after prevalence control. Tested local fitting and shrinkage failed the primary joint gain and burden criterion. | Apply the diagnostic to Track B score maps. Test one bounded local cutoff with a pooled fallback and separate calibration and evaluation sources. |
| **B · Geographic generalization** | Original 18-run district matrix and 27-run extension complete, including both test geometries. Matched qualitative audit and tile influence checks complete. | Carry the completed score maps into regional recoverability and limited-label adaptation. |
| **C · Conditional spectral value** | Proposed follow-on. Historical RGB/MS comparisons exist. Dedicated Track C execution was not found. | With compatible cached predictions, test whether spectral inputs raise recall ceilings where thresholding has limited room. Check acquisition, model recipe and support comparability. |
| **D · Usable complementarity** | Proposed follow-on. Historical eight-model oracle, fixed averaging, voting and a frozen confidence probe exist. Dedicated Track D execution was not found. | If time permits, compare inference-time fusion against calibrated single-model and averaging baselines. Include inference cost and keep the oracle as a diagnostic. |

## Findings to carry forward

- The historical registry contains **109 main training records with execution evidence**. Completion and artifact availability vary. MFF+SE and SegFormer did not consistently beat Vanilla UNet. Keep leaked, smaller, source-separated and district-holdout results distinct.
- Track A at a 5% target with two local sources gave recall/FPR of **44.66%/5.26%** for equal-information pooling, **52.29%/14.95%** for local fitting, and **41.40%/5.14%** for primary shrinkage. These are retrospective archive results.
- In the original 18-run stitched pilot, Karak gave **16.62% transferred recall at 0.62% FPR** and a **44.87%** retrospective ceiling at 5% FPR. Hangu gave **33.11% at 3.71% FPR** and a **38.36%** ceiling. Kohistan gave **43.09% at 3.51% FPR** and a **52.79%** ceiling. Each is a mean across two models and three seeds.
- Architecture is a secondary contribution. In Karak seed 42, MFF+SE raised the 5% ceiling by **9.16 percentage points** over Vanilla UNet. Check replication against Vanilla UNet and UNet+SE across matched seeds, districts and budgets. SegFormer uses its own pretrained encoder and optimizer recipe.
- Earlier results motivated purposive selection of Karak and Hangu for contrasting recoverability and Kohistan as a higher-performing reference. Each new model excluded the held filename-district from training, checkpoint selection and calibration. Test support was 66, 40 and 186 tiles respectively. Acquisition footprints and dates remain unverified. Seeds share geographical support. [Fold design](09_track_b/overnight-district-pilot/README.md) · [Provenance audit](09_track_b/verification_and_external_results.md)

## Evidence index

| Need | Start here |
| --- | --- |
| Historical models, configurations, metrics and gaps | [Run registry CSV](01_experiment_registry/experiment_registry.csv) · [Registry guide](01_experiment_registry/experiment_registry.md) · [Missing information](01_experiment_registry/missing_information.md) · [Methodology timeline](01_experiment_registry/methodology_timeline.md) · [Original reports](../Docs/) |
| Historical plots and qualitative analyses | [Research history](briefs/research_history.md) · [Figure atlas](../Docs/53-experiment-figure-atlas.md) · [Shared model errors](../Docs/36-rgb-ms-shared-error-diagnostics.md) · [Imagery and mask audit](../Docs/27-regional-imagery-and-mask-audit.md) · [Eight-model oracle](../Docs/56-eight-model-oracle-and-regional-analysis.md) |
| Why this research direction was chosen | [Results synthesis](02_results_analysis/results_analysis.md) · [Scientific debate synthesis](03_scientific_insights/executive_summary.md) · [Ideas](04_research_ideas/prioritized_idea_backlog.md) · [Cross-field findings](05_cross_field_synthesis/executive_summary.md) · [Stress tests](06_hypothesis_validation/empirical_probe_results.md) · [Decision brief](07_proposal_debate/research_decision_brief.md) · [Transfer reassessment](07_proposal_debate/transferability_reassessment.md) |
| Track A methods and results | [A1–A6 report](08_track_a/track_a_report.md) · [Protocol](08_track_a/protocol.md) · [Tables](08_track_a/tables/) · [Figures](08_track_a/figures/) |
| Track B per-run results and models | [Run snapshot](09_track_b/TRACK_B_RUN_SNAPSHOT.md) · [Pilot stride-8 CSV](09_track_b/overnight-district-pilot/sliding-window/comparison.csv) · [Extension stride-8 CSV](09_track_b/overnight-district-pilot/architecture-extension/sliding-window/comparison.csv) · [Queue status](09_track_b/overnight-district-pilot/architecture-extension/status.json) · [Extension runbook](09_track_b/overnight-district-pilot/architecture-extension/README.md) |
| Track B plots, overlays and external evaluation | [Figures](09_track_b/results_portfolio/figures/) · [Qualitative tile selection](09_track_b/results_portfolio/qualitative_tile_selection.json) · [Figure builder](09_track_b/results_portfolio/build_figures.py) · [External protocol and results](09_track_b/verification_and_external_results.md) |
| Faculty briefing | [PowerPoint](../output/presentations/AI_Forest_Watch_IGARSS_2027.pptx) · [PDF](../output/presentations/AI_Forest_Watch_IGARSS_2027.pdf). The deck shows an earlier dated snapshot. |

## Continue from here

1. Check the queue status, evaluation marker files, process list and GPU. A JSON state of “running” can outlive the worker. See the extension runbook to resume once no other queue is active.
2. The Track B matrix covers five multispectral architectures, three districts and seeds 42, 123 and 2024. Each run directory contains config and logs. The best checkpoint is under its model artifact directory at **checkpoints/best_val_loss.pth**. Use **model_last.pth** to resume. Evaluation markers are **evaluation/operating_points.json** for quadrants and a per-run **.json** under **sliding-window/** for stitched results. The stitched score maps are in the corresponding **-test-maps.npz** files.
3. Keep random-16 training distinct from testing. Quadrant testing uses four disjoint 128-pixel crops per 256-pixel tile. Stitched stride-8 testing averages 289 windows and scores each valid pixel once. Legacy crop pooling weights repeated pixels and omits part of the footprint. [Inference protocol](09_track_b/overnight-district-pilot/sliding-window/README.md)
4. Pair results by district and seed. Keep 5% FPR primary and show sensitivity at 1%, 10% and 20%. Report transferred recall, realized FPR and retrospective ceiling together. Flag budget violations and use source-level influence checks. Extend qualitative analysis to matched gains and failures.
5. Freeze backbones for adaptive thresholding. Fit on separate calibration sources, give baselines the same labels, and report results on already examined data as exploratory. Tracks C and D are optional for this submission.

Antigravity can read this file from the same local workspace. A fresh checkout alone will be incomplete. The audit found research documents and outputs present as local, untracked files. A different workspace needs access to those files and the local datasets, checkpoints and cached predictions it needs to use.
