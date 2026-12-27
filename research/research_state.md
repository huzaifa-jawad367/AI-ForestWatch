# AI-ForestWatch research state

The author approved the [Track A follow-up](08_track_a/track_a_followup_plan.md) on the 45 frozen Track B checkpoints. The [execution record](08_track_a/followup/README.md) has the commands and live log locations. This follow-up keeps the earlier Track A results intact.

Start with the [current research handoff](HANDOFF.md) and [45-job Track B snapshot](09_track_b/TRACK_B_RUN_SNAPSHOT.md). The entries below preserve earlier research decisions and execution updates.

Updated 2026-12-16. Phases 1–7 and the intervening IGARSS publication assessment are complete. The author selected regional recoverability and geographic generalization as the primary IGARSS 2027 direction. Track A A1–A6 is complete. Track B exploratory district-holdout training has been authorized and queued. See the [current research direction](igarss_2027/regional_recoverability_research_direction.md).

## Evidence recovered

- [Phase 1 registry](01_experiment_registry/experiment_registry.md), [machine-readable registry](01_experiment_registry/experiment_registry.csv), [missing information](01_experiment_registry/missing_information.md) and [methodology timeline](01_experiment_registry/methodology_timeline.md) provide run identity and comparability. The historical registry has 184 entries in 46 work packages, plus eight Phase 6 retrospective probes in the central CSV.
- [Phase 2 retrospective](02_results_analysis/results_analysis.md) and [quantitative tables](02_results_analysis/performance_analysis.md) define the historical cohorts, including RGB/MS, model recipe, evaluation geometry and checkpoint policy.
- [Phase 3 summary](03_scientific_insights/executive_summary.md), [independent analyses](03_scientific_insights/independent_analyses.md) and [debate](03_scientific_insights/result_debate.md) record analyst judgments separately from empirical findings.

## Current scientific understanding

The corrected Experiment B archive supports competitive Vanilla performance and small, seed-dependent effects for stock MFF+SE. Full-width MFF+SE reached a useful point earlier under one matched seed without a higher observed Forest IoU peak. Deep encoder information can affect predictions even when one direct fusion route has low hard-output influence. Test accuracy and Forest recall move in opposite directions when the latest checkpoint policy changes. Karak and Hangu show different recoverability under retrospective threshold sweeps. The accuracy-selected oracle's higher aggregate coverage coexists with more Forest pixels missed by all eight models. Exact old small-test exposure invalidates the mixed-exposure cross-collection comparison for larger-trained checkpoints. See the experiment IDs and links in [scientific insights](03_scientific_insights/scientific_insights.md) and [overlooked findings](03_scientific_insights/overlooked_findings.md).

## Questions to carry forward

1. Separate regional operating points, score ordering, prevalence, scene representation and supervision.
2. Determine which shared errors reflect genuinely hard observations, insufficient context or uncertainty in labels.
3. Identify whether model disagreement contains label-independent evidence about correctness.
4. Attribute early trajectory gains and deep-route influence while respecting incomplete matched controls.
5. Separate spatial provenance, inference geometry and modality/initialization effects.

## Context carried into Phase 4

Start with the [opportunity briefs](03_scientific_insights/research_opportunities.md), [prioritized questions](03_scientific_insights/open_research_questions.md), [competing explanations](03_scientific_insights/competing_explanations.md) and [unresolved disagreements](03_scientific_insights/scientific_disagreements.md). Use the registry to trace each claimed result, and preserve the exact-content leakage boundary, threshold/metric choices, and the limits on source/seed independence. Novelty and external benchmark standing need literature verification before any related claim. The Phase 4 ideas are documented below. No proposed experiments have been executed.


## Publication objective and deadlines

The immediate target is one peer-reviewed IGARSS 2027 full paper in Reykjavík, due Jan 11 at 11:59 p.m. Anywhere on Earth. Dec 20 assessment/ideation lock, Jan 2 evidence lock, Jan 6 draft, Jan 7–10 review and preflight, Jan 11 early local submit. JARS remains an option for substantially extended evidence. Two simultaneous conference papers are unwarranted on current support. [Assessment](igarss_2027/executive_summary.md) · [Policies](igarss_2027/multi_publication_strategy.md) · [Roadmap](igarss_2027/sequential_execution_roadmap.md)

## Phase 4 outcome and proposed sequence

Opportunity order O5→O1→O2→O3→O4→O6. Eighteen ideas are cataloged and ranked. For the first paper, source/evaluation eligibility (I01), exact score ordering and grouped threshold transport (I04/I05), then one shared-error panel (I07) form the proposed chain. I02 is a capped fixed-weight geometry fallback. Any claim of independent transfer must recognize checkpoint-selection leakage, earlier test inspection, limited region support and the distinction between source disjointness and geographic independence. [Idea summary](04_research_ideas/executive_summary.md) · [Complete queue](04_research_ideas/prioritized_idea_backlog.md) · [Scouts](04_research_ideas/minimum_viable_investigations.md)

Carry to Phase 5 the clinical calibration/reader validation analogies, selective decision and class-specific candidate coverage, plus representation intervention comparisons. Keep external synthesis and execution subject to approval. [Connections](04_research_ideas/cross_opportunity_connections.md) · [Planning graveyard](04_research_ideas/deferred_and_low_priority_ideas.md)


## Phase 5 cross-field synthesis

All 18 Phase 4 ideas were refined. New proposed analyses are XF01 fixed-policy omission/commission cost break-even and XF02 fixed-support reference-flip tipping point. The former moves ahead of I05 because it has high IGARSS value with frozen counts, even when a regional threshold transfer claim fails. The priority chain is I01 eligibility → I04 ordering and prevalence → XF01 decision trade-off, followed by scoped I05 transfer or I07 supporting errors as appropriate. I02 remains the geometry fallback. Prevalence standardization does not recalibrate scores, a source-disjoint test does not prove geographic transfer, and label perturbation does not infer true annotation error. Laboratory and archived results remain unchanged. [Executive summary](05_cross_field_synthesis/executive_summary.md) · [Current full queue](05_cross_field_synthesis/updated_prioritized_idea_backlog.md) · [Publication implications](05_cross_field_synthesis/publication_contribution_mapping.md)

Phase 6 should stress-test eligibility, selection/calibration dependence, source influence, ratio sensitivity and reference ambiguity plausibility. No new method or experiment was implemented. Review scope and uncertainty before authorizing a study.


## Phase 6 validation and decisions

The [executive summary](06_hypothesis_validation/executive_summary.md), [current idea queue](06_hypothesis_validation/updated_prioritized_idea_backlog.md) and [20-idea matrix](06_hypothesis_validation/hypothesis_validation_matrix.md) supersede earlier planning priorities. Audited same-support pairing and class-dependent checkpoint trade-offs support one bounded IGARSS paper. Fixed legacy weights and Karak influence sensitivity are new useful empirical controls. The largest cost crossing is estimator-sensitive. The new probes add no independent geographic or reference adjudication. Regional policy transfer, learnable routing, causal architecture attribution and intrinsic band value remain distinct, unconfirmed claims. No new empirical graveyard rejection is justified for a whole idea. Preserve Phase 2 rejected hypotheses and keep the challenged fixed-margin rule and broad speed claim as scoped outcomes in the Phase 6 matrix.

Review the [publication case](06_hypothesis_validation/igarss_publication_case.md) and [Phase 7 brief](06_hypothesis_validation/phase_7_review_brief.md) before approving any further work. No reserved data were accessed and no training or fine-tuning took place.


## Phase 7 handoff

Six independent reviewer perspectives, direct challenges and an area-chair synthesis cover all six opportunities and 20 ideas across eight manuscript options. A bounded paired checkpoint audit has the lowest remaining publication burden. Geometry is a conditional alternative. Regional analysis and shared errors can support a focused story where they answer its actual question, while independent geographic results, operational loss claims, routing, mechanism and spectral value require distinct evidence. The eight paired recipes share one seed and archive and preserve the checkpoint/threshold selection and retrospective test-exposure caveat. The literature narrows novelty to a measured paired Landsat decision contrast and its source sensitivity. [Executive summary](07_proposal_debate/executive_summary.md) · [Professor brief](07_proposal_debate/professor_discussion_brief.md) · [Full decision brief](07_proposal_debate/research_decision_brief.md) · [Eight options](07_proposal_debate/complete_research_portfolio.md) · [Five rankings](07_proposal_debate/research_priority_rankings.md) · [20-idea backlog](07_proposal_debate/final_prioritized_idea_backlog.md)

A Phase 6 archival clarification concerns different XF02 scenarios. The equal-cost edge construction preserves Forest IoU ordering, and the r=2 edge construction reverses it. Both are hypothetical, and neither estimates actual label error. No new probe or training was run in Phase 7. The registry and empirical hypothesis graveyard remain valid as historical records, with no new empirical rejections. [Archived table](06_hypothesis_validation/tables/reference_flips.csv) · [Debate](07_proposal_debate/research_proposal_debate.md) · [Conditional roadmap](07_proposal_debate/conditional_execution_roadmap.md) · [Author decisions](07_proposal_debate/unresolved_scientific_decisions.md)

## Transfer-focused reassessment after author review

The original Phase 7 order prioritizes readiness of archived evidence. Use the subsequent [transfer-focused portfolio](07_proposal_debate/transferability_reassessment.md) and [revised 20-idea order](07_proposal_debate/transfer_prioritized_idea_backlog.md) when selecting a transferable scientific contribution. R/J and then D/B move ahead of proposing A or T as standalone papers. The [external-data review](07_proposal_debate/external_validation_options.md) identifies a public score-and-expert-reference route and separates method replication from AFW checkpoint transport. All options remain open. The new review added no empirical results or experiment authorization.

## Author-selected IGARSS direction

Investigate when a geographic Forest recall deficit is recoverable by adapting the decision threshold and when attaining the same false-positive burden requires better scores, additional spectral measurements or complementary predictions. **Track A** tests recoverability and limited-label adaptation using frozen models. **Track B** validates the diagnosis and any supported policy across held geographies and external data, with six initial geographic holdout training runs and a conditional expansion to 18 total. **Tracks C and D** investigate controlled spectral value and usable complementarity as optional extensions outside the critical submission path. Checkpoint selection and evaluation geometry are controls. The conference contribution remains conditional on evidence. No work was launched under this direction update. [Four-track roadmap and publication strategy](igarss_2027/regional_recoverability_research_direction.md)

## Track A execution outcome

A1–A6 covered 58 unique checkpoints, 116 eligible historical validation sources and the 117 previously inspected test sources for the latest roster. Regional Forest recall varies under a fixed FPR, and regional average precision still differs after prevalence standardization. With two local sources and a 5% target on the archive, equal-information pooling gave 44.66% recall / 5.26% FPR, local thresholding 52.29% / 14.95%, and primary shrinkage 41.40% / 5.14%. No tested rule met the joint gain/burden criterion on the primary archived roster. The diagnostic warrants independent verification. The fixed adaptation rules have no validated gain to carry forward. Six statistical experiments were registered with no new backbone training, reserved access or Track B activity. [Consolidated report](08_track_a/track_a_report.md) · [Registry rows](08_track_a/track_a_registry.csv)

## Track B initial district-holdout queue

The six seed-42 exploratory runs pair multispectral Vanilla UNet and UNet+SE on whole filename-district holdouts for Karak, Hangu and Kohistan. Each fold refits normalization and class weights on its training sources. Other-district calibration and checkpoint-selection roles are separated. Minimum-loss checkpoints will be evaluated automatically at the default and calibration-fitted thresholds, with descriptive recall ceilings at fixed false-positive rates. The historical tile footprints and acquisition dates remain unverified. External validation and seed expansion are separate work. [Design and handoff](09_track_b/overnight-district-pilot/README.md) · [Live job status](09_track_b/overnight-district-pilot/status.json)

The six seed-42 district-holdout pilots finished and were evaluated. The provenance audit verified source hashes and role membership but could not link held pickles to scene IDs or acquisition footprints. The external ForTy/GVFT analysis found both variable regional recall ceilings and departures from the target FPR. The seed-123 and seed-2024 replication queue is launched. [Verification, external results and queue](09_track_b/verification_and_external_results.md)

## Track A follow-up outcome

The 45-checkpoint frozen evaluation is complete. The safeguarded cutoff did not meet the approved decision rule. Its equal-district recall change against pooling was +15.13 pp. [Report](08_track_a/followup/REPORT.md) · [Registry](01_experiment_registry/followup_analysis_registry.csv)
