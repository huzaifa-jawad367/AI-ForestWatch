# Ideation context

Phase 4 follows the completed [IGARSS assessment](../igarss_2027/executive_summary.md). It uses the installed Aditya Tandon idea-bouncer in research-directions mode. The objective is one credible IGARSS full paper, with the rest preserved for later work. Formal cross-field synthesis, implementation, training and manuscript commitments are outside this phase.

## Evidence and working assets

- [Phase 1 registry](../01_experiment_registry/experiment_registry.md) and [CSV](../01_experiment_registry/experiment_registry.csv) preserve 184 records across 46 packages. The [timeline](../01_experiment_registry/methodology_timeline.md) pins dataset and evaluator regimes, and [missing information](../01_experiment_registry/missing_information.md) records unresolved provenance.
- [Phase 2 retrospective](../02_results_analysis/results_analysis.md), [performance](../02_results_analysis/performance_analysis.md), [findings](../02_results_analysis/established_findings.md), [contradictions](../02_results_analysis/contradictory_findings.md) and [limits](../02_results_analysis/methodological_limitations.md) supply observed comparisons and seeds.
- [Phase 3 independent analyses](../03_scientific_insights/independent_analyses.md), [debate](../03_scientific_insights/result_debate.md), [competing accounts](../03_scientific_insights/competing_explanations.md), [overlooked findings](../03_scientific_insights/overlooked_findings.md), [questions](../03_scientific_insights/open_research_questions.md), and [six opportunities](../03_scientific_insights/research_opportunities.md) keep evidence, causation and disagreement separate.
- [Phase 3.1 opportunity order](../igarss_2027/prioritized_research_backlog.md), [literature](../igarss_2027/literature_and_novelty_assessment.md), [narratives](../igarss_2027/candidate_paper_narratives.md) and [state](../research_state.md) anchor scope and project dependencies.
- Assets include matched original MS three-seed scores and audit caches, two paired 60-epoch logs and probes, eight later checkpoints per retained policy and 32 cached NPZ files for both splits and policies. For any future comparison, confirm map keys, hashes, masks, checkpoint ancestry, fit folds and label access. [Audited inventory](../../Docs/42-unified-cross-model-failure-audit.md) · [Traces](../../Docs/47-paired-depth-followup-analysis.md) · [Maps and manifests](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

## Already refuted in the tested setting

These are archived evidence decisions, with no new votes or altered hypotheses. [Source graveyard](../02_results_analysis/failed_hypotheses.md)

| Signal | Evidence constraining new proposals |
| --- | --- |
| F01 Random crops alone cure small-set memorization | ~40 pp F1 gap persisted at matched late updates. |
| F02 Simply lower the original small-data LR | Both lower rates worsened the tested W0 objective and Forest IoU at chosen checkpoints. |
| F03 Stock MFF+SE consistently outperforms Vanilla | Two of three original paired test deltas negative. |
| F04/F05 Direct mff4 is essential, or a weak mff4 implies no deep information | At most two changed pixels on stock; alternate encoder4 perturbations matter. |
| F06 Neither model can fit the selected tiles | Both exceed 97% training Forest IoU under the diagnostic recipe. |
| F07 Early stopping alone changes selected order in the paired run | Virtual replay selects the same checkpoint epochs as full training. |
| F08 Uniform fusion realizes the oracle | ~82% observed fixed ensemble vs 90–92% label-assisted oracle. |
| F09 All-zero inputs explain shared errors | Only 0.17% of the measured shared-error set overlaps the flag. |

## Previously rejected by user

No project rejection-log file or machine-gated hypothesis vault was found in the workspace. Prior user phase boundaries and the January requirement are binding. None of the 18 candidates is recorded as user-rejected. The project-local [graveyard addendum](deferred_and_low_priority_ideas.md) records provisional deferrals without overwriting the evidence.

## Open wounds

Incomplete precise SE/MFF factorial, unresolved regional sources and mask provenance, and no established geographic threshold transfer remain strong reuse cases. Adaptive SegFormer sweeps and modality comparisons confound some initialization/clip controls. Earlier D4, dropout and spectral pilots did not establish replication. A follow-up must change the estimand, control, support, or perturbation, not repeat a discarded headline. [Inconclusive hypotheses](../02_results_analysis/inconclusive_hypotheses.md)

## Unexplained residuals

| Established pattern | Residual generating candidates |
| --- | --- |
| Exact old-test exposure and same-weight tiling sensitivity | How much of protocol movement survives fixed support/weights? Which exposure questions require footprints? |
| Pooled Karak PR grid advantage and much bigger threshold headroom than Hangu | Within-source ordering, across-source score shifts, or composition? |
| Shared errors near edges and deep within reference polygons | Are the interior cases supported by independent evidence, or shared model limitations? |
| Higher oracle accuracy with worse joint Forest coverage | Can an observable disagreement pattern improve Forest utility at deployment cost? |
| Weak direct skip and nontrivial stage-4 influence | Does meaningful alternate-route use mediate anything, and which time-to-target metric matters? |
| Loss-selected MS advantage with almost unchanged recall in one projection contrast | Are gains localized to observable strata, which channels or initialization? |

[Unexplained results](../02_results_analysis/unexplained_observations.md) · [Adversarial revisions](../03_scientific_insights/result_debate.md)
