# Complete research portfolio

The options below organize **all six opportunities and all 20 ideas** into seven manuscript questions plus one journal extension. Options can share inputs. Publication readiness refers to claim strength, while experimental readiness refers to data, implementation and controls. Historical IDs and original source links for every idea are preserved in the [Phase 6 evidence matrix](../06_hypothesis_validation/hypothesis_validation_matrix.md). No study is authorized by this portfolio.

## A · When Accuracy-Selected Checkpoints Miss More Forest

**O1/O3/O5 — XF01, I01, I04, I07, optional XF02. Existing-evidence contribution.** On one source-aligned Landsat evaluation, does accuracy-led checkpoint retention exchange omitted Forest for fewer false Forest predictions in a way that changes the preferred policy? Compare two validation-selected epochs from each trajectory on identical archived pixels. Report the paired omission/commission changes and source sensitivity before hypothetical per-pixel loss. The contribution is the size and consistency of a real checkpoint decision consequence across evaluated recipes, including when source weighting reverses a preference. It uses generic decision theory.

**Evidence and challenge.** P6-01/03 verify 32 maps and 117 archived test sources. All eight gain accuracy and lose Forest recall. Seven lose IoU and seven pooled cost crossings are 1.12–1.50. Shared seed, dataset and protocol limit generalization. RGB MFF+SE gains IoU and its 6.68 crossing is unstable. Replaying selected epochs establishes a comparison of saved policies without identifying a training effect. AFW-2efbdf80e00587e6, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-631767e8af9ec181 are representative members. [Original results](../../Docs/55-eight-model-latest-retraining-results.md) · [Phase 6 counts](../06_hypothesis_validation/empirical_probe_results.md#p6-03--checkpoint-selection-pairing-and-xf01)

**Gate and resources.** Confirm paper estimand, source sensitivity and one defensible contrast to generic imbalance. Consider report-only comparison with Forest-centered validation selection if archived scores support comparable checkpoint candidates and exposure is declared. Existing maps/manifests and per-source counts, low complexity, roughly 2–4 focused research days, 0 GPU hours for bounded A. Strongest January readiness based on existing evidence. If effect vanishes under an approved reconstruction, withdraw that empirical claim and assess T. No forestry cost recommendation without stakeholder inputs. [Closest work](final_novelty_assessment.md)

## R · Where Is Forest Recall Recoverable across Regions?

**O1/O5 — I04, I05, I06, I03, potential XF01. Focused investigation, then conditional methodological contribution.** Separate ranking, prevalence and chosen operating point and ask whether a locally informed threshold improves an independently evaluated Forest decision. Use exact and common-prevalence curves first. A threshold rules comparison needs protected support for both checkpoint and threshold choices, equally informed global baseline, and explicit region coverage.

**Evidence and challenge.** P6-02 gives common-prevalence Karak AP 66.06 vs 56.20% for stock MFF+SE vs Vanilla, while removal of karak_2015_10.pkl reverses high-recall precision in two seeds. Hangu common-prior ordering changes. AFW-81d0f4bbefe289cf, AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d and AFW-3c85f7e896e89962, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933. Six Karak tiles and the same sources across seeds cannot establish portable model ordering. A strong scientific result would separate a transferable policy gain from descriptive headroom. [Regional audit](../../Docs/30-large-dataset-validation-pr-analysis.md)

**Gate and resources.** Keep archival exact curves as a small A sidebar or an alternative retrospective diagnosis after a stable predeclared contrast. Stronger standalone R needs new or legitimately untouched sources, or a bounded and well-sampled transfer failure. CPU on existing scores, roughly 2–4 days for archive, days to weeks plus acquisition access for transfer. Descriptive portion January feasible, standalone conditional and weaker today. Later J or applied conference. [Closest work](final_novelty_assessment.md)

## T · When Window Evaluation Changes the Forest Score

**O5 — I01, I02, I03; supports every option. Focused evaluation contribution.** Separate pixel eligibility, repeated occurrence weighting, stitched decision aggregation and actual inference context. Keep known labels and checkpoint fixed while changing one measurement choice. Show which forest conclusions survive.

**Evidence and challenge.** P6-01 moves Forest IoU 53.40→53.34→51.91% from full to reachable to legacy-multiplicity weighting on one fixed quadrant prediction set. Prior dense-vs-quadrant differences involve other checkpoints and actual context. AFW-2efbdf80e00587e6, AFW-5477d53a2e6165fa, AFW-861697b7ade67956. Historical stride-8 pooling and the original paper's raster scan have no verified equivalence. Existing tiling literature is close. [Historical comparison](../../Docs/7-sampling-test-and-model69-comparison.md) · [Source eligibility](../../Docs/41-small-large-membership-and-provenance.md)

**Gate and resources.** Replicate on a second frozen checkpoint with archived maps. If the claim involves actual context, collect comparable per-window scores and a declared common-support aggregation. Basic eligibility indispensable to A. A standalone needs a decision-relevant and repeatable effect and clear comparison to prior tiling work. Low–medium complexity, 2–4 days, 0 GPU for fixed-weight replication and up to 2–6 GPU h for capped matched inference if later authorized. Conditional January alternative to A, or distinct later if its primary controlled protocol result is new. [Closest work](final_novelty_assessment.md)

## H · Shared Forest Errors and Reference Sensitivity

**O2/O5 — I07, I08, I09, XF02, I03. Supporting now, longer-term independent validation.** Determine which class-specific errors co-occur on common mask support and how a comparative statement changes under explicitly hypothetical reference differences. A separate diagnosis of actual error cause would require blind dated independent reference.

**Evidence and challenge.** P6-04 for AFW-2efbdf80e00587e6/AFW-631767e8af9ec181 finds joint Forest error 39.15% near known-mask transitions and 7.85% beyond ten pixels. P6-05 needs 3,269 favorable hypothetical label changes to reverse equal-cost accuracy, or 42,945 at twice omission cost. Forest IoU remained ordered in the equal-cost edge construction (53.27% vs 50.72%) and reversed in the r=2 edge construction (51.83% vs 51.96%). Geography, mixed pixels, similar models and imperfect masks are rivals. The bound is metric- and eligibility-specific and says nothing about annotation error rates. [Shared-error audit](../../Docs/42-unified-cross-model-failure-audit.md) · [Source provenance](../../Docs/28-regional-source-provenance-followup.md)

**Gate and resources.** Archive-only panel with joint errors, known support and matched controls, 1–2 days CPU. For independent H or J, sample matched agreed-right and agreed-wrong sources, recover imagery dates/definitions, and conduct blind review with independent readers. About 2–4+ researcher days plus external lead time, no GPU initially. I09 training only if actual ambiguity mechanism is substantiated. H standalone unlikely in January. [Closest work](final_novelty_assessment.md)

## B · Can Forest Models Recognize Useful Complementarity?

**O3/O2 — I10, I11, I12, supporting I07/I04. Methodological contribution.** Ask if pre-label evidence predicts relative correctness and improves Forest utility at comparable access and measured inference cost. Keep shared wrong pixels, candidate availability and learnable selection separate. Compare any different rule with best validation-selected single, fixed mean and equally informed simple stack, and assess source-held behavior.

**Evidence and challenge.** P6-06 Forest oracle recall drops 84.95→82.43% while eight-way overall oracle accuracy improves across checkpoint rosters. Latest Vanilla MS/SegFormer MS margin AUROC is ~0.60 on disagreements, and the tested margin choice behaves like mean2. AFW-2efbdf80e00587e6, AFW-631767e8af9ec181 and the eight-roster runs. Label-assisted hard selection cannot be sold as a deployable target or a ceiling for arbitrary soft recombination. [Oracle](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

**Gate and resources.** Cached fixed-rule and signed rescue/harm diagnosis, ~2–4 days CPU; later a protected same-access comparison with genuinely different observable features. A selector/cascade/student and deployment profile are subsequent, with student estimate 20–80 GPU h and ~6–12 days. Independent later paper viable only on validated new utility or a meaningful bounded impossibility/negative result; not January. [Closest work](final_novelty_assessment.md)

## C · Deep Routes and Time to Useful Forest Segmentation

**O4 — I13, I14, I15; I02 for geometry sensitivity. Focused measurement then longer-term causal attribution.** Distinguish time to agreed quality, path sensitivity at a frozen state and contribution of SE/MFF components during training. Use paired archived trajectories and sham/matched interventions, then a complete comparable factorial only if warranted.

**Evidence and challenge.** AFW-a95560debbaf7889 vs AFW-3e2a2cfce6b8b7fe cross 54.5% earlier for MFF+SE, while 53% wall time favors Vanilla and only Vanilla reaches 54.8%. Direct mff4 and stage-4 perturbations differ in support, and stronger later dependence coincides with lower IoU. AFW-cd072c9aa6e5b055 partially ran, AFW-8c418ea06bc0f3da unexecuted. [Paired report](../../Docs/47-paired-depth-followup-analysis.md)

**Gate and resources.** 1–2 days log-only for descriptive timing; paired fixed-checkpoint sham controls 1–8 GPU h and 2–4 days; component replication roughly 30–80+ GPU h and 5–10+ days, provisional. A mechanistic paper needs repeatability, actual component attribution and forest benefit or a meaningful mechanistic negative. Later applied conference; January is context only. [Closest work](final_novelty_assessment.md)

## D · Conditional Value of Measured Spectral Inputs

**O6/O1/O5 — I16, I17, I18; supporting I03/I04. Methodological and later transfer contribution.** Identify where measured bands improve Forest results relative to RGB at comparable error cost, and test whether the change follows physical information or training/representation. Separate 3→11 measurements and 11→18 derived indices, with matched recipes and meaningful pre-label strata.

**Evidence and challenge.** P6-08 loss-selected MS Forest IoU improves 0.70–1.66 pp across recipe pairs; recall is lower in two, and the Vanilla Karak effect switches +4.46→−6.11 pp across checkpoint policies. AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d. Projection screen AFW-aedf8a92e9bcc526 vs AFW-6e5c6e162575dff3 is one seed. Clip/pretraining/optimization and input condition confound a sensory claim. [Modality comparison](../../Docs/55-eight-model-latest-retraining-results.md) · [Projection screen](../../Docs/51-segformer-frozen-test-comparison.md)

**Gate and resources.** Cached signed rescue/harm ~1–2 days CPU. Matched training roughly 20–60 GPU h, 3–6 days; transfer 50–120+ GPU h and independent acquisitions, estimated rather than reserved. Existing multispectral literature is close. Needs stable conditional Forest behavior beyond a generic MS leaderboard. Later conference or JARS; January only supporting analysis. [Closest work](final_novelty_assessment.md)

## J · Independent Spatial and Reference Validation of Forest Decisions

**O5/O1/O2 — I03, I06, I08, I09 if warranted, I05/I07/XF02; I18 if connected. Longer-term journal extension.** Evaluate whether the A/R/H conclusions persist under verified footprints, dates and independent mask adjudication. The new contribution is transfer and reference validity rather than an extended archive table.

**Evidence and challenge.** AFW-52da415847f52307, AFW-3c85f7e896e89962, AFW-87231692bbbc2ff4 and P6-01/02/04/05 show why provenance and uncertainty matter. Seven old small-test contents in large training and the same-prefix regional evidence do not establish spatial independence or prove errors. [Membership](../../Docs/41-small-large-membership-and-provenance.md) · [Phase 6 assumptions](../06_hypothesis_validation/methodological_assumption_audit.md)

**Gate and resources.** Verified independent acquisitions and definition, source/scene unit, adequate validation and fresh reference response. Check data rights before planning. Roughly 6–12+ focused days then external timeline, 0–8 GPU h for small frozen inference or considerably more for matched retraining. No January dependency. JARS only as substantive, disclosed extension with new evidence. [Closest work](final_novelty_assessment.md)

