# Hypothesis validation matrix

Each record links a frozen scientific question to evidence, own-scope objections and the publication consequence. Ratings are planning decisions. [Literature key](targeted_literature_review.md) · [Full data](hypothesis_validation_matrix.csv) · [Probe results](empirical_probe_results.md)

## 1. I01 · O5

**Question.** Methodological. Can legacy window multiplicity move scores with decisions fixed? Interior pixels occur more often. If legacy weights matter, equal predictions yield different confusion totals/rates. Stable results under weighting challenge materiality.

**Historical evidence.** **Question and hypothesis.** Does the paired legacy-vs-quadrant difference persist with the same labelled pixel support and unit weights? H0 is no material paired movement after harmonization. H1 is movement from repeat weighting/context with a distinguishable component. Existing effects are ~1.9 pp IoU per model, with stable checkpoint rank and ≤0.10 pp between them within either geometry. AFW-5477d53a2e6165fa, AFW-861697b7ade67956. [Geometry](../../Docs/7-sampling-test-and-model69-comparison.md) 

**Phase 6 probe.** P6-01, all 32 maps paired, fixed legacy multiplicity contributes −1.43 pp IoU after reachable support.

**Adversarial limit.** Serious: dropped edges, unequal multiplicity, changed scores per context can each shift IoU. Critical to exact replication: original paper leaves stride/operator unclear. Common source and known pixels, exact offsets. Separating actual context additionally needs per-window scores and matched weights. Fixed-decision staged weights. For historical total, preserve the actual dense score/context tensor and align both.

**Contribution and closest work.** X03, X04, P02, L1, P10. A or A-alt · Tiling and crop practice established. Potential new empirical result is fixed-decision weighting sensitivity on explicitly matched support. No historical context attribution.

**Statuses.** Preliminarily supported · Meaningful incremental contribution · Potentially publishable with existing evidence and limited analysis.

**Remaining.** Freeze evaluator/manifest and CIs or reproduce contextual effects only if claimed. 1–2 d, 0–4 GPU h if needed. Depends on Pinned archive. Weighted planning score 93.8.

## 2. I04 · O1

**Question.** Explanatory diagnostic. Does Karak stock MFF+SE score ordering differ on the observed support after common prevalence? Exact ties remove grid artifacts and a common prior removes mechanical precision change. Advantage disappearing under either treatment or deleting one source challenges robustness.

**Historical evidence.** **Question and hypothesis.** Is Karak’s finite-grid contrast due only to thresholds/composition? H0 is no consistent ranking advantage after comparable source support and control for prevalence. H1 is residual ordering differences. Karak tested-grid precision difference 35.00 vs 26.54% at recall ≥0.80, global ordering reversed; six tiles reused. AFW-3c85f7e896e89962, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-81d0f4bbefe289cf, AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d. [PR](../../Docs/30-large-dataset-validation-pr-analysis.md) 

**Phase 6 probe.** P6-02 Karak MFF+SE +9.86 pp common-prior AP, two seeds reverse high-recall contrast dropping one source.

**Adversarial limit.** Serious: finite-grid artifacts, pooled across-source rank movement, small source support. Same sources and selection context. Pooled ranks can mix sources, exact PR does not establish score calibration. Exact curves at common prior and omit individual sources. Do not infer within-source transferable ranking from aggregate.

**Contribution and closest work.** X05, X06, P06, L16, L1. A · Standardized metrics established. Within-project regional versus global ordering difference is an empirical finding; specificity arises from observed score rank and practical cutoff separation.

**Statuses.** Preliminarily supported · Potentially strong application-specific novelty · Potentially publishable with existing evidence and limited analysis.

**Remaining.** Lock claim to six observed sources, show source influence, evaluate transfer only if justified. 1–2 d, 2–6 CPU h. Depends on I01. Weighted planning score 93.8.

## 3. XF01 · O1/O3

**Question.** Methodological decision audit. Do fixed policy preferences switch as omission cost increases, robustly enough to report? Opposite signed FP/FN changes yield a positive crossing. Strong source/weight dependence or dominance challenges a universal switch.

**Historical evidence.** **Scope:** O1 plus O3. Connects to I04/I05/I10 but evaluates existing policy pairs without fitting or selecting a cutoff or expert. It imports relative decision loss from clinical decision curves (X08). I05 asks whether a threshold transfers. XF01 asks whether preference among already frozen decision policies is robust to a declared operating trade-off. **Hypothesis and evidence.** H0 one policy is consistently preferred over the other across plausible scenario weights and adequate sources. H1 preference switches where the Forest omission cost becomes large enough relative to commission cost. Latest accuracy-selected checkpoints gain accuracy and lose Forest recall in 8/8, with Forest IoU falling in 7/8. This motivates the contrast without assigning real costs to errors. AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Checkpoint results](../../Docs/55-eight-model-latest-retraining-results.md) 

**Phase 6 probe.** P6-03 7 of 8 pooled switches at 1.12–1.50, RGB MFF+SE exception 6.68 and equal-source dominance.

**Adversarial limit.** Serious: denominator near zero, simulated costs, source and class weighting. A global preference can hide reversals by source. Same known pixels, explicit risk units, descriptive scenario costs, stable denominators. Report ΔFN and ΔFP separately and compare source-exclusion, prevalence and decision weights. No single universal cutoff.

**Contribution and closest work.** X08, X05, X06, L19, P06. A · Decision curves/loss ratios established. Paired Policy × Forest omission trade-off on verified common support is a plausible new empirical result.

**Statuses.** Preliminarily supported · Potentially strong application-specific novelty · Potentially publishable with existing evidence and limited analysis.

**Remaining.** Freeze conditional cost reporting; acquire stakeholder evidence only for real cost claims. 0.5–1 d, 1–3 CPU h. Depends on I01, paired counts. Weighted planning score 93.8.

## 4. I07 · O2

**Question.** Descriptive. On a fixed roster, is common error more frequent near known transitions yet substantial in interiors? Mixed pixels/context can raise edge rates. Weak rate contrast or absence of interior burden challenges the descriptive pattern.

**Historical evidence.** **Question and hypothesis.** Does common error enrichment near label transitions coexist with materially different interior Forest omission after matched support? H0 is no stable enrichment beyond prevalence/composition. H1 is a reproducible boundary/interior profile across roster variants. Historical original9 rates 31.94% near edges and 2.84% far away, yet 93,340 far errors. AFW-3c85f7e896e89962, AFW-81d0f4bbefe289cf, AFW-87231692bbbc2ff4. [Audit](../../Docs/42-unified-cross-model-failure-audit.md) 

**Phase 6 probe.** P6-04 39.15% near vs 7.85% interior joint Forest error.

**Adversarial limit.** Serious: edges correlate with class prevalence and tile mix; off-grid boundaries, annotation artifact and ensemble dependence. Fixed masks/roster, separate true class, no-boundary sources and source size. True class and source-conditioned counts; include no-transition source group and shared-correct/disagreement controls.

**Contribution and closest work.** P03, L05, L12, X10, P09. A and J · Error maps, boundary analyses and ambiguity exist. Class-conditioned common interior Forest burden on shared support is a useful supporting diagnosis.

**Statuses.** Preliminarily supported · Primarily a supporting scientific analysis · Suitable primarily as a supporting contribution.

**Remaining.** Source-weighted fixed panel, independent evidence only if causal interpretation. 1–2 d, 2–8 CPU h. Depends on I01. Weighted planning score 80.0.

## 5. XF02 · O2/O5

**Question.** Methodological sensitivity. How many hypothetical valid-label changes erase a paired advantage? On hard binary disagreement each favorable flip changes equal-cost margin by two and r-cost by 1+r. A low or high exact tipping point characterizes only the assumed candidate set.

**Historical evidence.** **Scope:** O2 with O5. Connects to I07/I08/I09. I08 asks whether specific labels are discrepant under better evidence. XF02 asks whether the comparative conclusion could change under explicit ambiguity scenarios, even before any labels are adjudicated. It imports the partial-identification discipline of X11 and the remote-sensing warning in X10. **Hypothesis and evidence.** H0 the chosen paired order remains across prespecified plausible restrictions. H1 relatively few hypothetical label corrections on the disagreement support can erase a narrow margin. Original MS relative IoU differences are small (Vanilla 52.78%, stock MFF+SE 52.06% across seeds). Common mask disagreement is enriched near boundaries but persists far away, and missing historical provenance makes literal label corrections unjustified. AFW-3c85f7e896e89962, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-81d0f4bbefe289cf, AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d, AFW-87231692bbbc2ff4. [Experiment B](../../Docs/22-leakfree-experiment-b-results.md) · [Reference audit](../../Docs/42-unified-cross-model-failure-audit.md) 

**Phase 6 probe.** P6-05 3,269 flips reverse equal-cost ranking, 42,945 at r=2; IoU conclusions depend on metric.

**Adversarial limit.** Serious: adversarial flips may be implausibly scattered, label type changes affect IoU nonlinearly, one boundary band may miss ambiguity. Fixed known support, explicitly eligible labels, illustrative IoU distinguished from optimized IoU bound, real ambiguity requires adjudication. Keep known support, count feasible flips, show edge and per-source restrictions and use independent reference before declaring plausible budgets.

**Contribution and closest work.** X11, X10, X09, L19, P03. A optional/J · Imperfect references and bounds established. A constrained tipping-point diagnostic is an adaptation, with plausible ambiguity scenarios still unresolved.

**Statuses.** Preliminarily supported · Meaningful incremental contribution · Suitable primarily as a supporting contribution.

**Remaining.** Justify candidate space with independent review for stronger scope; add exact nonlinear IoU bound only if needed. 1–2 d, 2–6 CPU h. Depends on I01/I07; I08 for plausibility. Weighted planning score 81.2.

## 6. I05 · O1

**Question.** Decision method. Does an independently fitted, partially pooled threshold beat an equally informed global policy on eligible sources at comparable FP cost? Stable within-group shifts may support a local rule. No validation-to-evaluation gain or excess FP challenges the proposal.

**Historical evidence.** **Question and hypothesis.** Do source-group-aware, partially pooled thresholds improve Forest recall at a prespecified precision floor or Forest IoU on held-out sources? H0 is no stable gain over global threshold with equal fit data. H1 is improved transfer across held-out supports without minority precision collapse. Karak improved in-sample while Hangu did not. AFW-3c85f7e896e89962, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-81d0f4bbefe289cf. [Regional PR](../../Docs/30-large-dataset-validation-pr-analysis.md) 

**Phase 6 probe.** P6-02 high retrospective Karak headroom, no local transfer fitted.

**Adversarial limit.** Critical: indirect dependence through checkpoint choice. Serious: group overfit, heterogeneous FP costs, limited sources. Sufficient sources, feature available before prediction, protected checkpoint and threshold selection, no repeated archive tuning. Validation-fit/frozen archived comparison only as retrospective; independent evaluation for deployment and equal training folds for baselines.

**Contribution and closest work.** X05, X07, X08, P06, L17. A conditional · Rule calibration and transport are established. Grouped forest extension only if a decision rule transfers with uncertainty and comparator fairness.

**Statuses.** Scientifically plausible · Meaningful incremental contribution · Requires focused supplementary experiments.

**Remaining.** Freeze comparable global baseline and independently assess rule; distinguish calibration and checkpoint splits. 1–3 d, 4–8 CPU h if eligible. Depends on I01/I04 and protected support. Weighted planning score 61.2–67.5.

## 7. I10 · O3

**Question.** Descriptive. Do fixed candidates have class-specific rescue and joint misses? Complementarity can improve a class ceiling while harming another across checkpoint rosters. Inconsistent directional coverage across groups limits specialization.

**Historical evidence.** **Question and hypothesis.** Does a fixed expert pair show stable, class-specific complementary correctness across eligible sources? H0 is coverage beyond best single that is unstable or largely cancelled by equal-cost fusion. H1 is stable rescue/harm profiles with useful headroom. Latest 92.03% label-assisted accuracy vs 82.51% equal probabilities and 41,206 extra all-model Forest misses under accuracy selection. AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-2efbdf80e00587e6, AFW-a9174676d2b56642. [Oracle](../../Docs/56-eight-model-oracle-and-regional-analysis.md) 

**Phase 6 probe.** P6-06 oracle recall falls 2.51 pp even as accuracy rises; same-score baselines limited.

**Adversarial limit.** Serious: reference-only oracle, changing roster, common misses, risk–coverage if abstaining. Same valid support and fixed hard decision family. Fixed class denominators and matched hard-candidate pool, give deployable averages separately.

**Contribution and closest work.** X12, X13, P04, P03, L08. B groundwork · Oracle and diversity diagnostics established. Class-specific ceiling under alternate checkpoint policies is a bounded supporting contribution.

**Statuses.** Preliminarily supported · Primarily a supporting scientific analysis · Suitable primarily as a supporting contribution.

**Remaining.** Document per-source class coverage and determine if stable candidate gains justify routing. 1–2 d, 3–8 CPU h. Depends on I01/I07. Weighted planning score 75.0.

## 8. I02 · O5

**Question.** Engineering. Does a full-coverage stitch change unique-pixel results on common support? Patch context and aggregation shift decisions. A stable class/edge effect suggests protocol sensitivity. Identical hard maps would rule out material sensitivity for that stitch.

**Historical evidence.** **Question and hypothesis.** At fixed 128-pixel crop size, do quarter tiling and overlapping stitched probabilities lead to different forest conclusions? H0 is stable class errors and model ranks. H1 is source-consistent edge/interior or ranking changes. The earlier comparison mixes context, coverage and repeat counts. AFW-5477d53a2e6165fa, AFW-861697b7ade67956, AFW-2efbdf80e00587e6. [Geometry](../../Docs/7-sampling-test-and-model69-comparison.md) · [Latest](../../Docs/55-eight-model-latest-retraining-results.md) 

**Phase 6 probe.** P6-01 weight-only, actual stitched context unmeasured.

**Adversarial limit.** Serious: seams vs class edges, normalization/padding/grid offsets, global spatial operations. Same pixels, model-specific receptive-field assumptions, fixed blending rule and context. Compare one locked stitch to fixed quadrants, no exact halo result unless verified.

**Contribution and closest work.** P02, X03, X04, P09, L1. A-alt · Proposed stitch substantially overlaps. Needed new method evidence is an informative consequence for omissions/seams, rather than blending novelty.

**Statuses.** Untestable with existing artifacts · Substantial overlap with existing literature · Requires focused supplementary experiments.

**Remaining.** One matched fixed-checkpoint stitch with separate support and aggregation. 2–3 d, 2–6 GPU h. Depends on I01. Weighted planning score 46.2–52.5.

## 9. I13 · O4

**Question.** Descriptive. Does the paired speed advantage hold across thresholds, elapsed time and updates? Faster optimization or threshold motion may change first crossing. Reversal with target/time or censoring challenges general faster learning.

**Historical evidence.** **Question and hypothesis.** Does earlier MFF+SE arrival survive endpoint choice and matched time/updates? H0 is an advantage only for a narrow retrospective target or threshold. H1 is an earlier band across attainable targets and rank metrics. Paired lead at 54.5% and disadvantage in wall time at 53%, Vanilla-only 54.8% crossing. AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Paired analysis](../../Docs/47-paired-depth-followup-analysis.md) 

**Phase 6 probe.** P6-07 faster to 54.5 but slower at 53 by time, 54.8 censored for MFF+SE.

**Adversarial limit.** Serious: target selection, censoring, unequal per-step time. One seed means thresholds are nested outcomes, not independent repeats. Matching validation support, timer, cadence and budget. Rank measurements need saved scores. Report a common target grid with separate time/updates, matched trajectories and score ordering if available.

**Contribution and closest work.** P08, X15, L12, L11, P09. C groundwork · Runtime/quality and matched benchmark precedents. Current one-seed target crossover is supporting evidence only.

**Statuses.** Challenged · Primarily a supporting scientific analysis · Suitable primarily as a supporting contribution.

**Remaining.** Target/time utility across seeds or narrow to descriptive case. 1–2 d, log-only CPU. Depends on Matched budgets. Weighted planning score 68.8.

## 10. I16 · O6

**Question.** Descriptive. Are MS-vs-RGB class rescues stable by Forest stratum and checkpoint choice? Extra measurements or score policy can shift rescue/harm. Reversal across policies or supports challenges generalized modality gains.

**Historical evidence.** **Question and hypothesis.** Are MS benefits concentrated in prespecified scenes or simply score-threshold trade-offs? H0 is no source-stable association at common recall or FPR. H1 MS yields repeatable Forest rescue in chosen strata. Loss-selected MS ranks higher within latest families, but recall and selection can reverse. AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d. [Latest](../../Docs/55-eight-model-latest-retraining-results.md) 

**Phase 6 probe.** P6-08 all loss-selected MS IoU deltas positive, two lower recall; Karak Vanilla sign reverses by policy.

**Adversarial limit.** Serious: class cutoff and pretraining/clip differences, stratum size, simultaneous RGB/MS recipe changes. Known spatial strata and common pixels, same-threshold descriptive estimates, recipe confounding acknowledged. Same mask/source pairing, class rescue at fixed cutoff and later matched-FPR sensitivity.

**Contribution and closest work.** X18, L1, X17, P06, L10. D groundwork · Generic spectral benefit question crowded; expose signed Forest rescue/harm by policy and independently meaningful strata.

**Statuses.** Preliminarily supported · Primarily a supporting scientific analysis · Suitable primarily as a supporting contribution.

**Remaining.** Replicate predeclared strata at common false-positive cost; avoid modality causality. 1–2 d, 2–8 CPU h. Depends on I01/I04. Weighted planning score 68.8.

## 11. I11 · O3

**Question.** Decision method. Can observable competence signals beat equally informed simple fusion on held-out groups? Margin/context can predict which expert is correct. Chance ordering, structural equivalence to averaging or lack of Forest utility challenge the investigated score.

**Historical evidence.** **Question and hypothesis.** On disagreements, can observable margins and local context predict which expert is right? H0 is no held-out improvement over equally informed fixed stacking/mean/confidence rules. H1 is reduced Forest omission at comparable FP cost with stable paired improvement. Fixed combinations captured little of the oracle; that is a risk and a useful baseline. AFW-631767e8af9ec181, AFW-2efbdf80e00587e6, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6. [Oracle](../../Docs/56-eight-model-oracle-and-regional-analysis.md) 

**Phase 6 probe.** P6-06 margin AUROC 0.600/0.608 on disagreements; margin rule equals mean2 and adds no behavior.

**Adversarial limit.** Serious: raw confidence miscalibration and one architecture's scale bias; margin chooser can be algebraically equivalent to mean2 for opposite hard decisions. Critical: label-feature leakage. Prospective source grouping, equal model access, inference-time features, no archive overfit. Equal-access fixed comparator, source-disjoint validation, no selectors fitted in Phase 6.

**Contribution and closest work.** P04, X12, X13, P05, L08. B · Dynamic selection is prior art in remote sensing. Demonstration under equal deployment access, independent groups and Forest omissions can differentiate.

**Statuses.** Challenged · Substantial overlap with existing literature · Requires focused supplementary experiments.

**Remaining.** Evidence from truly different observable features, matched access and protected grouped holdout. 2–4 d, 6–16 CPU h scout. Depends on I10. Weighted planning score 50.0–61.2.

## 12. I08 · O2

**Question.** Explanatory audit. Are independently adjudicated reference discrepancies enriched among matched shared failures? If label/registration uncertainty contributes, blind independent review will find more discrepancies than matched controls. Similar rates challenge this.

**Historical evidence.** **Question and hypothesis.** Are shared failures enriched for independent label/time/registration discrepancies relative to matched successes? H0 is similar adjudicated rate on matched strata. H1 is excess discrepancy. Missing dated Karak/Hangu reference rasters and low all-zero flag coverage undermine causal conclusions from the archive. AFW-3c85f7e896e89962, AFW-81d0f4bbefe289cf, AFW-96611fd5a78299a1, AFW-87231692bbbc2ff4. [Provenance](../../Docs/28-regional-source-provenance-followup.md) · [Audit](../../Docs/42-unified-cross-model-failure-audit.md) 

**Phase 6 probe.** P6-04 confirms pattern but has no independent reference.

**Adversarial limit.** Critical: uncertain provenance or temporal mismatch. Serious: reviewer common bias, selected severe cases, forest-definition uncertainty. Verified comparable dated imagery, independent reviewers and acknowledged uncertain cases. Blinded, independently sourced adjudication with matched controls, abstain on unverifiable pixels.

**Contribution and closest work.** X09, X10, L19, P03, X11. J · Independent reference and case review established. Novel empirical contribution needs corroborated strata, dated labels and interpretation beyond gallery examples.

**Statuses.** Untestable with existing artifacts · Meaningful incremental contribution · Better suited to a subsequent publication.

**Remaining.** Dated blind review on matched cases and independent reviewers. 2–4+ d plus access, CPU only. Depends on I07, external reference. Weighted planning score 48.8–58.8.

## 13. I14 · O4

**Question.** Mechanistic. Do stage-4 alternate routes carry useful spatial dependence beyond perturbation artifacts? Controlled interventions should selectively damage outputs; sham or scale changes reproducing effects weaken path attribution.

**Historical evidence.** **Question and hypothesis.** Does breaking spatial correspondence specifically in the alternate encoder4 paths harm Forest predictions beyond sham/matched norm effects? H0 changes follow intervention scale or distribution. H1 a selective stage/path difference persists. Stock mff4 zero changed ≤2 labels across checkpoints, while paired stage-4 shuffles changed many and later greater sensitivity did not raise IoU. AFW-81d0f4bbefe289cf, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Audit](../../Docs/43-training-pipeline-audit.md) · [Interventions](../../Docs/47-paired-depth-followup-analysis.md) 

**Phase 6 probe.** P6-07 and archived stage perturbations do not establish direct path mediation.

**Adversarial limit.** Serious: zero/shuffle input-distribution changes and off-manifold features, perturbation size vs causal role. Matched magnitude/spatial structure, valid checkpoints and no inference from one intervention to training mediation. Same checkpoints, sham and magnitude/structure controls, weakest valid claim is operator-specific sensitivity.

**Contribution and closest work.** X14, L12, L11, X15, P08. C · Interpretation controls mature. Operator-specific alternate-route evidence could support a mechanism when sham and causal path controls resolve specificity.

**Statuses.** Scientifically plausible · Meaningful incremental contribution · Requires focused supplementary experiments.

**Remaining.** Matched-magnitude sham and structure-preserving interventions plus replication. 2–4 d, 1–8 GPU h. Depends on I13, retained checkpoints. Weighted planning score 47.5–53.8.

## 14. I03 · O5

**Question.** Descriptive transfer. Does performance degrade or change relative order with verified spatial/date separation? Greater separation can reduce shared context. Matched class support/footprints should preserve a shift if it is transferable across groups. Stable ranking and discrimination challenge a large gap.

**Historical evidence.** **Question and hypothesis.** Do forest metrics and relative conclusions survive progression from exact-disjoint to geographically and temporally separated support? H0 is stability within uncertainty under defined strata. H1 is predictable degradation or reversals at larger gaps. Seven old small-test contents in large training are confirmed, while geographic independence is unverified. AFW-52da415847f52307, AFW-3c85f7e896e89962, AFW-5477d53a2e6165fa. [Membership](../../Docs/41-small-large-membership-and-provenance.md) 

**Phase 6 probe.** P6-01 role membership passed, geographic separation unverified.

**Adversarial limit.** Critical: no verified spatial independence. Serious: prevalence, phenotype and acquisition vary together. Geolocation, dates, label scope and exposure known. Historical archive alone insufficient. Document scene boundary/footprint, target estimand and separate sensitivity to composition.

**Contribution and closest work.** X01, X02, P01, P10, L14. J · Spatial validation established. Novel empirical transfer profile requires verified footprints/acquisition and defensible estimands.

**Statuses.** Untestable with existing artifacts · Meaningful incremental contribution · Better suited to a subsequent publication.

**Remaining.** Verify footprints/dates and independently sampled transfer cohort. 6–12+ d, <8 inference GPU h or new training. Depends on I01 and new metadata. Weighted planning score 45.0–53.8.

## 15. I17 · O6

**Question.** Causal design. Do measured bands improve ordering beyond neutral equal-width controls under matched recipes? Raw bands can add information and indices change representation. Vanishing matched advantage challenges additional predictive value.

**Historical evidence.** **Question and hypothesis.** With the same input width, compatible initialized RGB projection and optimizer, does adding physical measured bands improve Forest ordering beyond an RGB-only neutral-channel control? H0 no reproducible signal. H1 stable Forest benefit in I16’s predeclared stratum. RGB-preserving MS initialization gained ~0.71 pp test IoU over the matched optimizer-transfer reference in one screen. Repeating an unpaired SegFormer screen would not isolate input information. AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d. [Screen](../../Docs/51-segformer-frozen-test-comparison.md) · [Recipes](../../Docs/54-eight-model-latest-retraining-plan.md) 

**Phase 6 probe.** P6-08 recipe contrast cannot isolate information; older projection contrast small and seed-specific.

**Adversarial limit.** Critical: unmatched optimizer/projection invalidates content attribution. Serious: neutral channels change optimization and indices are dependent. Equal architecture/projection/clipping/order, physically meaningful bands and independently chosen endpoints. One equal-width matched recipe and meaningful ablation, infer observed package, not unique information.

**Contribution and closest work.** X18, X16, X17, L1, P06. D · Band ablation established. Equal-width/projection with physical-vs-index attribution is an experimental adaptation.

**Statuses.** Untestable with existing artifacts · Meaningful incremental contribution · Requires substantial methodological or experimental work.

**Remaining.** Match width, RGB projection, physical bands, normalization, clipping and optimizer. 3–6 d, 20–60 GPU h. Depends on I16. Weighted planning score 42.5–48.8.

## 16. I06 · O1

**Question.** Explanatory transport. Do stable class-conditional score distributions make prior-only adjustment sufficient across acquisitions? Prior change shifts posterior odds. Residual changes in class-conditional scores or poor held-out performance contradict invariance/sufficiency.

**Historical evidence.** **Question and hypothesis.** Is the recoverability gap due to group prior changes alone? H0 is sufficient class-prior correction given stable class-conditional score distributions. H1 is residual class-conditional shift invalidating transported policies. Regional PR heterogeneity supports the question, with unknown lineage and one dataset against attribution. AFW-3c85f7e896e89962, AFW-81d0f4bbefe289cf, AFW-2efbdf80e00587e6. [PR](../../Docs/30-large-dataset-validation-pr-analysis.md) · [Lineage](../../Docs/41-small-large-membership-and-provenance.md) 

**Phase 6 probe.** P6-02 common prevalence changes ranking, class-conditional invariance across acquisitions unknown.

**Adversarial limit.** Critical: prior-only invariance can fail under changed canopy/sensor/labels. Serious: ill-conditioned class confusion and clustered sampling. Independent acquisitions and class support, invertible confusion, comparable label semantics. Compare conditional score distributions before correction, report unstable priors.

**Contribution and closest work.** X05, X07, P06, L09, L16. J · Label shift and adaptation extensively studied. Forest acquisition-specific admissibility or failure would be a new bounded finding.

**Statuses.** Untestable with existing artifacts · Substantial overlap with existing literature · Better suited to a subsequent publication.

**Remaining.** Independent acquisition and class-conditional score stability before prior adjustment. 5–10+ d, 0–8 GPU h inference. Depends on I03/I05. Weighted planning score 37.5–43.8.

## 17. I15 · O4

**Question.** Causal design. Is MFF, SE or their interaction responsible for reproducible finite-budget or generalization effects? Paired component contrasts should reproduce across seeds at defined endpoints. Unstable effects weaken attribution.

**Historical evidence.** **Question and hypothesis.** Is earlier ranking or transfer attributable to MFF, SE, or their interaction under matched controls? H0 contrasts lack a repeatable component effect at fixed budget. H1 a component or interaction replicates across seeds on a frozen endpoint. Paired SE-only paused at epoch 16, corresponding MFF-only no execution. Stock family evidence mixed. AFW-cd072c9aa6e5b055, AFW-8c418ea06bc0f3da, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Factorial follow-up](../../Docs/47-paired-depth-followup-analysis.md) 

**Phase 6 probe.** P6-07 partial SE and absent MFF-only leave factorial incomplete.

**Adversarial limit.** Critical: missing factorial cells. Serious: optimized target and SE placement changes, seeds and copy-compatible tensor asymmetry. Complete matched factorial, independently selected outcomes, repeat seeds. Finish dependency checks and repeat paired components after review.

**Contribution and closest work.** L12, L11, X14, P08, L15. C · Matched comparative study already common. Replicated route/component contrast and endpoint reversal need full matched factorial.

**Statuses.** Untestable with existing artifacts · Meaningful incremental contribution · Requires substantial methodological or experimental work.

**Remaining.** Complete paired cells with matched init/order and multiple seeds. 5–10+ d, 30–80+ GPU h. Depends on I13/I14. Weighted planning score 36.2–48.8.

## 18. I12 · O3

**Question.** Engineering. Can a cascade/student improve Forest risk–coverage at actual matched deployment cost? Cheap decisions cover easy cases and defer harder ones, or a student absorbs diversity. Uniform baseline dominance undermines utility.

**Historical evidence.** **Question and hypothesis.** Can an inexpensive first model defer selectively to a second or transfer useful diversity to a student under an explicit Forest omission/cost target? H0 is no Pareto improvement over one model and simple confidence deferral. H1 is better risk–coverage under matched expected cost. Oracle complements hard candidates but supplies no learnable supervision at deployment and misses some Forest even with labels. AFW-631767e8af9ec181, AFW-2efbdf80e00587e6, AFW-a9174676d2b56642. [Oracle](../../Docs/56-eight-model-oracle-and-regional-analysis.md) 

**Phase 6 probe.** P6-06 fixed averaging does not realize oracle, cascade/student untested.

**Adversarial limit.** Serious: dual forward cost and timing on mixed hardware, student learning objective and teacher labels confound, easy cases can dominate coverage. Independent source utility, measured forward cost and authorized fitting. Independently verify I11 and profile budget against simple cascade/single model.

**Contribution and closest work.** P05, X13, X12, P04, L13. B · Distillation/coverage precedents strong. A Pareto gain with actual inference budgets under spatial transfer would be meaningful.

**Statuses.** Untestable with existing artifacts · Substantial overlap with existing literature · Better suited to a subsequent publication.

**Remaining.** Prototype and profile with independent groups only after I11. 6–12 d, 20–80 GPU h. Depends on I11. Weighted planning score 30.0–42.5.

## 19. I09 · O2

**Question.** Engineering/explanatory. Does adjudication-informed training improve independent Forest boundary predictions without interior harm? Reliable ambiguity information mitigates inconsistent supervision. Gains only on original noisy labels or interior degradation challenge its utility.

**Historical evidence.** **Question and hypothesis.** Does disagreement-aware supervision improve independent forest boundaries without harming correct interiors? H0 is no held-out benefit vs hard-label or boundary-weighted baselines. H1 is paired improvement on adjudicated masks and no interior degradation. Tiny-fit success means fitting noisy fixed labels is possible, insufficient to show robust training. AFW-98089777f6cb8f55, AFW-56678848209d1e7e, AFW-81d0f4bbefe289cf, AFW-3c85f7e896e89962. [Tiny fit](../../Docs/29-tiny-data-fitting-diagnostic.md) · [Shared errors](../../Docs/42-unified-cross-model-failure-audit.md) 

**Phase 6 probe.** No legitimate ambiguity labels or independently checked model training.

**Adversarial limit.** Critical: ambiguity may be an observation or taxonomy limit. Serious: intervention changes effective class weights and sample sizes. Independent reference, comparable class/edge weighting, enough adjudicated support, matched training. Independent labels and a matched hard-label boundary baseline.

**Contribution and closest work.** X09, X10, X11, P04, L19. J · Ambiguity-aware prediction is established. An independently verified forest benefit must isolate class/boundary reweighting.

**Statuses.** Untestable with existing artifacts · Novelty not yet established · Requires substantial methodological or experimental work.

**Remaining.** Trustworthy labels then matched hard/uncertainty training and interior criteria. 8–15+ d, 30–100+ GPU h. Depends on I08/I03. Weighted planning score 25.0–48.8.

## 20. I18 · O6

**Question.** Explanatory transfer. Does a matched spectral benefit survive verified sensor/acquisition changes? Consistent band information may help in defined regimes. Reversal or disappearance under common semantics challenges portable gain.

**Historical evidence.** **Question and hypothesis.** Does physically consistent spectral representation improve Forest detection specifically under verified sensor/season transfer? H0 no interaction after matching scene support and optimizer. H1 consistent extra-band benefit in named transfer regime. Prior spectral perturbation and recipe trials did not isolate this regime. AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf. [Ablation history](../../Docs/34-mff-se-complete-investigation.md) · [Latest](../../Docs/55-eight-model-latest-retraining-results.md) 

**Phase 6 probe.** P6-08 no independent acquisition or controlled spectral transfer.

**Adversarial limit.** Critical: cannot establish acquisition transfer from existing archive. Serious: sensor and semantics may shift simultaneously. Verified independent acquisition and band/label comparability, matched controls. Actual independent dates and spatial support, matched channels/cost.

**Contribution and closest work.** X18, P01, X01, L1, P06. D/J · Strong prior work on cross-domain bands. A verified forest regime with controlled sensor/season and class-level effect required.

**Statuses.** Untestable with existing artifacts · Novelty not yet established · Better suited to a subsequent publication.

**Remaining.** Verify sensor/date/grid independence and matched channels/control budget. 8–15+ d, 50–120+ GPU h. Depends on I03/I17. Weighted planning score 27.5–51.2.
