# Candidate research ideas

A uses existing evidence, B adds a focused method, C is longer-horizon. Expected results are hypotheses. No effect size is assumed. Time estimates are focused researcher time plus compute, separate from external review. Each proposal depends on the provenance/fit-boundary rules in [context](ideation_context.md). Literature IDs refer to [Phase 4 novelty](preliminary_novelty_assessment.md) and [publication literature](../igarss_2027/literature_and_novelty_assessment.md).

## O5. Geospatial evaluation protocols

### I01 · A · Decompose legacy window scores

**Question and hypothesis.** Does the paired legacy-vs-quadrant difference persist with the same labelled pixel support and unit weights? H0 is no material paired movement after harmonization. H1 is movement from repeat weighting/context with a distinguishable component. Existing effects are ~1.9 pp IoU per model, with stable checkpoint rank and ≤0.10 pp between them within either geometry. AFW-5477d53a2e6165fa, AFW-861697b7ade67956. [Geometry](../../Docs/7-sampling-test-and-model69-comparison.md)

**Minimum and baselines.** Use one frozen checkpoint/small validation subset, verify coordinate coverage, compare legacy replicated window counts, same-support inverse-multiplicity counts, and fixed quadrant predictions on the same restricted support. Compare unique-pixel stitching separately in I02. Verify on a second checkpoint and paired source intervals if needed. If movement disappears, historical discrepancies are explained within the tested reweighting contrast. If it persists, discuss context/aggregation. Requires historical evaluator, data or window scores, manifest, fixed weights. Low–medium, 0–4 GPU h if needed, 1–2 days. L1/L18 and N5 anticipate tiling; controlled forest-specific decomposition supports A or A-alt.

### I02 · B · Full-support stitched inference sensitivity

**Question and hypothesis.** At fixed 128-pixel crop size, do quarter tiling and overlapping stitched probabilities lead to different forest conclusions? H0 is stable class errors and model ranks. H1 is source-consistent edge/interior or ranking changes. The earlier comparison mixes context, coverage and repeat counts. AFW-5477d53a2e6165fa, AFW-861697b7ade67956, AFW-2efbdf80e00587e6. [Geometry](../../Docs/7-sampling-test-and-model69-comparison.md) · [Latest](../../Docs/55-eight-model-latest-retraining-results.md)

**Minimum and baselines.** I01 coordinate audit first. Compare quadrants, uniform mean stitched probabilities with known origins including far edges, and predeclared one optional taper. Same normalized source, threshold, mask and panel/color. Check seams at inference edges separately from annotation edges. Negative result is a robust geometry conclusion for this support. Risks include multiple stitching rules, clipping, truncated last rows, and no exact historical code. Moderate, 2–6 GPU h capped for 1–2 weights after pilot, 2–3 days. Full-coverage benchmark reproducibility lesson, A-alt or later; overlapping probability stitching is established (N5/L18).

### I03 · C · Verified footprint and date transfer ladder

**Question and hypothesis.** Do forest metrics and relative conclusions survive progression from exact-disjoint to geographically and temporally separated support? H0 is stability within uncertainty under defined strata. H1 is predictable degradation or reversals at larger gaps. Seven old small-test contents in large training are confirmed, while geographic independence is unverified. AFW-52da415847f52307, AFW-3c85f7e896e89962, AFW-5477d53a2e6165fa. [Membership](../../Docs/41-small-large-membership-and-provenance.md)

**Minimum and baselines.** Inspect verified footprint/date availability and match first. If viable, pin nested separations with comparable class support. Compare fixed original models on genuine new independent targets where possible, otherwise controlled re-splits with equal budgets, against source-disjoint and scene-matched baselines. Separate map accuracy from transfer (N5). If gap disappears, report robustness over verified range; if coverage fails, report provenance limitations. High, 6–12+ researcher days plus external inputs; fixed inference <8 GPU h versus new matched runs 30–100+ h. JARS; no Jan dependency. Differs from assuming a filename prefix is a spatial block.

## O1. Regional recoverability

### I04 · A · Separate ordering from cutoff and prevalence

**Question and hypothesis.** Is Karak’s finite-grid contrast due only to thresholds/composition? H0 is no consistent ranking advantage after comparable source support and control for prevalence. H1 is residual ordering differences. Karak tested-grid precision difference 35.00 vs 26.54% at recall ≥0.80, global ordering reversed; six tiles reused. AFW-3c85f7e896e89962, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-81d0f4bbefe289cf, AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d. [PR](../../Docs/30-large-dataset-validation-pr-analysis.md)

**Minimum and baselines.** Cache-only exact PR with ties, per-source class support and matched recall, pooled and macro-source reporting, leave-one-source sensitivity, plus prevalence-standardized PR as a sensitivity under stated assumptions. Compare 0.50, historical grid, exact rank and a fixed anchor prevalence. Sources with one class are reported and excluded from undefined contrasts. Null result limits prior ranking language while preserving operating-point evidence. Low, 2–6 CPU h and 1–2 days, no GPU. L16–L17 and N1 establish calibration and prevalence methods; A's applied contribution is distinguishing failure types.

### I05 · B · Grouped threshold transfer with a global fallback

**Question and hypothesis.** Do source-group-aware, partially pooled thresholds improve Forest recall at a prespecified precision floor or Forest IoU on held-out sources? H0 is no stable gain over global threshold with equal fit data. H1 is improved transfer across held-out supports without minority precision collapse. Karak improved in-sample while Hangu did not. AFW-3c85f7e896e89962, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-81d0f4bbefe289cf. [Regional PR](../../Docs/30-large-dataset-validation-pr-analysis.md)

**Minimum and baselines.** Depends on I04 and O5 eligibility. Nested source groups, threshold fit only on inner folds, deterministic fallback for sparse/unknown contexts. Compare equal-information global 0.50/validation-selected threshold against shrinkage toward global; regional grouping only if pre-label known. Report unchanged ROC ordering under monotone maps on a fixed group and possible pooled rank change. Negative result quantifies nonportable headroom. Medium, 4–8 CPU h and 1–3 days, no GPU. N1 calibration prior art. Conditional Jan A, useful even if the substantive result is a validated constraint.

### I06 · C · Transport score policies across acquisitions

**Question and hypothesis.** Is the recoverability gap due to group prior changes alone? H0 is sufficient class-prior correction given stable class-conditional score distributions. H1 is residual class-conditional shift invalidating transported policies. Regional PR heterogeneity supports the question, with unknown lineage and one dataset against attribution. AFW-3c85f7e896e89962, AFW-81d0f4bbefe289cf, AFW-2efbdf80e00587e6. [PR](../../Docs/30-large-dataset-validation-pr-analysis.md) · [Lineage](../../Docs/41-small-large-membership-and-provenance.md)

**Minimum and baselines.** In conjunction with I03, certify independent target dates and score supports. Compare global/fixed, source-calibrated, prior-adjusted and small-label local references without target test feedback. Stratify by acquisition; report unmet shift assumptions. No improvement pinpoints differences beyond a prior-only account. High, 5–10 days plus data access, cache/fixed inference 0–8 GPU h; full extension more. N1/L9/L16. JARS direction, distinct from same-region retrospective sweep.

## O2. Hard pixels

### I07 · A · Shared-error geography with boundary/interior denominators

**Question and hypothesis.** Does common error enrichment near label transitions coexist with materially different interior Forest omission after matched support? H0 is no stable enrichment beyond prevalence/composition. H1 is a reproducible boundary/interior profile across roster variants. Historical original9 rates 31.94% near edges and 2.84% far away, yet 93,340 far errors. AFW-3c85f7e896e89962, AFW-81d0f4bbefe289cf, AFW-87231692bbbc2ff4. [Audit](../../Docs/42-unified-cross-model-failure-audit.md)

**Minimum and baselines.** Fixed roster and support, stratify boundary distance and true class, match per-tile prevalence/validity and reference successful groups, compare agreed-wrong, disagreement, and agreed-correct. Report rates, counts and leave-source-out sensitivity. Distinguish any model roster effects from actual shifts. Avoid treating agreement or edge distance as annotation verification. Low, 2–8 CPU h and 1–2 days, no GPU. L5/L7/L12/N2 establish nearby diagnostics. Use as compact A panel if it addresses omitted Forest.

### I08 · B · Blinded reference review of severe and matched control cases

**Question and hypothesis.** Are shared failures enriched for independent label/time/registration discrepancies relative to matched successes? H0 is similar adjudicated rate on matched strata. H1 is excess discrepancy. Missing dated Karak/Hangu reference rasters and low all-zero flag coverage undermine causal conclusions from the archive. AFW-3c85f7e896e89962, AFW-81d0f4bbefe289cf, AFW-96611fd5a78299a1, AFW-87231692bbbc2ff4. [Provenance](../../Docs/28-regional-source-provenance-followup.md) · [Audit](../../Docs/42-unified-cross-model-failure-audit.md)

**Minimum and baselines.** I07 queue plus verified dated independent imagery, reviewers masked to prediction/error class, adjudication with uncertainty, known positives and controls, stratified sample ledger. Report reviewer agreement and robust counts. Disagreement may show insufficient evidence as well as reference uncertainty. Medium, 2–4 human days plus reviewer lead time, no GPU. N2/L19 established independent-reader methods. Optional January only with access; JARS expansion otherwise.

### I09 · C · Quantify reference ambiguity and its training consequence

**Question and hypothesis.** Does disagreement-aware supervision improve independent forest boundaries without harming correct interiors? H0 is no held-out benefit vs hard-label or boundary-weighted baselines. H1 is paired improvement on adjudicated masks and no interior degradation. Tiny-fit success means fitting noisy fixed labels is possible, insufficient to show robust training. AFW-98089777f6cb8f55, AFW-56678848209d1e7e, AFW-81d0f4bbefe289cf, AFW-3c85f7e896e89962. [Tiny fit](../../Docs/29-tiny-data-fitting-diagnostic.md) · [Shared errors](../../Docs/42-unified-cross-model-failure-audit.md)

**Minimum and baselines.** Require I08 with credible repeated labels and I03 eligibility. Start with estimated mask disagreement on a fixed sample, then one Vanilla training control and one ambiguity-aware objective with matched compute and seeds after pilot. Baselines hard consensus and same-boundary attention without uncertainty. Null limits label-noise intervention. Risks reader consensus bias, label leakage and uncertain sample size. High, 8–15+ researcher days and 30–100+ GPU h after labeling. N2/L16/L19. Later journal if independent evidence supports mechanism.

## O3. Usable complementarity

### I10 · A · Class-conditioned hard-candidate coverage and rescue/harm

**Question and hypothesis.** Does a fixed expert pair show stable, class-specific complementary correctness across eligible sources? H0 is coverage beyond best single that is unstable or largely cancelled by equal-cost fusion. H1 is stable rescue/harm profiles with useful headroom. Latest 92.03% label-assisted accuracy vs 82.51% equal probabilities and 41,206 extra all-model Forest misses under accuracy selection. AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-2efbdf80e00587e6, AFW-a9174676d2b56642. [Oracle](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

**Minimum and baselines.** Use cached maps for one prespecified CNN–transformer pair and fixed roster sensitivity. Decompose agreed-right, agreed-wrong, disagreement, and signed Forest/nonforest rescue/harm. Compare validation-chosen single, global mean, confidence chooser. Source sensitivity and policy-specific denoms. If experts miss the same Forest supports, document the candidate constraint. Low, 3–8 CPU h and 1–2 days. L7/L8/L13/N3. Compact appendix or later B setup, no inferential claim about utility.

### I11 · B · Grouped low-capacity selector at matched inference cost

**Question and hypothesis.** On disagreements, can observable margins and local context predict which expert is right? H0 is no held-out improvement over equally informed fixed stacking/mean/confidence rules. H1 is reduced Forest omission at comparable FP cost with stable paired improvement. Fixed combinations captured little of the oracle; that is a risk and a useful baseline. AFW-631767e8af9ec181, AFW-2efbdf80e00587e6, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6. [Oracle](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

**Minimum and baselines.** I10 first. Nested source-disjoint low-capacity logistic selector, decision and features fixed before audit. Use only pre-label features. Compare same-roster global logistic stack, equally informed controls, strongest frozen single and abstention with coverage. Count forwards even if cached in development. Null is a useful limit only at documented sample and model capacity. Medium, 6–16 CPU h and 2–4 days, no GPU on maps. N3/L8/L13. Conditional scout if A on track; distinct later B only after transfer and practical trade-offs.

### I12 · C · Cost-aware selective inference and distillation

**Question and hypothesis.** Can an inexpensive first model defer selectively to a second or transfer useful diversity to a student under an explicit Forest omission/cost target? H0 is no Pareto improvement over one model and simple confidence deferral. H1 is better risk–coverage under matched expected cost. Oracle complements hard candidates but supplies no learnable supervision at deployment and misses some Forest even with labels. AFW-631767e8af9ec181, AFW-2efbdf80e00587e6, AFW-a9174676d2b56642. [Oracle](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

**Minimum and baselines.** I11 portability first. Quantify deferred-area burden and if non-unit costs, compare at measured forward budget. Use out-of-fold teacher predictions, one student and identical supervised student control, plus confidence cascade. Independent acquisition required for broad transfer. Null shows specialist decisions are unstable or expensive. High, 6–12 days and 20–80 GPU h plus deployment timing. N3 (selective prediction, stacking and distillation are prior art). Later B or JARS, no January dependency.

## O4. Deep representations, training and transfer

### I13 · A · Measure efficiency across prespecified targets and rank

**Question and hypothesis.** Does earlier MFF+SE arrival survive endpoint choice and matched time/updates? H0 is an advantage only for a narrow retrospective target or threshold. H1 is an earlier band across attainable targets and rank metrics. Paired lead at 54.5% and disadvantage in wall time at 53%, Vanilla-only 54.8% crossing. AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Paired analysis](../../Docs/47-paired-depth-followup-analysis.md)

**Minimum and baselines.** Freeze quality/grid endpoints, plot restricted early area and time/update curves. Treat unreached targets as censored and avoid comparing same epoch as same wall time. Reuse retained early scores/weights if verified for PR; without them limit ranking analysis. Control Vanilla same compatible init/input stream. Negative narrows efficiency to an illustrative target, which is scientifically informative. Low, 1–2 days, cache 0 GPU or ≤3 h retained scores inference. L11/L12, N4. Context panel or later C.

### I14 · B · Distinguish stage information from path redundancy

**Question and hypothesis.** Does breaking spatial correspondence specifically in the alternate encoder4 paths harm Forest predictions beyond sham/matched norm effects? H0 changes follow intervention scale or distribution. H1 a selective stage/path difference persists. Stock mff4 zero changed ≤2 labels across checkpoints, while paired stage-4 shuffles changed many and later greater sensitivity did not raise IoU. AFW-81d0f4bbefe289cf, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Audit](../../Docs/43-training-pipeline-audit.md) · [Interventions](../../Docs/47-paired-depth-followup-analysis.md)

**Minimum and baselines.** Use paired retained matched steps. Contrast alternate-path, direct-path and both, with sham, within-source shuffle/moment-matched controls, intact scores and matched affected area. Compare probability change and Forest IoU, and localize interventions to a fixed support. Unequal interventions do not identify natural mediation. Medium, 2–4 days and 1–8 fixed-inference GPU h; verifies route dependence only. N4/L12. Potential C component, with no new architectures needed for scout.

### I15 · C · Complete the matched component factorial across seeds

**Question and hypothesis.** Is earlier ranking or transfer attributable to MFF, SE, or their interaction under matched controls? H0 contrasts lack a repeatable component effect at fixed budget. H1 a component or interaction replicates across seeds on a frozen endpoint. Paired SE-only paused at epoch 16, corresponding MFF-only no execution. Stock family evidence mixed. AFW-cd072c9aa6e5b055, AFW-8c418ea06bc0f3da, AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe. [Factorial follow-up](../../Docs/47-paired-depth-followup-analysis.md)

**Minimum and baselines.** I13/14 gates. Finish missing equal-budget arms using existing matched architecture/configuration where reproducible; record control validity before adding a second replicated seed family. Compare neither/main effects/interaction on common curves and held-out support, with paired init and crops. Null updates the mechanism hypothesis without declaring equivalence absent precision. High, 5–10 days, ~30–80 GPU h initial controlled work, full replicated design may exceed range. L11/L12/N4. Later C, atypical deadlines make January unsuitable.

## O6. Conditional spectral value

### I16 · A · RGB/MS paired class rescue by observable scene stratum

**Question and hypothesis.** Are MS benefits concentrated in prespecified scenes or simply score-threshold trade-offs? H0 is no source-stable association at common recall or FPR. H1 MS yields repeatable Forest rescue in chosen strata. Loss-selected MS ranks higher within latest families, but recall and selection can reverse. AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d. [Latest](../../Docs/55-eight-model-latest-retraining-results.md)

**Minimum and baselines.** Use cached same-architecture Vanilla RGB/MS pairs as primary, SegFormer recipe-confounded secondary, then lock class-/source-wise rescue, score cut and pre-label strata (e.g. image-derived illumination or texture). Label prevalence is diagnostic, never a deployment feature. A null narrows generic band claims and reduces training cost. Low, 2–8 CPU h, 1–2 days. L1/L15/N6 make stand-alone spectral comparison weak. Later D scout.

### I17 · B · Match projection with informative versus neutral extra bands

**Question and hypothesis.** With the same input width, compatible initialized RGB projection and optimizer, does adding physical measured bands improve Forest ordering beyond an RGB-only neutral-channel control? H0 no reproducible signal. H1 stable Forest benefit in I16’s predeclared stratum. RGB-preserving MS initialization gained ~0.71 pp test IoU over the matched optimizer-transfer reference in one screen. Repeating an unpaired SegFormer screen would not isolate input information. AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d. [Screen](../../Docs/51-segformer-frozen-test-comparison.md) · [Recipes](../../Docs/54-eight-model-latest-retraining-plan.md)

**Minimum and baselines.** Freeze a single architecture, normalize neutral columns to zero after train-only normalization, separate 3→11 physical from 11→18 deterministic indices, pin clip/optimizer/order/compatible weights, compare first matched pair and replicate before arguing general benefit. A negative result constrains spectral benefit for this representation and epoch budget. Medium-high, 3–6 days and 20–60 GPU h. L1/L15/N6, limited January case only if unrelated priority work completes; natural later D.

### I18 · C · Spectral value under acquisition transfer

**Question and hypothesis.** Does physically consistent spectral representation improve Forest detection specifically under verified sensor/season transfer? H0 no interaction after matching scene support and optimizer. H1 consistent extra-band benefit in named transfer regime. Prior spectral perturbation and recipe trials did not isolate this regime. AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf. [Ablation history](../../Docs/34-mff-se-complete-investigation.md) · [Latest](../../Docs/55-eight-model-latest-retraining-results.md)

**Minimum and baselines.** I03 + I16/I17. Confirm source acquisitions and physically comparable band definitions before fitting. Compare matched RGB, measured-only and index-enriched representations across independently held-out conditions, preserve derivations from physical bands. Negative result is a documented transfer bound. High, 8–15+ human days plus external data and ~50–120+ GPU h. N6/L1/L15, later D or JARS. Repetition of generic jitter excluded.

