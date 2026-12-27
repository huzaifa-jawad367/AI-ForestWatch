# Ideation session

## Structural analysis before generating candidates

| Opportunity in Phase 3.1 order | Minimal case and status | Essential invariant and boundary | Transform and generated direction |
| --- | --- | --- | --- |
| O5 Protocol | One checkpoint, same source, two window operators. Descriptive contrast exists, decomposition absent. | Same pixel identity, known-label support and checkpoint. At the boundary, advancing stride may exclude pixels or increase repeated weight. | Weight map and prediction overlay separate support from context, motivating I01 and I02. Verified geo-block graph motivates I03. |
| O1 Region | One score map, two source groups. Retro thresholds exist, transfer unknown. | Rank preserved by strictly monotone transformations within identical support. Pooled ranks may change when groups have different transforms. Fit/test boundaries are source-level. | Exact PR and prevalence standardization expose operating points versus ordering, motivating I04 and I05. Transport across acquisitions becomes I06. |
| O2 Hard pixels | Two fixed model masks, one reference. Agreement observable, label correctness unknown. | No conversion of unknown edges into class edges, no consensus-as-ground-truth. Boundary threshold changes support. | Distance bands plus shared/unique errors and matched controls motivate I07–I09. |
| O3 Complementarity | Two different hard decisions. Exactly one matches a known binary label. Which is knowable beforehand remains unknown. | No labels or oracle channels at inference. Compare models on the same support. Track marginal cost of already-computed expert scores. | Rescue/harm conditional on disagreement and risk–coverage motivate I10–I12. |
| O4 Deep representation | Two paths from one stage on the same checkpoint. Single-zero and broad shuffle disagree. | Interventions change only the named route under controlled variants, and timing endpoints must be defined prospectively. | Multiple target crossings and spatial correspondence controls motivate I13–I15. |
| O6 Spectral | One architecture, RGB vs matched physical bands. Descriptive pair confounds the extra channels or training choices. | Derived indices remain consistent with source bands. Selection and training fit on train/validation only, and match pretraining opportunity. | Composition of paired rescue/harm by spectral group motivates I16–I18. |

## Framing passes and merge

Analogy-first used a targeted web pass with no Phase 5 synthesis. Clinical calibration separates discrimination from transport (I04–I06). Diagnostic-reader disagreement motivates independent reference review (I08–I09). Reject-option systems motivate a risk–coverage output rather than predicting an oracle gain (I10–I12). The analogues expose assumptions without importing claims from another domain. [Sources](preliminary_novelty_assessment.md)

The independent measurement framing targets fixed-support inference geometry, ordinal versus threshold effects, source-level error profiles, label-free expert selection, multi-target time and matched RGB/MS comparisons. The independent residual framing starts from the Karak/Hangu contrast, interior common errors, joint Forest misses, weak direct skip, eval weighting and projection-recipe confounding. The merge retains alternate ambition levels where they answer different questions, avoiding a second catalog entry for the same plot or baseline.

Rejected generation variants were simple reruns of low LR, generic MFF stacking, random crop changes alone, and claims that simple averaging supplies oracle accuracy. The empirical reasons are recorded in [context](ideation_context.md). All opportunities remain open. Proposed controls replace the confounded earlier test.

## Adversarial convergence

The cleanest publishable alternative to regional calibration is a fixed-weight protocol comparison with a reproducible support/aggregation decomposition. Its weakness is that general tiling sensitivity is known. Regional diagnostics are stronger as an applied question, but tiny reused source groups can defeat any transfer claim. The main package proceeds through two cheap scouts in order, and leaves a negative result eligible only if the limit is empirically well characterized. A learned expert gate could be a separate paper only if it improves on simple, equally informed alternatives and survives honest grouping. [Scout rules](minimum_viable_investigations.md) · [Complete ranking](prioritized_idea_backlog.md)
