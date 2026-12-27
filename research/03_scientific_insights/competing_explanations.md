# Competing explanations

The alternatives can coexist. “Would distinguish” describes missing evidence and does not authorize a new run.

## C1. Regional threshold headroom or weak ranking?

- **Operating-point mismatch.** Karak's retrospective mean Vanilla Forest F1 rises from 14.56% to 41.66% over threshold 0.50. This shows that a single threshold discards recoverable signal on those tiles. An optimistically selected threshold and prevalence effects qualify the estimate. Hangu's 27.93% to 29.78% leaves little analogous headroom.
- **Real differences in score separation.** The Karak MFF+SE high-recall precision pattern appears in three paired seeds despite similar global results. Finite-grid thresholds and fixed regional samples complicate interpreting this as a stable ranking change. Labels, prevalence, forest appearance, and valid coverage also vary.
- **Would distinguish.** Comparable class-conditional ranking with prevalence accounted for and a threshold measured away from the data used to choose it. IDs AFW-3c85f7e896e89962, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-81d0f4bbefe289cf, AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d. [Regional PR](../../Docs/30-large-dataset-validation-pr-analysis.md) · [Regional audit](../../Docs/34-mff-se-complete-investigation.md)

## C2. Shared supervision limits or shared representation limits?

- **Supervision disagreement.** Boundary enrichment and suspicious shapes motivate the concern. Many errors are far from known boundaries. Available Karak/Hangu FNF rasters lack finite labels and cannot establish historical mask accuracy or misregistration. Shared failures could come from correctly labelled difficult cases.
- **Representation or observation limits.** Models share source imagery, supervision, 128-pixel inference context and broad protocol choices. Changes between RGB and MS or model family fail to remove a common core, but they change representation and training together. All-zero inputs cover just 0.17% of the all-available shared-error intersection, limiting that specific input mechanism. Tiny fits succeed under a different regularization regime, so fitting capacity does not identify transfer or label accuracy.
- **Would distinguish.** Independent evidence about the labels, sensor acquisition and scene conditions associated with selected boundary and interior cases, with successful controls. IDs AFW-3c85f7e896e89962, AFW-81d0f4bbefe289cf, AFW-96611fd5a78299a1, AFW-87231692bbbc2ff4, AFW-98089777f6cb8f55, AFW-56678848209d1e7e. [Provenance](../../Docs/28-regional-source-provenance-followup.md) · [Shared errors](../../Docs/42-unified-cross-model-failure-audit.md) · [Tiny fit](../../Docs/29-tiny-data-fitting-diagnostic.md)

## C3. Fusion accelerates feature use, or the trajectories differ in their operating point?

- **Earlier use of multiscale representations.** The paired acceleration survives alignment of the crop/flip stream, optimizer budget and compatible initialization. This is consistent with different optimization dynamics. Full-width MFF+SE still changes SE placement relative to Vanilla and adds newly initialized tensors. A threshold-crossing event can arise through movement in score distributions.
- **Distributed redundancy or attenuation.** Weak mff4 output alongside encoder4 perturbation effects is compatible with alternate shallow fusion routes and bottleneck access. It is also compatible with low direct branch optimization or decoder attenuation. Perturbations demonstrate local dependence at the measured states. They cannot recover the training counterfactual of removing a branch from initialization.
- **Would distinguish.** Consistency of kinetics across seeds and across fixed versus threshold-independent criteria, completed component attribution with matched controls, and route influence that tracks performance on the same checkpoints. IDs AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe, AFW-cd072c9aa6e5b055, AFW-8c418ea06bc0f3da, AFW-81d0f4bbefe289cf. [Audit](../../Docs/43-training-pipeline-audit.md) · [Follow-up](../../Docs/47-paired-depth-followup-analysis.md)

## C4. Model specialization or unsystematic disagreement?

- **Predictable specialization.** The best-in-region model changes across filename groups, and the oracle is well ahead of fixed averaging. Some disagreement may be attributable to observable landscape or confidence cues.
- **Unpredictable or unstable tail disagreements.** The oracle uses ground truth and union size depends on roster and checkpoint choice. A few correlated sources, prevalence and chance variation can change the regional winner. Uniform averaging is only one deployable comparator and cannot establish how much model advantage is identifiable without labels.
- **Would distinguish.** Stable model advantages under independent support and observable pre-label signals associated with which model is right, plus direct accounting for all-model wrong cases. IDs AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Regional oracle](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

## C5. Benchmark change or genuine performance change after the leakage correction?

- **Leakage changes measured performance and eligibility.** Exact train exposure compromises 7 of 37 old test sources for large-trained checkpoints. Any pooled estimate on all 37 mixes exposure regimes.
- **Other methodological changes also matter.** The small and large suites differ in data distribution, size, crop exposure, weighting and evaluation geometry. Fixed-checkpoint geometry differences on the same 117 sources show a separate sensitivity. The correction neither estimates the leakage effect size nor explains why an earlier architectural ordering changed. Exact-content checks cannot establish broader spatial independence.
- **Would distinguish.** Provenance verified beyond exact duplicate matching and analysis with common source membership, geometry, metric and budget. IDs AFW-5477d53a2e6165fa, AFW-861697b7ade67956, AFW-52da415847f52307, AFW-3c85f7e896e89962, AFW-b5e8d7dfa8ae66bc. [Cross-collection provenance](../../Docs/41-small-large-membership-and-provenance.md) · [Inference geometry](../../Docs/7-sampling-test-and-model69-comparison.md)
