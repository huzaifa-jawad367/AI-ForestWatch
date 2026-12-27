# Research opportunities

These briefs preserve scientific questions for the Phase 4 idea-bouncer. They do not select an architecture, method, experiment, venue or novelty claim.

## 1. Explain regional recoverability

**Question and motivation.** Why does moving a decision threshold recover much of one region's missed Forest while leaving another region weak? Karak's Vanilla mean best F1 was 41.66% versus 14.56% at 0.50. Hangu only moved from 27.93% to 29.78%. Stock MFF+SE also showed a repeatable Karak high-recall precision advantage on the same tiles despite little global advantage.

**Gap and significance.** The archived sweeps cannot separate portable local score differences from prevalence or in-sample optimism. A transferable distinction between score ordering and chosen operating point would explain why global performance or a single threshold can hide different kinds of regional failure. This contributes a diagnosis of transfer, with potential value beyond a few aggregate IoU points. IDs AFW-3c85f7e896e89962, AFW-d44a2d52bb09c6bb, AFW-f063e736aa0a4933, AFW-81d0f4bbefe289cf, AFW-01ad0125d35a62ae, AFW-1f40370ef0c8310d. [Regional PR](../../Docs/30-large-dataset-validation-pr-analysis.md)

## 2. Understand hard pixels across models

**Question and motivation.** Why do both CNNs and a pretrained transformer fail on some of the same pixels? Pooled shared errors concentrate near known-mask boundaries and persist far into interiors. The audited all-zero input condition accounts for very little of the common error, and both UNet variants fit selected training sources under relaxed regularization.

**Gap and significance.** Independent supervision quality, observation quality and scene difficulty remain entangled. Differentiating these causes would establish which aspects of reported error a model improvement can reasonably address and where comparison to the reference mask is a poor proxy for landscape correctness. IDs AFW-3c85f7e896e89962, AFW-81d0f4bbefe289cf, AFW-87231692bbbc2ff4, AFW-98089777f6cb8f55, AFW-56678848209d1e7e. [Tiny fit](../../Docs/29-tiny-data-fitting-diagnostic.md) · [Shared error audit](../../Docs/42-unified-cross-model-failure-audit.md)

## 3. Characterize usable complementary evidence

**Question and motivation.** When models disagree, what evidence observable at inference identifies whichever is right? The best-accuracy roster's oracle reached 92.03% accuracy versus 82.51% for mean probabilities, while that roster made more all-model Forest misses than the minimum-loss roster.

**Gap and significance.** Labels identify who is right only after the fact. Neither a higher oracle nor different retrospective regional winners show predictable specialization. Determining whether the gains follow stable evidence, class asymmetry or unstable errors could inform what model diversity actually buys under geographic shift. IDs AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d, AFW-a9174676d2b56642, AFW-93e66787b7d94cb6, AFW-2efbdf80e00587e6, AFW-e66a14cb51de06bf, AFW-7de44853671109de, AFW-94ad6412bc964580. [Oracle report](../../Docs/56-eight-model-oracle-and-regional-analysis.md)

## 4. Separate access to deeper representations from convergence and generalization

**Question and motivation.** How does a model use deeper representations when a direct skip has little output influence, and does that use explain finite-budget gains? The full-width variant reached one overlap target sooner. Encoder4 perturbation sensitivity increased by epoch 60 while its unperturbed Forest IoU declined from minimum-loss checkpoint to epoch 60.

**Gap and significance.** Single-seed kinetics, imperfect component attribution and perturbation artifacts leave causal questions open. A stronger account could distinguish useful representation elsewhere in the graph, redundant paths and a depth bottleneck, with a contribution in how fusion mechanisms are validated. The paused paired factorial is a missing comparison, while the earlier completed factorial has weaker controls. IDs AFW-a95560debbaf7889, AFW-3e2a2cfce6b8b7fe, AFW-cd072c9aa6e5b055, AFW-8c418ea06bc0f3da. [Architecture variants](../../Docs/34-mff-se-complete-investigation.md) · [Paired follow-up](../../Docs/47-paired-depth-followup-analysis.md)

## 5. Identify which evaluation claims transfer across geospatial protocols

**Question and motivation.** Which conclusions persist when spatial separation, input footprint and inference aggregation are treated explicitly? The leakage audit invalidated the old cross-collection test. A separate same-source comparison changed IoU and accuracy simply by changing crop pooling to quadrants.

**Gap and significance.** Exact-source exposure does not quantify inflation, and evaluation geometry currently changes context and weighting together. The exact historical paper protocol is unverified. A clear distinction between legitimate spatial transfer and metric changes caused by patch aggregation would improve comparability of forest-mapping results. IDs AFW-5477d53a2e6165fa, AFW-861697b7ade67956, AFW-52da415847f52307, AFW-3c85f7e896e89962. [Inference comparison](../../Docs/7-sampling-test-and-model69-comparison.md) · [Provenance](../../Docs/41-small-large-membership-and-provenance.md)

## 6. Locate the conditional value of spectral inputs

**Question and motivation.** Which forest scenes benefit from multispectral measurements after accounting for representation compatibility and model optimization? In the SegFormer search, an RGB-preserving MS projection improved test Forest IoU over the comparable MS optimizer-transfer reference by about 0.71 pp, with nearly unchanged recall. Across the latest RGB/MS recipes, checkpoint policy changes relative performance.

**Gap and significance.** The projection result is one seed, the optimal branches were selected adaptively, and the broader modality comparison carries initialization/clipping confounding. Knowing when additional spectral information actually changes ranking could provide a representation-level result, even if the best architecture remains unchanged. IDs AFW-aedf8a92e9bcc526, AFW-6e5c6e162575dff3, AFW-631767e8af9ec181, AFW-ddbb0a8f2873c16d. [SegFormer search](../../Docs/50-segformer-optimization-results.md) · [Frozen test comparison](../../Docs/51-segformer-frozen-test-comparison.md) · [Latest runs](../../Docs/55-eight-model-latest-retraining-results.md)
