# Professor discussion brief

## Research question

AI-ForestWatch uses Landsat imagery to segment Forest cover in Khyber Pakhtunkhwa. We compared UNet variants and SegFormer with RGB and multispectral inputs. The study now asks why a model can look better by one metric while missing more mapped Forest, and what evaluation practices make those differences interpretable. This is a discussion of options. The study direction and formal experiments are for us to decide.

## What we can already show

- **Checkpoint choice matters.** On the same 117 archived test tiles, all eight accuracy-selected checkpoints had higher accuracy and lower Forest recall than the loss-selected checkpoint on their own training trajectory. Recall fell **0.21–14.30 percentage points** and Forest IoU fell in seven. These are **eight paired recipes on one shared archive**, not eight independent geographic studies.
- **The choice changes with the cost of missing Forest.** For seven pairs the pooled preference switched when a missed Forest pixel was weighted **1.12–1.50 times** a false Forest prediction. The eighth was unstable. These ratios illustrate decision sensitivity; they are not measured forestry costs.
- **Regional patterns differ.** Stock MFF+SE outperformed Vanilla at common prevalence on the six Karak validation tiles, but omitting one tile reversed the high-recall precision contrast in two seeds. Regional calibration could be worth testing on independently eligible sources.
- **Evaluation geometry can change the answer.** With identical quadrant predictions, using the legacy footprint and repeated crop weights lowered one model’s Forest IoU from **53.40% to 51.91%**. The contribution of actual window context remains unknown.
- **Errors persist across models.** Vanilla and SegFormer share Forest misses well inside label boundaries. The oracle can exploit disagreements using known labels; the tested margin rule adds no behavior beyond two-model averaging. Neither result establishes errors in the masks.

Older small-test results for larger-trained models have seven exact training-source matches. The current archive is source-disjoint by the checked manifest and already inspected; it does not independently verify geography. [Evidence and figures](../06_hypothesis_validation/empirical_probe_results.md) · [Data lineage](../../Docs/41-small-large-membership-and-provenance.md)

## Six research questions

What makes Forest recoverable in some regions? Which errors are shared even between different model families? Can a model identify which predictions to trust without looking at reference labels? Do deeper features improve the final maps or help models reach useful quality sooner? Which conclusions survive changes in evaluation footprint and counting? In which scenes do added spectral measurements improve Forest decisions?

## Options to discuss

| January readiness | Option, scientific contribution and differentiation | Essential work and approximate resources |
| --- | --- | --- |
| Highest | **A. Checkpoint retention and Forest omissions.** Compare different retained epochs at the same cutoff and on identical pixels. Unlike recent forest threshold studies, this tests how saving an epoch changes class errors and policy preference. | Verify paired source counts and figure; choose the primary error measure; explain the exception and uncertainty. **2–4 focused days, no GPU.** |
| Conditional alternative | **T. Evaluation weighting and inference windows.** Separate repeated-pixel weighting from changed predictions, building on known tiling sensitivity. | Repeat with a second fixed checkpoint. Match window scores if context becomes a claim. **2–4 days; 0 GPU for reweighting, 2–6 GPU hours if inference is needed.** |
| Supporting case or later | **R. Regional recoverability.** Separate score ranking, prevalence and threshold. Stronger contribution asks whether a local rule beats the same-data global baseline elsewhere. | Check source leverage; fit/evaluate only on eligible separate support before claiming transfer. **2–4 CPU days for archive; longer for new data.** |
| Supporting case or later | **H. Shared errors and reference ambiguity.** Identify common interior omissions and test whether independent review supports a label-related explanation. | Boundary/interior counts now, blind dated reference review later. **1–2 CPU days now; 2–4+ days plus reviewer access later.** |
| Later | **B. Useful model complementarity.** Test a genuinely distinct, label-free signal at equal information access and measured inference cost. | Strong single/mean/stack baselines and held-out sources. **2–4 CPU days for scoping; up to 20–80 GPU hours for a later student study.** |
| Later | **C. Deep representations and time to target.** Test if earlier useful performance and increased use of deeper pathways are connected. | Multiple endpoints, matched sham interventions and complete paired MFF/SE comparisons across seeds. **1–2 days for logs, 30–80+ GPU hours for later factorial work.** |
| Later | **D. Conditional spectral value.** Separate additional physical observations from indices and optimization. | Match projection, clipping and training. Assess Forest utility in defined scenes. **1–2 CPU days for archive; 20–60 GPU hours for matched training.** |
| Journal extension | **J. Independent regional and reference validation.** Test which policy findings survive verified new acquisitions and independent mask review. | Verify data rights, dates, footprints and references; choose transfer or representative map accuracy as target. **6–12+ days plus external lead time.** |

The strongest January options are A and T. R or H can provide one supporting result if it serves the chosen question. Two January submissions would overlap or require new evidence beyond the available time. A later B study could stand independently; J would be a substantive extension with independently sourced evidence. [Related work](final_novelty_assessment.md) · [Full options](complete_research_portfolio.md)

## Decisions for the meeting

1. Which decision should the paper illuminate: model retention, where recall can be recovered, or how scores change with evaluation support?
2. Which is the most appropriate Forest endpoint for the intended use? Does a hypothetical cost ratio help explain it?
3. Is there independently verified imagery or a reference source for geographic transfer or mask adjudication? What belongs in the January paper if there is none?
4. Is a small second-checkpoint geometry repeat enough, or would we need real window-context evidence before selecting T?
5. Which later study merits a separate scientific question and dataset?

Planning targets are Dec 16–20 for decisions, Jan 2 for essential evidence, Jan 6 for a draft and Jan 7–10 for review. IGARSS full papers allow four pages plus references and are due **Jan 11, 2027, 23:59 Anywhere on Earth**. [Official submission](https://2027.ieeeigarss.org/papers.php) · [Paper kit](https://2027.ieeeigarss.org/Papers/paper_kit.php)


## Follow-up for the next professor discussion

The [transfer-focused portfolio](transferability_reassessment.md) reassesses these options after the author's feedback. Its leading scientific questions concern regional recoverability, geographic transfer, spectral information and conditional fusion. [External data and effort](external_validation_options.md) includes a no-retraining option using public forest scores joined to expert reference sites. Checkpoint and geometry results remain valuable controls. The choice of a paper, a definition of Forest and which external evidence is sufficient remain open for this discussion.
