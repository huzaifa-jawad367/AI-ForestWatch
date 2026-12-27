# AI-ForestWatch research brief

**109 training runs and the shift from architecture tuning to geographic generalization**

AI-ForestWatch uses Landsat imagery to segment Forest cover in Khyber Pakhtunkhwa, Pakistan. The registry contains **109 main training runs with saved execution evidence**, alongside diagnostics, evaluation records and planned work. The runs span different protocols. The conclusions below come from comparable subsets of that history. [Experiment registry](../01_experiment_registry/experiment_registry.md)

![Research progression from the small-set experiments to geographic validation](research_progression.png)

## What we changed

| Stage | What changed | What we learned |
| --- | --- | --- |
| Small dataset · 369 source tiles | Started with 128×128 stride-8 crops. Compared dense sampling with fresh Random-32, 16 and 8 crops at matched optimizer-update counts. | The original train Forest F1 rose from **62.7% to 90.8%** while validation fell from **54.5% to 47.3%**. Random crops still left roughly **40-point** train–validation F1 gaps. Crop overlap alone could not explain the problem. |
| Training recipe | Tested lower learning rates and class-weighted focal loss. Retained AdamW at 3e−4 for UNet, introduced moderate Forest weighting, and used Random-16 with paired geometric flips in the larger experiments. | Lower learning rates performed worse in the small-set screen. Weighting traded precision for recall and modestly improved Forest IoU in that screen. |
| Split and evaluation · 1,162 source tiles | Pinned the larger 929/116/117 source split, training-only normalization and unknown-label masks. Evaluated each 256×256 tile with four disjoint 128×128 quadrants. Audited exact overlap with the old data. | **Seven old small-test tiles were in larger-set training.** The corrected archive passed exact source/content checks, with geographic footprints still unverified. Fixed predictions lost **1.49 points of Forest IoU** when old footprint and repeated-pixel weights were applied in one audit. |
| Architecture and checkpoint controls | Tested UNet variants, RGB/MS SegFormer B3, full-width and paired MFF routes, and two checkpoint policies. | Eight paired archived comparisons showed higher accuracy and lower Forest recall under accuracy-selected checkpoints at 0.50. Seven also lost Forest IoU. Checkpoint selection and pixel weighting now serve as controls. |

[Methodology timeline](../01_experiment_registry/methodology_timeline.md) · [Established findings](../02_results_analysis/established_findings.md)

<div class="page-break"></div>

## Why we moved away from architecture optimization

- **Stock MFF+SE gave inconsistent gains.** In the original three-seed multispectral matrix, test Forest IoU averaged **52.78% for Vanilla UNet**, **52.20% for UNet+SE**, and **52.06% for stock MFF+SE**. Stock MFF+SE beat Vanilla in one of three seeds. Tiny-data tests showed both models could fit selected training tiles, while branch ablations showed little direct influence from the deepest stock fusion output at the saved checkpoints. Those observations leave the cause of poor geographic transfer open.
- **Full-width MFF+SE improved one convergence target.** In the matched 60-epoch comparison, it reached 54.5% validation Forest IoU at **6,510 updates** versus **12,555** for Vanilla. Observed peak validation IoU was **54.74% versus 54.94%**. The answer changed with the target and whether time was counted in updates or minutes.
- **SegFormer B3 also failed to establish a consistent Forest advantage.** In the latest seed-42 multispectral, minimum-loss comparison, Vanilla test recall and IoU were **75.08% and 53.40%** versus **67.60% and 50.63%** for SegFormer B3. Its RGB version reached **49.92% Forest IoU** in that roster. Pretrained encoder, optimizer and projection screens changed outcomes, so these numbers describe the recipes tested rather than an intrinsic CNN-versus-transformer advantage. [Training and architecture evidence](../02_results_analysis/established_findings.md) · [Paired full-width report](../../Docs/47-paired-depth-followup-analysis.md) · [Latest model comparison](../../Docs/55-eight-model-latest-retraining-results.md)

## What Phases 1–6 contributed

| Phase | Outcome |
| --- | --- |
| **1 · Registry** | Recovered runs, hypotheses, split versions, checkpoint rules and missing information. |
| **2 · Retrospective** | Compared eligible cohorts and identified persistent overfitting, inconsistent architecture gains and shared errors. |
| **3 · Scientific debate** | Challenged explanations involving optimization, geography, spectral information and reference quality. The IGARSS assessment prioritized a focused, testable research question. |
| **4 · Ideation** | Converted six scientific opportunities into 18 concrete ideas. |
| **5 · Cross-field synthesis** | Refined the ideas using spatial validation, calibration and model selection literature. Added cost-sensitive checkpoint and reference-sensitivity proposals. |
| **6 · Hypothesis validation** | Ran eight lightweight archival probes. Prevalence changed regional rankings, while exact regional comparisons remained sensitive to individual sources. Oracle scores showed possible complementary coverage, while a simple confidence rule matched averaging outside ties. |

Phase 7 stress-tested the portfolio. The transfer-focused reassessment moved regional recoverability and independent validation ahead of standalone checkpoint or evaluation audits. [Research state and phase links](../research_state.md) · [Transfer-focused reassessment](../07_proposal_debate/transferability_reassessment.md)

## The new direction

**When can a forest map recover missed Forest by changing its decision threshold at a fixed false-positive burden?** **Track A** measured recoverability and tested local calibration on frozen scores. It found large regional differences and no robust advantage for the tested adaptation rules. **Track B** would test whether those findings recur on independently verified geographies and references. **Tracks C and D** would test whether extra spectral measurements or complementary model predictions address errors that a threshold cannot recover. [Four-track roadmap](../igarss_2027/regional_recoverability_research_direction.md) · [Track A results](track_a_results.md)
