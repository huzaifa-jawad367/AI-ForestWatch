# AI Forest Watch IGARSS 2027

[PowerPoint deck](AI_Forest_Watch_IGARSS_2027.pptx)

Slide text extracted from PowerPoint. Figures and layout are in the deck.

## Slide 1

AI FOREST WATCH  /  IEEE IGARSS 2027
Regional recoverability in
multispectral forest segmentation
When can a local threshold recover Forest recall?
Faculty research briefing  ·  Results through 20 Dec 2026 · 21:48 UTC

## Slide 2

OVERVIEW
The evidence supports a geographic diagnosis
A threshold can recover some missed Forest pixels. The amount of recoverable recall depends on where the model is deployed.
Track A report · research/08_track_a/track_a_report.md · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
02
109 historical training records
Architecture changes produced conditional gains. Vanilla UNet remained competitive under controlled comparisons.
Karak shows a large threshold gap
At a 5% target FPR, transferred recall was 16.6% and the frozen-score ceiling was 44.9%.
Local adaptation remains the open experiment
The tested local and shrinkage rules did not reliably improve recall under the same realized false-positive cap.

## Slide 3

HISTORY
What the 109 historical runs established
The registry counts 109 main training records with execution evidence. It tracks 35 diagnostic attempts separately.
Phase 1 registry · Docs 2, 22, 35, 45, 50, 55–56
03
Experiment family
What changed
What we learned
Sampling and regularization
Dense crops → random-16 and matched update budgets
Early overfitting persisted. Crop redundancy alone did not explain the plateau.
Spatial leakage correction
Separated source tiles before cropping
Legacy scores and source-separated scores represent different evaluation conditions.
Architecture and modality
UNet variants and SegFormer B3 · RGB and MS
Gains depended on checkpoint, geography and metric. Vanilla UNet remained competitive.
Paired depth and oracle
Matched stream diagnostics and eight-model oracle
Early convergence and complementary errors motivated new hypotheses about transfer.

## Slide 4

RESEARCH SELECTION
Diagnostics narrowed the research question
The project moved from architecture rankings toward explanations that can be tested across geographies.
Phases 1–7 · research/06_hypothesis_validation/executive_summary.md · research/07_proposal_debate/
04
Phases 1–2
Recovered the runs and separated comparable protocols.
→
Phases 3–4
Debated failure modes and developed testable ideas.
→
Phases 5–6
Checked transfer assumptions and ran eight frozen probes.
→
Phase 7
Challenged novelty and prioritized geographic recoverability.
Controls retained: minimum validation loss, fixed evaluation support and explicit Forest omission metrics.

## Slide 5

METHOD
A recall ceiling separates two failure modes
Fix an allowable non-Forest false-positive rate (FPR), then compare operating points from the same frozen score map.
Track A report · research/08_track_a/track_a_report.md
05
Frozen score
Produce a Forest score for each valid pixel.
→
Remote cutoff
Fit on calibration sources and measure target recall and FPR.
→
Target ceiling
Sweep test labels retrospectively under the same FPR cap.
→
Interpretation
Large gap suggests room for adaptation. A low ceiling points to weak ranking.
The ceiling uses target labels. A deployable threshold must be fitted without those evaluation labels.

## Slide 6

TRACK A · RECOVERABILITY
Track A found large regional differences
Previously inspected larger AFW test archive · 117 sources across 16 regions · eight minimum-loss recipes
Track A report · research/08_track_a/track_a_report.md · tables/complete_regions.csv
06
Region
Observed Forest AP
AP at common 25% prior
Recall ceiling at 5% FPR
Abbottabad
33.80%
31.70%
9.20%
Hangu
11.40%
45.90%
19.40%
Haripur
68.10%
76.50%
53.10%
Karak
73.00%
82.60%
63.70%
Upper Dir
76.10%
57.50%
29.60%
Prevalence reweighting changes the ordering and leaves substantial regional variation in discrimination.

## Slide 7

TRACK A · ADAPTATION
Local fitting exceeded the false-positive budget
Two requested local labeled tiles · averages across eight checkpoints and three label draws
Track A report · research/08_track_a/track_a_report.md · tables/primary_policy_summary.csv
07
Local fitting reached 52.29% recall at 14.95% FPR. Pooled and shrinkage reached 44.66% and 41.40% recall, respectively.

## Slide 8

TRACK B · PROTOCOL
Track B evaluates a held district at a time
18 pilot fits cover 2 architectures × 3 held districts × 3 seeds. Each held district has a separate calibration set.
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv · Track B provenance and external results
08
Held district
Test tiles
Pilot model recipes
Seeds
Karak
66
Vanilla UNet-MS and UNet + SE-MS
42, 123, 2024
Hangu
40
Vanilla UNet-MS and UNet + SE-MS
42, 123, 2024
Kohistan
186
Vanilla UNet-MS and UNet + SE-MS
42, 123, 2024
Training uses random-16 crops. Stride-8 testing stitches 289 overlapping windows per 256 × 256 tile and scores each valid pixel once.
Archived tiles were assigned by filename district. Acquisition footprints remain unverified.

## Slide 9

TRACK B · BASELINE
Karak had the largest gap at the 5% target
Pilot means across six training runs per district · stitched stride 8 · frozen minimum-loss checkpoints
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
09
Realized FPR was 0.62% in Karak, 3.71% in Hangu and 3.51% in Kohistan. One Hangu run exceeded 5%.

## Slide 10

TRACK B · QUALITATIVE
The same score map can reveal different errors
Illustrative held tiles · Vanilla UNet-MS · seed 42 · same scores under two cutoffs
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv · qualitative_tile_selection.json
10

## Slide 11

TRACK B · INFERENCE GEOMETRY
Stride 8 changed average Forest IoU modestly
Same checkpoints and test pixels · 128-pixel windows · fixed threshold 0.50
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
11
Held district
Test accuracy
Forest IoU
Forest recall
Karak
87.07% → 87.48%
34.20% → 34.16%
45.64% → 44.19%
Hangu
82.52% → 83.61%
12.25% → 12.82%
59.75% → 59.04%
Kohistan
84.03% → 84.04%
59.09% → 58.94%
71.27% → 70.80%
Stride 8 improved Forest IoU in 12 of 18 pilot runs. Mean Forest recall fell in every district.
The legacy crop-pooled stride-8 sensitivity uses repeated pixel votes and a smaller footprint.

## Slide 12

TRACK B · CURRENT RESULTS
The three-architecture extension is in progress
Snapshot 20 Dec 2026 · 21:48 UTC · nine planned jobs per architecture · one 18-channel recipe per job
Track B extension · architecture-extension/sliding-window/comparison.csv · architecture-extension/status.json
12
Architecture
Training + quadrant done
Stride-8 results saved
Planned
UNet + MFF
6
5
9
UNet + MFF + SE
6
4
9
SegFormer B3
6
4
9
Total
18
13
27
SegFormer B3 uses its established pretrained encoder and optimizer schedule. Comparisons reflect full model recipes.

## Slide 13

TRACK B · MATCHED RESULTS
Accuracy can hide large differences in Forest overlap
Each dot is one completed architecture × district × seed result · cutoff 0.50 · available checkpoint pairs
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
13
Horizontal axis  Test accuracy     /     Vertical axis  Forest IoU

## Slide 14

TRACK B · MATCHED RESULTS
A common set of folds gives a fair interim comparison
Stitched stride 8 · means over 4 district–seed cells with all five model recipes evaluated
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
14
Architecture
Runs
Accuracy
Forest recall
Forest IoU
5% recall ceiling
Vanilla UNet
4
84.26%
59.47%
29.87%
43.36%
UNet + SE
4
85.05%
53.20%
27.80%
44.43%
UNet + MFF
4
86.64%
52.43%
29.25%
46.00%
UNet + MFF + SE
4
85.40%
58.76%
31.29%
47.45%
SegFormer B3
4
87.99%
49.36%
29.47%
42.76%
Matched cells  Karak 42 · Hangu 42 · Hangu 123 · Kohistan 123

## Slide 15

TRACK B · EXTERNAL EVIDENCE
An external forest product also misses the target
ForTy/GVFT · 8,190 resolved sites in nine geographic zones · cutoff calibrated on other zones
Track B external ForTy/GVFT operating_points.csv · doi.org/10.1038/s41597-026-08299-5
15
Six of nine zones exceeded the 5% target. An area-weighted sensitivity found four exceedances.

## Slide 16

PROPOSAL
A bounded adaptive threshold is the proposed method
Estimate a usable target cutoff from a small, separate local calibration sample and quantify how much headroom it recovers.
Proposed method · motivated by Track A baselines and Track B holdouts
16
1. Fit remotely
Fit a pooled operating point from development geographies.
→
2. Estimate locally
Use labeled local calibration sources to estimate the negative-score tail.
→
3. Limit the update
Shrink or fall back to the pooled cutoff when local evidence is weak.
→
4. Evaluate once
Apply to separate held sources. Compare recall and realized FPR.
Compare against equal-information pooling and local fitting. Success means higher recall under the same realized FPR cap.

## Slide 17

ROADMAP
Tracks A and B are the paper’s core
Use low recall ceilings to decide whether Tracks C or D could explain additional failures.
Research direction update · Track A report · Track B provenance audit
17
A · Recoverability
Measure headroom and test local-label baselines. Baseline experiments complete.
→
B · Geography
Complete the model matrix, verify footprints and replicate on external data.
→
C · Spectral value
Test whether matched RGB/MS scores improve the ceiling where thresholds stall.
→
D · Complementarity
Test lightweight fusion against averaging with matched information and cost.
A → B establishes the main result. C and D are conditional follow-ups that can proceed in parallel once data support is verified.

## Slide 18

MANUSCRIPT
Proposed IGARSS paper and faculty decisions
Regional Recoverability and Geographic Adaptation in Multispectral Forest Segmentation
Target venue · IEEE IGARSS 2027 · Track A and Track B results
18
Claim supported by current evidence
A transferred cutoff and a frozen-score ceiling reveal different geographic failures under a common FPR cap.
Evidence needed for a method contribution
Show a recall gain versus equal-information pooling on independent sources while controlling realized FPR.
Faculty decision points
Choose the independent benchmark, an operational FPR target and local labeling budget. Agree on the diagnostic paper fallback.

## Slide 19

APPENDIX
How to read the reported numbers
Keep the archive, district holdouts and external product separate when interpreting the tables.
Project source index · Paths are relative to the AI Forest Watch repository
19
Historical evidence
research/01_experiment_registry/experiment_registry.md · Docs/55–56 · research/06_hypothesis_validation/
Track A and qualitative exhibits
research/08_track_a/track_a_report.md · research/09_track_b/results_portfolio/
Track B and external verification
research/09_track_b/overnight-district-pilot/ · research/09_track_b/external-forty-gvft/
Aggregation
District–seed means are descriptive. Seeds share geographic support. The three districts are the pilot’s geographic units.
