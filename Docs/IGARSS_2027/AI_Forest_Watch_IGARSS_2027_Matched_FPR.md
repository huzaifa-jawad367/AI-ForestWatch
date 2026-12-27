# AI Forest Watch IGARSS 2027 Matched FPR

[PowerPoint deck](AI_Forest_Watch_IGARSS_2027_Matched_FPR.pptx)

Slide text extracted from PowerPoint. Figures and layout are in the deck.

## Slide 1

AI FOREST WATCH  /  IEEE IGARSS 2027
Regional recoverability in
multispectral forest segmentation
When can a local threshold recover Forest recall?
Faculty research briefing   /   Updated 26 Dec 2026 00:35 UTC

## Slide 2

OVERVIEW
The evidence supports a geographic diagnosis
A threshold can recover some missed Forest pixels. The amount of recoverable recall depends on where the model is deployed.
Track A report · research/08_track_a/track_a_report.md · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
02
109 historical training records
Architecture changes produced conditional gains. Vanilla UNet remained competitive under controlled comparisons.
Karak shows a large threshold gap
Karak pilot recall was 16.62% at 0.62% realized FPR. The held-label ceiling was 44.87% under a 5% cap.
Local calibration was unreliable at the 5% cap
The safeguard exceeded 5% FPR in 60.7% of settings. In Karak, 71 of 150 settings gained at least 2 recall points within the cap.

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
Set a 5% cap on held Non-Forest pixels for score comparisons. Track realized FPR separately for fitted cutoffs.
Track A report · research/08_track_a/track_a_report.md
05
Frozen score
Produce a Forest score for each valid pixel.
→
Remote cutoff
Fit on calibration sources and measure target recall and FPR.
→
Target ceiling
Use held labels to find the most recall possible at or below 5% FPR.
→
Interpretation
Low FPR leaves budget unused. A low ceiling signals weak ranking.
Use the same held pixels and FPR cap for ceilings. Report recall and realized FPR together for fitted cutoffs.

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
At different realized FPRs, pooled recall/FPR was 44.66% / 5.26%, local was 52.29% / 14.95%, and shrinkage was 41.40% / 5.14%.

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
A 5% calibration target yielded different held FPRs
Pilot means across six training runs per district · stitched stride 8 · frozen minimum-loss checkpoints
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
09
Transferred FPR: Karak 0.62%, Hangu 3.71%, Kohistan 3.51%. Ceiling bars use the 5% held cap.

## Slide 10

TRACK B · QUALITATIVE
The same score map can reveal different errors
Vanilla UNet-MS, seed 42. The transferred and retrospective cutoffs can yield different FPRs.
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv · qualitative_tile_selection.json
10

## Slide 11

TRACK B · INFERENCE GEOMETRY
Stride 8 changed average Forest IoU modestly
Same checkpoints and test pixels. Cutoff fixed at 0.50. Realized FPR can differ by evaluation geometry.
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

TRACK B · COMPLETED RESULTS
All 27 architecture-extension runs are complete
Snapshot 22 Dec 2026 · 09:42 UTC · nine completed jobs per architecture · one 18-channel recipe per job
Track B extension · architecture-extension/sliding-window/comparison.csv · architecture-extension/status.json
12
Architecture
Training + quadrant done
Stride-8 results saved
Planned
UNet + MFF
9
9
9
UNet + MFF + SE
9
9
9
SegFormer B3
9
9
9
Total
27
27
27
SegFormer B3 uses its established pretrained encoder and optimizer schedule. Comparisons reflect full model recipes.

## Slide 13

TRACK B · MATCHED RESULTS
Accuracy can hide large differences in Forest overlap
Each point is one fitted checkpoint at cutoff 0.50. Varying realized FPRs make this a default-behavior diagnostic.
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
13
Horizontal axis  Test accuracy     /     Vertical axis  Forest IoU

## Slide 14

TRACK B · MATCHED RESULTS
Default metrics and common-budget recall
Stitched stride 8, nine district-seed cells per recipe. Accuracy, recall and IoU use cutoff 0.50.
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
14
Architecture
Runs
Accuracy
Forest recall
Forest IoU
Ceiling ≤5% FPR
Vanilla UNet
9
84.89%
58.31%
35.38%
45.16%
UNet + SE
9
85.20%
57.70%
35.24%
45.52%
UNet + MFF
9
87.03%
56.19%
37.07%
49.10%
UNet + MFF + SE
9
85.71%
59.38%
37.15%
49.23%
SegFormer B3
9
87.63%
50.36%
34.92%
45.74%
Accuracy, recall and IoU describe default behavior. Use the held-label recall ceiling for comparisons under a common FPR cap.

## Slide 15

TRACK B · COMPLETED MATRIX
Highest Forest IoU at cutoff 0.50
Stitched stride 8 · cutoff 0.50 · three trained seeds per architecture and district
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
15
At the default cutoff, MFF has the highest mean IoU in Hangu. MFF+SE has the highest mean IoU in Karak and Kohistan.

## Slide 16

TRACK B · ALL 45 CHECKPOINTS
Transferred FPR varies across held districts
45 checkpoints, stitched stride 8. Transferred cutoffs target 5% on calibration sources.
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
16
Held district
Transferred recall
Realized FPR
Ceiling ≤5% FPR
Runs above cap
Karak
14.88%
0.44%
49.89%
0 / 15
Hangu
26.25%
2.69%
38.38%
2 / 15
Kohistan
44.72%
3.77%
52.58%
1 / 15
The ceiling is a held-label diagnostic. Transferred recall comes from the observed FPR shown in the table.

## Slide 17

TRACK B · QUALITATIVE AUDIT
The visual audit pairs identical tiles across models
All 45 score maps checked on 292 distinct held tiles across three filename districts.
qualitative_audit.py · qualitative_tile_counts.csv.gz
17
Quantitative coverage
Aggregate all three seeds at cutoff 0.50 and at a cutoff calibrated elsewhere for 5% FPR. Verify published confusion counts.
Spatial error groups
For mixed-class tiles, compare pixels within three pixels of the opposite valid label with pixels farther away.
Six matched examples
Use seed 42 for all five models. Show a median-prevalence tile and a high-disagreement tile from each district.

## Slide 18

TRACK B · QUALITATIVE AUDIT
Karak shows missed patches even in the strongest recipes
On the median-prevalence tile, MFF, MFF+SE and SegFormer found zero reference Forest pixels at cutoff 0.50.
Matched stitched prediction maps · qualitative_example_counts.csv
18

## Slide 19

TRACK B · QUALITATIVE AUDIT
Hangu combines Forest omissions and false alarms
At cutoff 0.50, MFF finds 3,068 Forest pixels and flags 1,423 Non-Forest pixels on the disagreement tile.
Matched stitched prediction maps · qualitative_example_counts.csv
19

## Slide 20

TRACK B · QUALITATIVE AUDIT
Kohistan has stronger overlap and localized misses
MFF+SE leads on district mean IoU. SegFormer detects zero reference Forest pixels on the high-disagreement tile.
Matched stitched prediction maps · qualitative_example_counts.csv
20

## Slide 21

TRACK B · SPATIAL ERROR AUDIT
Boundary recall at a matched FPR cap
Boundary / interior recall on mixed-class tiles. Each group uses its own held-label 5% FPR cap.
Track B frozen scores, boundary_fpr_summary.csv
21
Architecture
Karak
Hangu
Kohistan
Vanilla UNet
13.2% / 56.7%
15.5% / 58.1%
6.5% / 68.1%
UNet + SE
14.2% / 53.7%
16.3% / 60.6%
6.5% / 69.3%
UNet + MFF
13.8% / 63.0%
15.6% / 67.5%
6.6% / 69.0%
UNet + MFF + SE
14.6% / 68.7%
15.6% / 58.4%
6.7% / 69.6%
SegFormer B3
13.7% / 65.1%
13.8% / 54.3%
6.7% / 66.5%
Karak boundary recall is 13.7% for SegFormer and 13.2% for Vanilla UNet under the same cap.

## Slide 22

TRACK B · EXTERNAL EVIDENCE
An external forest product also misses the target
ForTy/GVFT · 8,190 resolved sites in nine geographic zones · cutoff calibrated on other zones
Track B external ForTy/GVFT operating_points.csv · doi.org/10.1038/s41597-026-08299-5
22
Six of nine zones exceeded the 5% target. An area-weighted sensitivity found four exceedances.

## Slide 23

PROPOSAL
The tested local calibration rule
The follow-up tested a safeguarded cutoff using a small, separate set of labeled local tiles.
Track A follow-up protocol and results
23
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
Report cap violations and recall gains within 5% FPR. A stricter secondary check also requires no FPR increase versus pooling.

## Slide 24

TRACK A · FOLLOW-UP RESULTS
Local calibration frequently exceeded 5% FPR
Four local labeled tiles per setting, 45 checkpoints. The methods achieved different FPRs on held tiles.
Track A follow-up report · research/08_track_a/followup/REPORT.md
24
Held district
Pooled recall / realized FPR
Adaptive recall / realized FPR
Karak
16.58% / 0.53%
44.92% / 5.19%
Hangu
27.57% / 2.93%
40.97% / 7.47%
Kohistan
45.56% / 3.90%
49.21% / 6.05%
Cap violations across settings were 60.7% for the safeguard and 6.9% for pooling.
Karak gained ≥2 pp within the cap in 71/150 settings. The prespecified no-FPR-increase criterion passed in 0/450 settings overall.

## Slide 25

ROADMAP
Tracks A and B are the paper’s core
Use low recall ceilings to decide whether Tracks C or D could explain additional failures.
Research direction update · Track A report · Track B provenance audit
25
A · Recoverability
Recoverability and bounded local adaptation evaluated.
→
B · Geography
All 45 fits complete. Report district-level effects and provenance limits.
→
C · Spectral value
Test whether matched RGB/MS scores improve the ceiling where thresholds stall.
→
D · Complementarity
Test lightweight fusion against averaging with matched information and cost.
A → B establishes the main result. C and D are conditional follow-ups that can proceed in parallel once data support is verified.

## Slide 26

MANUSCRIPT
Proposed IGARSS paper and faculty decisions
Regional Recoverability and Geographic Adaptation in Multispectral Forest Segmentation
Target venue · IEEE IGARSS 2027 · Track A and Track B results
26
Claim supported by current evidence
Held-label ceilings quantify discrimination at a common 5% cap. Transferred recall is paired with its realized FPR.
Evidence needed for a method contribution
Show a recall gain versus equal-information pooling on independent sources while controlling realized FPR.
Faculty decision points
Choose a held-source design within the existing data, an operational FPR target and a local labeling budget.

## Slide 27

AI FOREST WATCH
Can we do better than 83%?
What limits Forest detection on held-out districts?

## Slide 28

GEOGRAPHIC GENERALIZATION
Three problems to solve
Each problem calls for a different diagnostic.
Track A and Track B diagnostic framework
28
Optimization
Can the model learn the training distribution? Check loss curves, clipping and checkpoint timing.
Generalization
Do the learned features distinguish Forest from Non-Forest in a held-out district? Compare recall at the same FPR.
Decision-making
Can a threshold fitted on separate sources deliver useful recall within the false-positive budget?

## Slide 29

GEOGRAPHIC GENERALIZATION
SegFormer warrants a closer optimization check
Means across nine runs per recipe. Best epoch minimizes validation loss.
Track B validation histories, 45 runs
29
Recipe
Best epoch
Final train loss
Best val. loss
Final val. loss
Steps clipped
Vanilla UNet
23.8
0.0981
0.0986
0.1010
2.0%
SegFormer B3
4.1
0.0717
0.1020
0.1248
25.2%
Training loss falls while validation loss rises
Check encoder and decoder learning rates, warmup, and multispectral input projection.

## Slide 30

GEOGRAPHIC GENERALIZATION
Recall rankings vary by district under a 5% FPR cap
Maximum recall under a common held FPR cap. The four UNet recipes had similar minimum validation losses.
Track B validation histories, 45 runs and Track B qualitative audit
30
Held district
Leading recipe
Vanilla recall
Leading recall
Gain
Karak
UNet + MFF + SE
46.1%
55.4%
+9.3 pp
Hangu
UNet + MFF
36.9%
42.7%
+5.8 pp
Kohistan
UNet + MFF + SE
52.48%
53.44%
+0.96 pp
Three-seed means. Cutoffs use held labels. Best mean validation losses for UNet variants ranged from 0.09847 to 0.09904.

## Slide 31

GEOGRAPHIC GENERALIZATION
Threshold adaptation cannot solve everything
A cutoff changes which pixels are called Forest. The ranking of the scores stays fixed.
Track A follow-up, four local tiles and a 5% target FPR
31
Some Karak settings used the available FPR budget
71/150 Karak settings gained ≥2 recall points within 5% FPR, with more false positives than pooling.
Local calibration often exceeded the budget
The safeguard violated the cap in 60.7% of settings versus 6.9% for pooling. The stricter no-increase criterion passed in 0/450.
Once a model reaches its recall ceiling at a fixed FPR, more recall requires better Forest versus Non-Forest discrimination.

## Slide 32

GEOGRAPHIC GENERALIZATION
Geography-aware training
Test whether training exposure by district limits geographic transfer.
Direction 1 of 5
32
Current baseline
Random-16 gives each source tile equal crop exposure. Districts with more tiles contribute more crops.
Controlled intervention
Sample a district uniformly, then a tile and a valid crop origin. Keep focal loss and the split fixed.
Readout
Compare held-label recall ceilings under a common 5% FPR cap. Report transferred recall with its realized FPR.

## Slide 33

GEOGRAPHIC GENERALIZATION
Learning objectives
Test whether training loss affects the ranking at low false-positive rates.
Direction 2 of 5
33
First comparison
Compare weighted focal loss with weighted cross-entropy using the original sampler and class weights.
Checkpoint control
Use the same weighted focal validation criterion, initialization and training budget in both arms.
If the signal warrants it
Investigate overlap or ranking objectives with the same geographic controls.

## Slide 34

GEOGRAPHIC GENERALIZATION
Conditional spectral value
Track C asks where multispectral inputs improve Forest discrimination.
Direction 3 of 5
34
Pair the modalities
Compare RGB and 18-channel inputs with compatible splits, pixel masks, initialization and optimization.
Locate the gains
Compare recall under the same held FPR cap and identify rescued Forest pixels by district.
Interpretation
A higher recall ceiling would show improved score separation on those held sources.

## Slide 35

GEOGRAPHIC GENERALIZATION
Focused SegFormer optimization
Test a targeted fine-tuning change against the current pretrained recipe.
Direction 4 of 5
35
What to inspect
Check gradient clipping by stage and whether encoder features drift early in training.
First intervention
Test separate encoder and decoder learning rates while holding the other settings fixed.
Readout
Measure validation behavior and the recall ceiling under the same held FPR cap.

## Slide 36

GEOGRAPHIC GENERALIZATION
Usable model complementarity
Track D asks whether model disagreement can improve decisions at inference.
Direction 5 of 5
36
Locate shared and complementary errors
Compare matched predictions by district. Use the label-aware oracle only to quantify headroom.
Test a usable baseline
Compare fixed score averaging with the best eligible single model using the same calibration sources.
Readout
Compare discrimination under the same FPR cap. Report transferred recall, realized FPR and inference cost.

## Slide 37

GEOGRAPHIC GENERALIZATION
Overnight results at a common FPR cap
2 of 6 runs complete as of 26 Dec 2026 00:35 UTC. Seed 42, Vanilla UNet-MS, stitched stride 8.
District / method
Baseline ceiling
New ceiling
Change
Transferred recall / FPR
Karak / district-balanced
47.23%
53.06%
+5.82 pp
16.85% / 0.45% → 13.78% / 0.43%
Karak / weighted CE
47.23%
47.39%
+0.15 pp
16.85% / 0.45% → 0.00% / 0.00%
Ceilings use held labels and the same 5% FPR cap. The last column shows the actual operating points after separate calibration.
Investigation queue and matched stitched score maps. Exploratory results.
37

## Slide 38

GEOGRAPHIC GENERALIZATION
Revised experimental roadmap
The first training comparisons use the completed district holdouts and calibration protocol.
Track A and Track B reports and geographic generalization investigation
38
Historical analysis complete
109 training records and leakage audit
Track B complete
45 checkpoints across three held districts
Track A complete
Threshold adaptation under an FPR budget
Training comparisons
2 of 6 training comparisons complete. Focused SegFormer test pending.
Representation and ranking
Evaluate conditional spectral value and recheck recoverability on improved scores.
Model complementarity
Test inference-time fusion if the matched predictions support it.
Complete
Remaining or in progress

## Slide 39

GEOGRAPHIC GENERALIZATION
A broader research question
If we pursue these directions, the paper can distinguish two sources of geographic failure.
Proposed paper framing for faculty discussion
39
Previous question
Can regional threshold adaptation recover geographic segmentation failures?
Broadened question
When are geographic forest segmentation failures caused by decision-threshold mismatch, and when do they require improved representation learning and geographic generalization?

## Slide 40

APPENDIX
How to read the reported numbers
Keep the archive, district holdouts and external product separate when interpreting the tables.
Project source index · Paths are relative to the AI Forest Watch repository
40
Historical evidence
research/01_experiment_registry/experiment_registry.md · Docs/55–56 · research/06_hypothesis_validation/
Track A and qualitative exhibits
research/08_track_a/track_a_report.md · research/09_track_b/results_portfolio/
Track B and external verification
research/09_track_b/overnight-district-pilot/ · research/09_track_b/external-forty-gvft/
Aggregation
District–seed means are descriptive. Seeds share geographic support. The three districts are the pilot’s geographic units.
