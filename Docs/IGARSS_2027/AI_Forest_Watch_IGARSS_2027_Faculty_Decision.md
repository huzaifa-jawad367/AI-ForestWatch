# AI Forest Watch IGARSS 2027 Faculty Decision

[PowerPoint deck](AI_Forest_Watch_IGARSS_2027_Faculty_Decision.pptx)

Slide text extracted from PowerPoint. Figures and layout are in the deck.

## Slide 1

AI FOREST WATCH  /  IEEE IGARSS 2027
What should our paper
contribute?
Faculty discussion on geographic generalization
in multispectral forest segmentation
Agree on the paper claim and the experiments needed to support it

## Slide 2

GEOGRAPHIC GENERALIZATION
Decisions for this meeting
The paper can move forward with the completed diagnosis while the training comparisons finish.
AI Forest Watch research handoff
02
Choose the primary contribution
Make geographic recoverability the main result, and decide how much evidence a training method would need to join it.
Agree on the evidence standard
Compare scores on the same held pixels at a 5% false-positive rate (FPR) cap. Report transferred recall with its realized FPR.
Decide what makes the submission
Confirm the minimum remaining analyses and which spectral, fusion or optimization studies can wait.

## Slide 3

GEOGRAPHIC GENERALIZATION
Can the scores recover the Forest we miss?
Our question is how much failure comes from the cutoff and how much remains in the score ranking.
Historical registry and matched Track B evaluation
03
What prompted this question
Across 109 historical training records, added architectural complexity did not consistently improve Forest segmentation.
What we tested
45 checkpoints across three district holdouts. We kept evaluation pixels and masks fixed within each district.
How to read the results
The retrospective ceiling uses held labels under a common 5% FPR cap. A separately fitted cutoff shows what transfers.

## Slide 4

GEOGRAPHIC GENERALIZATION
Transferred cutoffs behave differently by district
The two recall columns answer different questions and use different operating points.
Track B, 45 checkpoints, stitched stride-8 evaluation
04
Held district
Transferred recall
Realized FPR
Recall ceiling ≤5% FPR
Karak
14.88%
0.44%
49.89%
Hangu
26.25%
2.69%
38.38%
Kohistan
44.72%
3.77%
52.58%
Karak leaves much of the allowable FPR unused. Hangu has the lowest ceiling, so even the best retrospectively chosen cutoff still misses most Forest pixels.

## Slide 5

GEOGRAPHIC GENERALIZATION
Local calibration recovered recall in some Karak settings
The tested safeguard often exceeded the budget, even with separate local labels.
Track A follow-up, four local labeled tiles and 450 paired settings
05
Karak had usable headroom in some settings
71 of 150 settings gained at least two recall points while staying within 5% FPR. Those settings used more FPR than pooling.
The rule struggled to stay within budget
The safeguard exceeded 5% FPR in 60.7% of all settings, compared with 6.9% for pooling.
A stricter question had a different answer
The original criterion also required zero increase in FPR versus pooling. None of the 450 settings met all three conditions.

## Slide 6

GEOGRAPHIC GENERALIZATION
Better score ranking is possible in some districts
Architecture and training comparisons use retrospective recall under the same held 5% FPR cap.
Track B three-seed means and seed-42 Karak investigation snapshot
06
Comparison
Matched-budget result
Interpretation
Karak / MFF+SE vs Vanilla
55.4% vs 46.1%
Architecture benefit in this district
Hangu / MFF vs Vanilla
42.7% vs 36.9%
A different variant leads in Hangu
Karak / balanced sampling
53.06% vs 47.23%
Early improvement in score ranking
Karak / weighted cross-entropy
47.39% vs 47.23%
Little change in the recall ceiling
Balanced sampling’s transferred recall fell from 16.85% to 13.78% at realized FPRs of 0.45% and 0.43%.

## Slide 7

GEOGRAPHIC GENERALIZATION
Three directions for the paper
The diagnostic paper can use completed experiments. A new method depends on further results.
Track A, Track B and the geographic generalization investigation
07
Direction
Proposed contribution
What would make it ready
Geographic recoverability
Explain when a cutoff can help and when the scores limit recall.
Verify the main figures, paired comparisons and sensitivity to held sources.
Geography-aware training
Test whether geographic exposure improves recall under a common FPR cap.
Replicate a useful gain across districts and seeds. Check what transfers.
Spectral or fusion methods
Test where added spectral information or complementary scores recover misses.
Show a gain on matched pixels against strong baselines at the same FPR.
Draft the geographic diagnosis now. Add the training result if it replicates. Keep spectral and fusion work conditional.

## Slide 8

GEOGRAPHIC GENERALIZATION
What would justify a stronger claim?
Use the same checks to decide whether a new method belongs in the paper.
Investigation plan and fixed-FPR evaluation protocol
08
First, verify discrimination
Complete the balanced-sampling and loss comparisons. Advance an arm if mean recall improves ≥2 points, at least two districts improve, and no district loses >2 points.
Then, check threshold transfer
Apply separately fitted cutoffs to held sources. Compare recall and realized FPR together, including the rate of cap violations.
Keep other investigations conditional
Use matched RGB/MS for Track C and fixed averaging for Track D. Treat the SegFormer optimization check as a separate experiment.

## Slide 9

GEOGRAPHIC GENERALIZATION
The proposed roadmap to submission
Tracks A and B provide the core evidence. The training investigation can extend the claim if it replicates.
Project milestones and current research handoff
09
Evidence in hand
Track A calibration and Track B district holdouts complete
Verify and freeze
Check paired results, source sensitivity and final figures
Choose the claim
Keep the diagnostic paper. Add a training result if replicated
Draft and review
Draft by Jan 6. Faculty review Jan 7–10. Submit Jan 11
Proposed experiment freeze on Dec 30, with Dec 31 for verification.
Green = complete. Gray = remaining, in progress or conditional.

## Slide 10

GEOGRAPHIC GENERALIZATION
What should we agree before we leave?
Proposed framing for faculty discussion
AI Forest Watch research direction
10
When do geographic forest segmentation failures come from a threshold mismatch, and when do they require better representation learning and geographic generalization?
Which claim should lead?
Use the completed geographic diagnosis as the core, with a training contribution conditional on replication.
What evidence is essential before freeze?
Agree on the 5% FPR comparison, source-level sensitivity, and the threshold-transfer check.

## Slide 11

Backup evidence
Protocols, quantitative results and qualitative examples

## Slide 12

HISTORY
What the 109 historical runs established
The registry counts 109 main training records with execution evidence. It tracks 35 diagnostic attempts separately.
Phase 1 registry · Docs 2, 22, 35, 45, 50, 55–56
12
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

## Slide 13

METHOD
A recall ceiling separates two failure modes
Set a 5% cap on held Non-Forest pixels for score comparisons. Track realized FPR separately for fitted cutoffs.
Track A report · research/08_track_a/track_a_report.md
13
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

## Slide 14

TRACK A · RECOVERABILITY
Track A found large regional differences
Previously inspected larger AFW test archive · 117 sources across 16 regions · eight minimum-loss recipes
Track A report · research/08_track_a/track_a_report.md · tables/complete_regions.csv
14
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

## Slide 15

TRACK A · ADAPTATION
Local fitting exceeded the false-positive budget
Two requested local labeled tiles · averages across eight checkpoints and three label draws
Track A report · research/08_track_a/track_a_report.md · tables/primary_policy_summary.csv
15
At different realized FPRs, pooled recall/FPR was 44.66% / 5.26%, local was 52.29% / 14.95%, and shrinkage was 41.40% / 5.14%.

## Slide 16

TRACK B · PROTOCOL
Track B evaluates a held district at a time
18 pilot fits cover 2 architectures × 3 held districts × 3 seeds. Each held district has a separate calibration set.
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv · Track B provenance and external results
16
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

## Slide 17

TRACK B · BASELINE
A 5% calibration target yielded different held FPRs
Pilot means across six training runs per district · stitched stride 8 · frozen minimum-loss checkpoints
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
17
Transferred FPR: Karak 0.62%, Hangu 3.71%, Kohistan 3.51%. Ceiling bars use the 5% held cap.

## Slide 18

TRACK B · QUALITATIVE
The same score map can reveal different errors
Vanilla UNet-MS, seed 42. The transferred and retrospective cutoffs can yield different FPRs.
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv · qualitative_tile_selection.json
18

## Slide 19

TRACK B · INFERENCE GEOMETRY
Stride 8 changed average Forest IoU modestly
Same checkpoints and test pixels. Cutoff fixed at 0.50. Realized FPR can differ by evaluation geometry.
Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
19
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

## Slide 20

TRACK B · COMPLETED RESULTS
All 27 architecture-extension runs are complete
Snapshot 22 Dec 2026 · 09:42 UTC · nine completed jobs per architecture · one 18-channel recipe per job
Track B extension · architecture-extension/sliding-window/comparison.csv · architecture-extension/status.json
20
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

## Slide 21

TRACK B · MATCHED RESULTS
Accuracy can hide large differences in Forest overlap
Each point is one fitted checkpoint at cutoff 0.50. Varying realized FPRs make this a default-behavior diagnostic.
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
21
Horizontal axis  Test accuracy     /     Vertical axis  Forest IoU

## Slide 22

TRACK B · MATCHED RESULTS
Default metrics and common-budget recall
Stitched stride 8, nine district-seed cells per recipe. Accuracy, recall and IoU use cutoff 0.50.
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
22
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

## Slide 23

TRACK B · COMPLETED MATRIX
Highest Forest IoU at cutoff 0.50
Stitched stride 8 · cutoff 0.50 · three trained seeds per architecture and district
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
23
At the default cutoff, MFF has the highest mean IoU in Hangu. MFF+SE has the highest mean IoU in Karak and Kohistan.

## Slide 24

TRACK B · ALL 45 CHECKPOINTS
Transferred FPR varies across held districts
45 checkpoints, stitched stride 8. Transferred cutoffs target 5% on calibration sources.
Track B extension · architecture-extension/sliding-window/comparison.csv · Track B pilot · overnight-district-pilot/sliding-window/comparison.csv
24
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

## Slide 25

TRACK B · QUALITATIVE AUDIT
The visual audit pairs identical tiles across models
All 45 score maps checked on 292 distinct held tiles across three filename districts.
qualitative_audit.py · qualitative_tile_counts.csv.gz
25
Quantitative coverage
Aggregate all three seeds at cutoff 0.50 and at a cutoff calibrated elsewhere for 5% FPR. Verify published confusion counts.
Spatial error groups
For mixed-class tiles, compare pixels within three pixels of the opposite valid label with pixels farther away.
Six matched examples
Use seed 42 for all five models. Show a median-prevalence tile and a high-disagreement tile from each district.

## Slide 26

TRACK B · QUALITATIVE AUDIT
Karak shows missed patches even in the strongest recipes
On the median-prevalence tile, MFF, MFF+SE and SegFormer found zero reference Forest pixels at cutoff 0.50.
Matched stitched prediction maps · qualitative_example_counts.csv
26

## Slide 27

TRACK B · QUALITATIVE AUDIT
Hangu combines Forest omissions and false alarms
At cutoff 0.50, MFF finds 3,068 Forest pixels and flags 1,423 Non-Forest pixels on the disagreement tile.
Matched stitched prediction maps · qualitative_example_counts.csv
27

## Slide 28

TRACK B · QUALITATIVE AUDIT
Kohistan has stronger overlap and localized misses
MFF+SE leads on district mean IoU. SegFormer detects zero reference Forest pixels on the high-disagreement tile.
Matched stitched prediction maps · qualitative_example_counts.csv
28

## Slide 29

TRACK B · SPATIAL ERROR AUDIT
Boundary recall at a matched FPR cap
Boundary / interior recall on mixed-class tiles. Each group uses its own held-label 5% FPR cap.
Track B frozen scores, boundary_fpr_summary.csv
29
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

## Slide 30

TRACK B · EXTERNAL EVIDENCE
An external forest product also misses the target
ForTy/GVFT · 8,190 resolved sites in nine geographic zones · cutoff calibrated on other zones
Track B external ForTy/GVFT operating_points.csv · doi.org/10.1038/s41597-026-08299-5
30
Six of nine zones exceeded the 5% target. An area-weighted sensitivity found four exceedances.

## Slide 31

PROPOSAL
The tested local calibration rule
The follow-up tested a safeguarded cutoff using a small, separate set of labeled local tiles.
Track A follow-up protocol and results
31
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

## Slide 32

TRACK A · FOLLOW-UP RESULTS
Local calibration frequently exceeded 5% FPR
Four local labeled tiles per setting, 45 checkpoints. The methods achieved different FPRs on held tiles.
Track A follow-up report · research/08_track_a/followup/REPORT.md
32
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

## Slide 33

GEOGRAPHIC GENERALIZATION
SegFormer warrants a closer optimization check
Means across nine runs per recipe. Best epoch minimizes validation loss.
Track B validation histories, 45 runs
33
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

## Slide 34

GEOGRAPHIC GENERALIZATION
Recall rankings vary by district under a 5% FPR cap
Maximum recall under a common held FPR cap. The four UNet recipes had similar minimum validation losses.
Track B validation histories, 45 runs and Track B qualitative audit
34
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

## Slide 35

GEOGRAPHIC GENERALIZATION
Threshold adaptation cannot solve everything
A cutoff changes which pixels are called Forest. The ranking of the scores stays fixed.
Track A follow-up, four local tiles and a 5% target FPR
35
Some Karak settings used the available FPR budget
71/150 Karak settings gained ≥2 recall points within 5% FPR, with more false positives than pooling.
Local calibration often exceeded the budget
The safeguard violated the cap in 60.7% of settings versus 6.9% for pooling. The stricter no-increase criterion passed in 0/450.
Once a model reaches its recall ceiling at a fixed FPR, more recall requires better Forest versus Non-Forest discrimination.

## Slide 36

GEOGRAPHIC GENERALIZATION
Geography-aware training
Test whether training exposure by district limits geographic transfer.
Direction 1 of 5
36
Current baseline
Random-16 gives each source tile equal crop exposure. Districts with more tiles contribute more crops.
Controlled intervention
Sample a district uniformly, then a tile and a valid crop origin. Keep focal loss and the split fixed.
Readout
Compare held-label recall ceilings under a common 5% FPR cap. Report transferred recall with its realized FPR.

## Slide 37

GEOGRAPHIC GENERALIZATION
Learning objectives
Test whether training loss affects the ranking at low false-positive rates.
Direction 2 of 5
37
First comparison
Compare weighted focal loss with weighted cross-entropy using the original sampler and class weights.
Checkpoint control
Use the same weighted focal validation criterion, initialization and training budget in both arms.
If the signal warrants it
Investigate overlap or ranking objectives with the same geographic controls.

## Slide 38

GEOGRAPHIC GENERALIZATION
Conditional spectral value
Track C asks where multispectral inputs improve Forest discrimination.
Direction 3 of 5
38
Pair the modalities
Compare RGB and 18-channel inputs with compatible splits, pixel masks, initialization and optimization.
Locate the gains
Compare recall under the same held FPR cap and identify rescued Forest pixels by district.
Interpretation
A higher recall ceiling would show improved score separation on those held sources.

## Slide 39

GEOGRAPHIC GENERALIZATION
Focused SegFormer optimization
Test a targeted fine-tuning change against the current pretrained recipe.
Direction 4 of 5
39
What to inspect
Check gradient clipping by stage and whether encoder features drift early in training.
First intervention
Test separate encoder and decoder learning rates while holding the other settings fixed.
Readout
Measure validation behavior and the recall ceiling under the same held FPR cap.

## Slide 40

GEOGRAPHIC GENERALIZATION
Usable model complementarity
Track D asks whether model disagreement can improve decisions at inference.
Direction 5 of 5
40
Locate shared and complementary errors
Compare matched predictions by district. Use the label-aware oracle only to quantify headroom.
Test a usable baseline
Compare fixed score averaging with the best eligible single model using the same calibration sources.
Readout
Compare discrimination under the same FPR cap. Report transferred recall, realized FPR and inference cost.

## Slide 41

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
41

## Slide 42

APPENDIX
How to read the reported numbers
Keep the archive, district holdouts and external product separate when interpreting the tables.
Project source index · Paths are relative to the AI Forest Watch repository
42
Historical evidence
research/01_experiment_registry/experiment_registry.md · Docs/55–56 · research/06_hypothesis_validation/
Track A and qualitative exhibits
research/08_track_a/track_a_report.md · research/09_track_b/results_portfolio/
Track B and external verification
research/09_track_b/overnight-district-pilot/ · research/09_track_b/external-forty-gvft/
Aggregation
District–seed means are descriptive. Seeds share geographic support. The three districts are the pilot’s geographic units.
