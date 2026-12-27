# Track B matched qualitative and quantitative audit

All 45 checkpoint predictions were audited across 292 held tiles in Karak (66), Hangu (40), and Kohistan (186). The five 18-channel model recipes each contribute three seeds per district. Comparisons use stitched stride-8 scores, identical tile order, pixel labels and valid masks within each district. Recomputed confusion counts matched the saved results at cutoff 0.50 and at the transported 5% FPR cutoff for every checkpoint.

## District-level strengths and weaknesses

Each entry is **Forest IoU at cutoff 0.50 / retrospective recall ceiling at 5% FPR**, averaged over the three training seeds. The ceiling comes from test labels. It describes how far thresholding could go on the existing scores.

| Architecture | Karak | Hangu | Kohistan |
| --- | ---: | ---: | ---: |
| Vanilla UNet | 34.8% / 46.1% | 12.5% / 36.9% | 58.8% / 52.5% |
| UNet + SE | 33.5% / 43.6% | 13.1% / 39.8% | 59.1% / 53.1% |
| UNet + MFF | 35.0% / 51.5% | **16.3% / 42.7%** | 59.9% / 53.1% |
| UNet + MFF + SE | **37.1% / 55.4%** | 12.3% / 38.8% | **62.1% / 53.4%** |
| SegFormer B3 | 28.3% / 52.8% | 15.3% / 33.6% | 61.1% / 50.8% |

- **Vanilla UNet** detects parts of Karak's sparse example missed completely by three other recipes. It has the highest default recall in Hangu (60.4%) alongside the highest default FPR (16.2%). Hangu's median-prevalence example has 2,347 false Forest pixels and only 248 true Forest detections.
- **UNet + SE** has the highest transported recall in Karak (19.3%) and Hangu (34.5%) at the nominal 5% target. Its Karak ceiling (43.6%) is the lowest district mean among the five recipes. On Hangu’s high-disagreement tile it detects only 319 of 4,524 reference Forest pixels, with zero false positives.
- **UNet + MFF** is the strongest Hangu recipe by mean default IoU and 5% ceiling. On Hangu’s high-disagreement tile it finds 3,068 reference Forest pixels and adds 1,423 false Forest predictions. On the sparse Karak example it finds zero Forest pixels and produces 24 false Forest predictions.
- **UNet + MFF + SE** leads Karak and Kohistan on mean default IoU and 5% ceiling. In Kohistan it gains recall with more false positives than Vanilla. In Hangu its default IoU is the lowest mean, and on the high-disagreement example it finds only 461 Forest pixels. In the sparse Karak example it misses all 3,126 Forest pixels.
- **SegFormer B3** is competitive in Kohistan at cutoff 0.50 (61.1% IoU). It misses all Forest pixels on the high-disagreement Kohistan tile. In Karak, the low default recall (30.7%) and comparatively high ceiling (52.8%) indicate substantial operating-point headroom. In Hangu, it has the lowest mean default FPR (7.8%) and still generates 8,681 false Forest pixels on the median-prevalence example. Its pretrained encoder and optimizer make this a full recipe comparison.

### Seed and tile sensitivity

For default IoU, Hangu MFF exceeds Vanilla across all three matched seeds (+0.47 to +6.23 percentage points). The mean gain stays positive when any one tile is omitted (+3.16 to +4.04 points). Kohistan MFF+SE also improves all three seeds (+1.04 to +4.52 points) and all leave-one-tile-out means (+3.16 to +3.44 points). Karak MFF+SE shows a positive mean but mixed seed effects (−1.76 to +7.15 points). Its leave-one-tile-out means stay positive (+0.81 to +3.17 points). These ranges show sensitivity conditional on the same geographic cases. They do not estimate geographic replication. [All paired sensitivities](qualitative_iou_sensitivity.csv)

### Threshold transfer and inference geometry

Across 15 checkpoints per district, Karak's mean transferred recall is 14.88% at 0.44% realized FPR, with 49.89% ceiling under the 5% cap. Hangu has 26.25% transferred recall at 2.69% FPR and a 38.38% ceiling. Kohistan has 44.72% at 3.77% FPR and a 52.58% ceiling. Karak undershoots all four budgets on average. Individual cap violations occurred in 2/15 Hangu and 1/15 Kohistan runs for the 5% target. The 10% and 20% tables show more frequent Hangu violations. Stitched stride 8 improved default Forest IoU in 32/45 runs compared with non-overlapping quadrants. The district mean changes were +0.81 points in Hangu, −0.06 in Karak and +0.07 in Kohistan. [Per-run operating points](complete_track_b_budget_points.csv) · [Pilot geometry](../overnight-district-pilot/sliding-window/comparison.csv) · [Extension geometry](../overnight-district-pilot/architecture-extension/sliding-window/comparison.csv)

## Spatial error audit and examples

The boundary stratum includes valid pixels within three Euclidean pixels of the opposite valid class within the tile. The interior stratum includes the remaining valid pixels of mixed-class tiles. Tile edges do not imply reference-class boundaries. This measures proximity to the reference boundary. Forest recall was lower in the boundary stratum in all 15 district–architecture means. In Karak even interior Forest recall remains low, ranging from 36.3% to 51.1%. In Hangu, higher interior recall coexists with interior false positives. In Kohistan, interior recall is 76.3%–82.4%, and boundary FPR is 42.8%–52.8% conditional on boundary non-Forest pixels. These spatial patterns do not establish that the reference labels are wrong or identify their ecological causes.

Each district panel compares the same two sources across five seed-42 checkpoints. The first source is nearest to the median Forest prevalence among tiles with both classes. The second maximizes the spread of five-model IoU among mixed tiles with at least 256 Forest pixels, excluding the first source. Ties use filename order. The disagreement panels are intentionally extreme examples. Imagery uses Landsat bands 4/3/2 with a per-tile 2nd–98th percentile display stretch. Compare scores and errors against the stored reference. Claims about forest types, terrain, land use, dates or acquisition conditions require evidence beyond these exhibits.

- [Karak panel](figures/09_matched_karak.png)
- [Hangu panel](figures/09_matched_hangu.png)
- [Kohistan panel](figures/09_matched_kohistan.png)

[Tile-selection manifest](qualitative_selection_all_models.json) · [Example counts](qualitative_example_counts.csv) · [All per-tile confusion counts](qualitative_tile_counts.csv.gz) · [Boundary and interior results](qualitative_strata_by_run.csv) · [Reproducible audit](qualitative_audit.py)
