# AI-ForestWatch dataset and leakage audit

## Verdict

The default large dataset and the three Track B folds pass the source membership, content, and window-role checks. The split assigns 256 × 256 tiles to roles before indexing 128 × 128 crops. The screening found no verified cross-role imagery overlap. The source pickles lack footprints and acquisition metadata, so spatial independence and temporal transfer remain unverified. Two historical split combinations expose evaluation tiles to training. The findings below distinguish those combinations from the current 51 model evaluations.

## Dataset and construction

**Published dataset** refers to the original authors’ 15-district study. They filtered Landsat-8 scenes using a cloud-cover threshold, took annual bandwise medians, and digitized the 2015 Forestry Department reference maps against the 2015 imagery. They report randomly assigning 256 × 256 tiles to training, validation, and test before drawing 128 × 128 training crops. Parts of a district could enter different splits. Table 3 reports 2,700 train, 338 validation, and 337 test tiles. All three roles belong to the 2015 supervised evaluation, and the other years in the 2014–2020 forest maps come from inference. The paper reports no independent other-year supervised results or district-by-role counts. [Zulfiqar et al., 2021, §§3.2.1–3.2.3 and 4.2](https://annuszulfiqar2021.github.io/papers/jars-spie-accepted-work.pdf#page=11)

**Default large dataset** is our frozen split `temp_split_seed42_leakfree`. The **legacy large split** is `temp_split_seed42`. Both use the same 1,162 local tiles with different role assignments. The default manifest records a rebalance of the legacy seed-42 80/10/10 split to exclude mapped historical small-train and small-validation tiles from default validation/test. The default split still shares some tiles with the historical small test. **Track B** forms district holdouts from the local archive, with an additional calibration role.

The archive has 1,162 source pickles across 17 filename districts. Every filename has a 2015 tag. Each payload contains a 256 × 256 × 11 float32 image and a 256 × 256 mask. Mask values are 0 unknown, 1 Non-Forest, and 2 Forest. A total of 15,847,809 pixels are labeled Forest, 42,473,633 Non-Forest, and 17,831,390 unknown. All tiles have some known labels. 118 have no Forest. No known pixel had a nonfinite stored input. 98,471 known pixels had all-zero input bands, so known label and valid radiometry are separate concepts. These are raw archive counts, before evaluation windows or training-only normalization filters.

The [legacy generator](../../old%20code/dataset.py) pairs imagery and a GroundTruth path by year and region. Its archived 2015 invocation uses a 256-pixel stride. It drops nearly unlabeled tiles, numbers retained tiles sequentially, and resizes the reference by array shape. That code describes the intended process. The filenames do not encode geographic origin or prove that the code generated these exact pickles. Shape resizing alone cannot verify geospatial registration.

The split manifests assign **256 × 256 source tiles**. The [frozen artifact builder](../../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/prepare_split_artifacts.py) reads role membership before constructing window origins. The [manifest-backed loader](../../data_loader/data_loaders.py) resolves window indices against each role’s own file list. The audit rechecked all datamaps and Track B manifests and found zero shared parent IDs between roles within any one split or fold. This rules out the proposed crop-first leakage mechanism in the audited artifacts.

The two large datamap variants each index 237,824 training windows (929 × 256) and one origin at (0,0) per validation and test tile. The latter follows from a historical origin loop with an exclusive stop at 128 and stride 128, which skips the final valid origin. Evaluations using those datamaps as written cover only the top-left quarter of each validation or test tile. Track B uses separate window lists with four disjoint quadrants or 289 overlapping 128 × 128 stride-8 windows. It scores valid pixels once after assembling the quadrants or averaging overlapping predictions. Track B draws Random-16 training crops after source assignment. The balanced sampling arm changes how training sources are drawn without changing their role.

## Split composition

| Protocol | Train | Validation | Calibration | Test |
| --- | ---: | ---: | ---: | ---: |
| Default large dataset | 929 | 116 | — | 117 |
| Track B, Karak held out | 877 | 59 | 51 | 66 |
| Track B, Hangu held out | 898 | 59 | 51 | 40 |
| Track B, Kohistan held out | 781 | 44 | 51 | 186 |

The default large dataset has 17 filename districts in train and validation and 16 in test. Tor Ghar has no test tile. It measures source-tile holdout performance within familiar districts. Track B excludes the test filename district from all other roles in that fold. The same 51 calibration tiles from five other districts are used across the three folds. Seeds within a fold reuse the same test tiles and do not increase the number of independent geographies. The [district-by-role table](district_role_statistics.csv) has counts for both large split variants and all three holdouts. The map in the audit PDF uses local georeferenced district masks for context. Individual source tile coordinates remain unknown.

### Temporal composition of the default large dataset

| Role | 2015-tagged tiles | 2015 nominal tile km² | 2015 nominal known-label km² | Other-year tiles |
| --- | ---: | ---: | ---: | ---: |
| Train | 929 | 54,794.6 | 42,282.6 | 0 |
| Validation | 116 | 6,842.0 | 5,136.9 | 0 |
| Test | 117 | 6,900.9 | 5,069.7 | 0 |

Nominal tile area sums 256 × 256 pixels per tile on an assumed 30 m square grid, including unknown pixels. The known-label column counts Forest plus Non-Forest pixels. Unique footprint area requires tile georeferencing. Zero supervised tiles carry other years in their filenames and zero tiles have independently verified acquisition years. The [year-by-role table](year_role_distribution.csv) includes the default and legacy large splits and the three Track B folds.

| Test set | Forest among known pixels | Unknown share of all pixels | Tiles with Forest |
| --- | ---: | ---: | ---: |
| Default large dataset | 29.02% | 26.54% | 107/117 |
| Karak | 14.75% | 21.00% | 63/66 |
| Hangu | 4.07% | 32.78% | 39/40 |
| Kohistan | 32.41% | 15.04% | 146/186 |

The 51 calibration tiles are 23.64% Forest among known pixels. Hangu differs markedly in Forest prevalence and unknown coverage. Predicting all Non-Forest in Hangu gives 95.93% accuracy over known pixels and zero Forest recall. The counts do not establish why the models miss Forest.

## Tests and results

| Check | Result |
| --- | --- |
| Membership and indexed windows | Both large datamap variants agree with their own membership CSVs. The default datamaps also match the frozen Experiment B manifest. Track B source roles are disjoint within each fold, held district exclusion is exact by filename, and quadrant indices stay within role. |
| Whole-file and imagery duplication | All 1,162 source SHA-256 hashes match the frozen inputs. Zero duplicate pickle contents and zero identical full 11-band image arrays across all sources. Fifteen tiles share an all-Non-Forest mask with distinct imagery. |
| Exact shifted overlap | Searched all source images against 228,874 globally unique Red/NIR/SWIR1 anchors. The verification target required at least two matching anchors at one translation, an overlap at least 32 pixels on each axis, and at least 1,024 informative pixels. Full 11-band comparisons verified one candidate translation and found zero overlaps meeting the 90% exact agreement criterion. |
| Approximate aligned and shifted content | The aligned downsampled screen flagged two cross-role candidates. Their mean aligned six-band correlations were 0.088 and −0.033, which did not corroborate a match. A separate SIFT screen covered 1,160 of 1,162 tiles, produced 106,809 descriptors, and found no cross-role pair with five distinct feature matches passing its ratio filter. |
| Saved-model identity | The 45 Track B evaluations plus six investigation evaluations match the saved split and normalization hashes and evaluated best-checkpoint hashes. The normalization artifact's eligible pixel count equals the audited training-only count in all three folds and in the default large dataset manifest. |
| Acquisition and geographic support | Inspected the headers of all 58 local TIFFs. All have affine tags and none has a TIFF DateTime tag. Other-year files exist, but no link from those files to the supervised pickle roster was established. A previous audit could not link any of the 292 held pickles to regional raster grids. The original GroundTruth rasters and preparation history remain unavailable. |

The two content screens can miss narrow overlaps, resampled or differently processed imagery, and low-texture regions. They cannot detect nearby tiles that share no pixels, or prove scene independence. No authoritative coordinates or dated reference lineage were recovered. The supervised archive supports filename-district comparisons against its archived reference. It does not currently support a temporally held-out accuracy estimate. There is no verified evidence here that 2015 masks were used as supervised labels on another imagery year.

## Historical cross-protocol exposure

1. **Default large model evaluated on the historical small test.** The prior content-based audit matched 7 of 37 small-test tiles to default large training, 13 to default large validation, and 17 to default large test. Evaluation of such a model on the full small test contains confirmed training exposure and additional model-selection exposure if large validation was used to select it. The historical Model69 training provenance remains unknown. [Docs 41 and its referenced match table](../../Docs/41-small-large-membership-and-provenance.md)
2. **Legacy large and default large roles combined.** Of the 117 default test tiles, 33 appear in legacy training and 84 in legacy test. Of the 116 default validation tiles, 31 appear in legacy training and 85 in legacy validation. In the reverse direction, 33 legacy test tiles appear in default training. Either cross-version train/test pairing creates training exposure. The 51 verified evaluations use their expected folds. No test inference ran for the excluded [wrong-split Experiment B jobs](../../Docs/20-superseded-experiment-b-wrong-split.md).

## Paper and next audit

Use “source-disjoint filename-district holdouts” for Track B. Report that exact imagery checks and two narrower overlap screens found no verified cross-role overlap. Preserve the distinction between one large split with familiar districts and the three whole filename-district test folds. Quarantine mixed-split historical metrics. Before a stronger spatial or temporal claim, recover the original tile-origin ledger, composites and dated reference rasters, then intersect footprints across roles and group shared scenes or adjacent blocks before fitting. No split, training code, source data, or historical result was changed.

## Reproduction

Run from the repository root with the project environment.

```powershell
.venv/Scripts/python.exe research/10_dataset_audit/audit.py
.venv/Scripts/python.exe research/10_dataset_audit/screen_features.py
.venv/Scripts/python.exe research/10_dataset_audit/check_runs.py
.venv/Scripts/python.exe research/10_dataset_audit/build_visual_report.py
```

The [source ledger](source_ledger.csv), [district statistics](district_role_statistics.csv), [split counts](split_counts.csv), [checkpoint bindings](checkpoint_bindings.csv), and [raster inventory](raster_inventory.csv) support the tables. The overlap screens use only local imagery. TIFF NoData tag parsing warnings were emitted for some rasters. The audit uses their headers for inventory and does not use those tags to infer label or imagery validity.
