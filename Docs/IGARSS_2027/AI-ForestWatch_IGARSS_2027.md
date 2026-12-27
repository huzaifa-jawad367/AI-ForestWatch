# Evaluating Geographic Transferability of Geospatial Foundation Models for Forest Segmentation

**IGARSS 2027 · Full paper **  
AI-ForestWatch · Khyber Pakhtunkhwa (KP), Pakistan, and Sudurpashchim, Nepal

**Primary session — CCT.26 — Data-centric and Trustworthy Earth Intelligence for Operational Reliability and Transferability of Foundation Models**  
Parent theme SP.6 · Datasets, Benchmarks, and Evaluation Methodologies for Earth Observation

## What the paper should establish

Can a forest department choose a model for a new region using validation results from familiar landscapes? Test whether the ranking of Prithvi and U-Net survives the removal of local supervision. Use the same test locations throughout, so a change in measured performance cannot be explained by a different test sample.

The strongest evidence comes from **five regional exclusions within KP**, where the reference-map production process is broadly shared. Use **Pakistan → western Nepal and western Nepal → Pakistan** as an external check under a change in both geography and reference source. Use elevation and forest structure to explain failures. Do not assign a single forest species to a district.

**Why CCT.26 fits.** The [session description](https://2027.ieeeigarss.org/community_contributed_themes.php) asks how well models work without local labels and how to distinguish transfer failure from inconsistent regional references. We address the first question through paired geographic holdouts. For the second, we measure how sensitive the Nepal result is to the definition of wooded land. This check can identify one source of disagreement, but cannot resolve all differences in annotation quality.

**Work budget** — Five person-days combined, approximately 40 active hours. Two systems, seven fits each, one seed. Queue training between weekends. Reuse predictions for the ecological analysis and Nepal label check. Keep new annotations, local adaptation and architecture searches outside this paper.

**Reading order** — Agree on the hypothesis and folds below, then follow §§2–5 for execution. §§6–7 document the ecological evidence and distances. §8 gives the recommended literature and a draft synthesis. §9 maps the results into four pages.

### Primary hypothesis, written before training

For a target district, compare performance when the model has seen other locations in that district with performance when it has seen **no labels from the district or its regional neighbours in the same fold**. The hypothesis is that Prithvi loses fewer forest-IoU points than U-Net under this change and achieves higher absolute IoU in the unseen regions.

For each model *m* and district *d*, score the same reserved test pixels twice.

- **Loss** G(m,d) = IoU(within, m,d) − IoU(region held out, m,d).
- **Transfer advantage** A(d) = G(U-Net,d) − G(Prithvi,d). Positive values favour Prithvi.
- **Deployment advantage** B(d) = IoU(held out, Prithvi,d) − IoU(held out, U-Net,d).

Compute each district’s IoU from its summed TP, FP and FN. Average districts equally inside each region, then average the five regions equally. Report in percentage points. The directional null for the primary comparison is mean A ≤ 0. Count the result as supporting the joint hypothesis only if mean A **and** mean B are positive. Show all five paired regional differences, their range and the number favouring each model. Five regions and one seed provide descriptive evidence. Avoid pixel-level significance tests.

**Why both quantities matter.** If U-Net goes from 60 to 45 and Prithvi from 50 to 42, Prithvi loses 7 points less but finishes 3 points behind. That would not support recommending it for deployment. These numbers are illustrative.

**External check.** Does the direction of the advantage persist for KP → western Nepal and western Nepal → KP? Report both directions separately. Differences in map production and forest definitions remain part of this cross-dataset test.

## 1. Five regional folds for the 15 KP districts

Use the following fixed groups before looking at scores. The grouping criteria, in order, are a shared geographic corridor or forest division, a documented vegetation gradient, and proximity of representative towns. Preserve the original AI-ForestWatch footprints. Avoid balancing groups by model performance or arbitrarily forcing three districts per group.

| Hold out | Districts | Shared landscape and reason for grouping | What the fold tests |
|---|---|---|---|
| A · Southern Kohat division | Karak, Kohat, Hangu | Documented common forest division. Dry subtropical phulai, olive and thorn landscapes. Towns span up to 62 km. | Transfer into relatively open, dry woodland with scrub confusion |
| B · Kabul–lower Swat foothills | Nowshera, Malakand, Lower Dir, Buner | Southern gateway and foothill transition from broadleaved scrub to chir pine. Widest group at 92 km. | Transfer across cultivated lowlands and subtropical foothills |
| C · Hazara transect | Haripur, Abbottabad, Mansehra | Compact south–north gradient through Khanpur, Galiyat and Siran. Towns span 45 km. | Transfer from scrub and pine to moist temperate conifers |
| D · Indus mountain corridor | Tor Ghar, Battagram, historical Kohistan | Steep relief along the Indus and tributaries, including Nandiar and Palas. Towns span 83 km. | Transfer across sharp internal elevation and canopy gradients |
| E · Swat–Shangla mountains | Swat, Shangla | Neighbouring mountain landscapes with multiple conifer assemblages. Mingora and Alpuri are 30 km apart. | Transfer to higher conifer landscapes with contrasting moisture regimes |

**Boundary decisions.** Nowshera shares dry vegetation with A but lies at the low end of the B transect. It is almost equidistant from Batkhela and Kohat. Buner is closer to Judba than Batkhela, but its documented scrub–chir transition favours B. Dasu is almost equally close to Alpuri and Battagram. Keep the historical Kohistan footprint together in D. These decisions make the grouping reproducible without implying ecological purity. See the district evidence and calculated distances in §§6–7.

A held-out region removes every one of its districts. It is a stricter geographic exclusion than holding out a single district, though the resulting performance need not be lower. **Use “leave-one-region-out” in the paper.** The within-district baseline uses a pooled model with training data from each district and spatially separate test blocks in each. Neither protocol trains 15 separate district models.

## 2. Data preparation and split rules

### First two hours — verify the two prerequisites in parallel

1. **Asad** — Start with the [AI-ForestWatch release](https://zenodo.org/records/21682528), [2021 paper](https://annuszulfiqar2021.github.io/papers/jars-spie-accepted-work.pdf) and [repository](https://github.com/dll-ncai/AI-ForestWatch). Locate georeferenced 2015 reference rasters or the original digitized polygons and transforms. Check the 15 names, CRS, bounds, district edges and mask codes on an overlay. The paper uses 2 = forest, 1 = non-forest and 0 = invalid. Verify the actual files. Keep the historical Kohistan mask intact. Exclude Chitral and Upper Dir. Only 2015 has direct reference maps.
2. **Huzaifa** — Obtain the [2015 Nepal NLCMS layer](https://rds.icimod.org/metadata/073f1390-3b0e-4320-8446-8466ad118c59) and test [Prithvi-EO-2.0-300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M) on one 224 × 224 input with six channels. Confirm a valid dense output, correct scale and available GPU memory. Start the imagery export on the first day.

**Split audit.** Rebuild partitions directly from georeferenced data. In the older [public split files](https://drive.google.com/drive/folders/1334q7JH57aGsgqam6FBwlCiDrt8rSN_N), 31 of 37 test parent filenames also occurred in training. Those files differ in size from the 2021 study. This finding does not establish overlap in the paper or the Zenodo archive. The [public loader](https://github.com/dll-ncai/AI-ForestWatch/blob/main/data_loader/data_loaders.py) shuffles during separate loader constructions. Feed all loaders one saved manifest. A pickle sequence number alone cannot recover a location when invalid tiles were skipped.

**Stop rule.** If coordinates are missing, recover the original raster transforms from the lab before constructing spatial folds. Never infer coordinates from file order. If one district is missing, record it and disclose the actual coverage. If the 2015 Nepal product is inaccessible, finish the KP runs while resolving access. Do not silently substitute a different year.

### Identical feature stack in both countries

- Use [NASA HLS Landsat L30 v2](https://developers.google.com/earth-engine/datasets/catalog/NASA_HLS_HLSL30_v002) in Earth Engine, collection `NASA/HLS/HLSL30/v002`, from 2015-01-01 inclusive to 2016-01-01 exclusive. The KP archive supplies the **labels**. Regenerate the imagery in both countries so KP’s historical top-of-atmosphere composites are not compared with Nepal surface reflectance.
- Select B2, B3, B4, B5, B6, B7 in order. Mask fill and Fmask bits 0–4 for cirrus, cloud, adjacency, shadow and snow. Retain water as a valid negative where labelled. Use a pixelwise annual median and exclude pixels with fewer than two clean observations. Record valid coverage per stratum.
- Use a common 30 m grid within each country, e.g. UTM 43N for KP and 44N for far-western Nepal. Warp masks by nearest neighbour and continuous layers by bilinear interpolation. Check each scene overlay. Exclude invalid pixels from both loss and metrics. Use identical masks for both systems.
- Use the [checkpoint configuration](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M/blob/main/config.json) for normalization. Its six means are about 1,087–2,734. Check whether the export uses fractional reflectance or scaled integers before multiplying by 10,000. Apply scaling exactly once. Give both systems the same normalized optical information. Elevation, coordinates and forest-type maps are reserved for analysis.

### Define the Nepal counterpart now

Use **Sudurpashchim Province** in far-western Nepal. Include the whole province as the candidate area, from Terai and Chure to the hills and mountains. This reduces data preparation and gives a range of comparable elevations. [Field evidence from the Api Nampa area](https://ancadarchula.gov.np/media/download_attachment/Ungulates_ghoral_report_final_edited.pdf#page=16) documents a chir pine belt around 1,000–2,000 m. KP and Nepal do not share a border. Describe this as transfer between two Himalayan study areas, with substantial ecological and institutional differences.

Read the 2015 raster legend before remapping. Set Forest to 1, other valid land-cover classes to 0, and missing or unclassified pixels to ignore. Keep **Other Wooded Land** separate in the metadata and count it as non-forest for the main comparison, consistent with KP’s exclusion of shrub and bush classes. Re-score once with this category masked as a label-definition check, requiring no retraining. Consult the [NLCMS definitions](https://frtc.gov.np/uploads/files/NLCMS_2020_22.pdf#page=24) and check for changes in the downloaded version.

Nepal NLCMS is a Landsat-derived classification. The KP reference comes from digitized government maps. Report **agreement with each reference map**. The Nepal result can favour methods that resemble its production process. Neither cross-country direction isolates geography alone.

### Make one manifest, then lock it

1. Create non-overlapping 224 × 224 parent tiles (6.72 km per side) on one fixed grid per country. Assign each KP tile to one district by largest valid footprint and score only that district’s pixels. Never duplicate a border tile. Require ≥40% valid labelled pixels. Keep non-forest tiles. If a small district has too few tiles, allow a lower valid fraction for that district before fitting, document it and retain the same masks across all runs.
2. Group neighbouring 2 × 2 tiles into 13.44 km spatial blocks. Assign whole blocks to train, validation or test across the country, including shared district borders. Seed 42. Target 60/15/25% of blocks. Check every district has training and test support, with both test classes where possible. Resolve missing support by moving whole blocks before training. If a tiny district cannot support all splits, draw validation from other source districts.
3. Remove source tiles within 1 km edge-to-edge of any reserved test tile. For a held-out fold, also remove training and validation inputs intersecting the held-out region, including unlabeled context. Check polygon intersections across folds. The 1 km guard reduces near-neighbour effects but does not guarantee independence. Report actual minimum and median nearest-training distances from test tile edges.
4. Limit active work and GPU time. Initially export up to 24 eligible tiles per KP district and 360 across western Nepal, sampled across blocks, without selecting by forest percentage. Use a fixed random priority within district or Nepali district and split. Keep a reserve list. Avoid dropping rare negative landscapes. Cache all inputs locally.
5. Set the common training count **N** to the smallest available training pool across the seven runs, capped at 150 tiles. For the pooled KP run include each district. For each regional exclusion retain the same eligible source tiles and replace removed ones from the remaining source reserve, using round-robin district sampling to reach N. Use matching source sets for both models. Record actual valid pixel counts. Keep validation source-only and the test set unchanged.
6. Save `tiles.csv` with tile ID, country, district, region, CRS, bounds, block, split, valid count, forest fraction and elevation summary. Save the seven lists of training and validation IDs. Assert zero shared test IDs and zero intersecting train/test footprints before training. Freeze these files before viewing any model results.

## 3. The full run list

| Run per model | Training pool | Evaluate on | Question |
|---|---|---|---|
| K | All 15 KP districts, training blocks only | KP test blocks and western Nepal test blocks | Within-district reference and KP → Nepal |
| K−A | KP except A | Fixed A test blocks | Southern dry woodland |
| K−B | KP except B | Fixed B test blocks | Lowlands and foothills |
| K−C | KP except C | Fixed C test blocks | Hazara gradient |
| K−D | KP except D | Fixed D test blocks | Indus mountain corridor |
| K−E | KP except E | Fixed E test blocks | Swat–Shangla mountains |
| N | Western Nepal training blocks | Western Nepal test blocks and KP test blocks | Within-Nepal reference and Nepal → KP |

**14 fits total.** Evaluate K and N twice without retraining. For a given target country subtract the foreign-source score from the local-source score on that country’s identical test pixels. Compare K with N on Nepal, and N with K on KP. Use equal district weights within each target country for these comparisons. Report region-balanced KP results separately for the primary hypothesis.

**Model settings.** Use the lab’s working six-input U-Net baseline, documenting encoder and initialization. Compare it with frozen Prithvi-EO-2.0-300M, non-TL, using one annual composite and a small trainable segmentation head. Configure a one-frame encoder explicitly, since the default configuration has four frames. Check output shape on a single tile. For a 16-pixel patch size, remove the class token and reshape spatial tokens to 14 × 14 before decoding. Use a lightweight convolutional upsampling head and cache frozen features once. Avoid duplicating the annual image into artificial seasons.

Use existing training code where possible. Start with masked BCE plus soft Dice, AdamW, learning rate 0.001 for the head and 0.0003 for U-Net, batch size 8 or the closest feasible value, no augmentation for cached features or the comparator, maximum 30 epochs and early stopping after five stagnant source-validation epochs. Fix the decision threshold at 0.5. Log checkpoint, seed, normalization, source validation scores and runtime. Save probabilities and tile IDs. These are fixed starting settings, not optimized claims.

**Interpretation.** This is a comparison of two deployable systems. Their architectures and training differ. A positive finding supports the tested Prithvi pipeline, not a causal claim that pretraining alone produced the gain or that all foundation models generalize better. “Unseen” means excluded from supervised training and validation. Global pretraining may have included the same geography.

## 4. How to report elevation and forest type without more training

### Elevation

Attach [SRTM 30 m elevation](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003/) to each valid test pixel. Predefine four bands using Pakistan’s [national forest description](https://unfccc.int/sites/default/files/resource/Pakistan%E2%80%99s%20First%20Biennial%20Update%20Report%20%28BUR-1%29%20-%202022.pdf#page=53) and the [Nandiar vegetation survey](https://www.pakbs.org/pjbot/PDFs/42%28SI%29/PJB42%28SI%29213.pdf#page=2). The national report places chir commonly around 900–1,700 m. The local study places it around 900–1,500 m, then describes blue pine and higher mixed conifers. The cut points below are reporting conventions. Species ranges overlap with aspect and moisture.

| Elevation above sea level | Ecological interpretation to test |
|---|---|
| <900 m | Lowlands, dry scrub, open woodland, agriculture and valley floors |
| 900 to <1,700 m | Subtropical transition where chir pine is common |
| 1,700 to <2,500 m | Mid-montane forests, including blue pine and mixed temperate stands |
| ≥2,500 m | Upper montane conifers and terrain extending above treeline |

Compute forest IoU over **all valid pixels** in each elevation band, including negatives. Report forest prevalence and support so that upper alpine negatives do not masquerade as successful forest mapping. Use the exact same cells for each model and both protocols.

### Forest structure

AI-ForestWatch gives binary masks. A district name or height alone cannot identify chir pine, deodar, fir or forest moisture regime. Use [Copernicus CGLS-LC100, 2015](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_Landcover_100m_Proba-V-C3_Global) as a separate 100 m landscape descriptor, never as a training target. This provides a measurable, coarser distinction between needleleaf, broadleaf and mixed settings.

1. On the native 100 m grid, use `discrete_classification`. Pool 111, 113, 121, 123 as needleleaf, 112, 114, 122, 124 as broadleaf, and 115, 125 as mixed. Keep 116 and 126 as unknown forest. Do not label shrub class 20 as forest.
2. For each non-overlapping 1 km square, require ≥20 forest cells out of 100. If ≥60% of all forest cells are needleleaf or broadleaf, assign that context. Otherwise call it mixed/transition when ≥60% have a known leaf type. Keep the remainder in sparse/unknown. These cutoffs are prespecified study choices. Keep the sparse group visible, especially in A.
3. Assign the context to **every** valid 30 m pixel in each square, including non-forest. This retains false positives. Do not compute IoU only on pixels that a second map already calls forest.
4. For both elevation and context, pool confusion counts within each district and stratum, then average paired district differences. Show number of districts, blocks and forest pixels. Mark estimates exploratory with fewer than three districts, five blocks or 1,000 positive pixels. If TP + FP + FN = 0, report undefined. For completely negative strata provide false-positive rate.
5. Use the five regional test predictions stitched by tile ID, plus K on those tiles. Repeat the same breakdown for each external transfer direction where supported. Do not cross every elevation band with every type in the main paper.

**What these results establish.** A defensible sentence would be “On geographically held-out KP districts, Prithvi’s advantage was largest in needleleaf-dominated landscapes at the level of our 1 km context analysis.” Use it only if supported. A separate elevation table can identify the band with the largest advantage. Neither analysis proves transfer to an entirely unseen forest type.

**If a reviewer asks about genuine elevation extrapolation**, a separate test would exclude all source tiles containing any valid terrain at or above 2,500 m, then score only reserved high-elevation pixels. A genuine forest-type exclusion would similarly remove every source tile containing the target context. Neither is part of the five-day run list. Do not describe stratified scores as leave-elevation-out or leave-type-out results.

## 5. Weekend work plan

| Active time | Asad · 20 hours | Huzaifa · 20 hours |
|---|---|---|
| First 4 h each | Verify masks, geometry and Nepal legend. Launch matched exports. | Verify Prithvi single-frame inference, six-channel U-Net and metric code. |
| Next 6 h each | Build grid, spatial folds, buffer checks and terrain/context layers. | Cache features, overfit one small training batch as a pipeline check and run K, N and one regional fold. |
| Between sessions | Check the export log and restart failed jobs only. | Queue remaining folds with checkpoint resume. Save tile-level predictions. |
| Next 6 h each | Compute district, region, elevation and forest-context results. Map exclusions. | Audit common test pixels, compare both transfer directions and prepare the two result figures. |
| Final 4 h each | Write data, spatial protocol, ecological interpretation and limitations. | Write hypothesis, models, results and abstract. Cross-check numbers together. |

**Protect the deadline.** If runtime is long, reduce N identically across all fits before the full queue, cache features and keep all five regions. Keep the Nepal label check because it directly addresses CCT.26 and uses saved predictions. If necessary, reduce the number of illustrative maps. Retain both country directions and the KP elevation breakdown. A failed Prithvi pipeline cannot substantiate the foundation-model hypothesis. Report a pilot honestly if that becomes the limiting factor.

**Paper outputs**

- **Map** — Five KP groups, western Nepal inset, actual test blocks and buffers.
- **Main table** — One row per landscape A–E plus equal-region mean. Columns are U-Net within, U-Net held out, Prithvi within, Prithvi held out, A and B in points.
- **Small transfer table** — Two rows per model for KP and Nepal targets. Show local-source IoU, foreign-source IoU and loss. State the differing reference processes.
- **Figure** — Paired advantage by elevation and forest context in separate panels, with district support. Retain district scores and counts in a supplementary CSV.

## 6. District evidence behind the groups

The sources below report different spatial units. A valley, sampling transect, study site and district mean describe different things. The figures guide the geography of the experiment. Use the DEM on actual valid 2015 pixels to report comparable district elevations. For each district export the 10th, 50th and 90th elevation percentiles for all valid pixels and again for reference forest pixels, plus the proportion of forest pixels in each band.

| Fold | District | Published elevation evidence (m above sea level) | Forest evidence and relevance | Local sources |
|---|---|---|---|---|
| A | Karak | 339–1,474 district DEM | Dry subtropical woodland, phulai, jujube and thorn species. Sparse tree cover may resemble scrub. | [Study](https://www.frontiersin.org/journals/water/articles/10.3389/frwa.2025.1540703/full) · [Context](https://nja.pastic.gov.pk/journals/index.php/PJF/article/download/40822/39805#page=2) |
| A | Kohat | 270–1,300 surveyed sites | Dry subtropical scrub and thorn communities. The same forest division includes Karak and Hangu. | [Study](https://www.nature.com/articles/s41598-024-66816-1) · [Context](https://www.ndma.gov.pk/storage/publications/July2024/XRL5o3TGwXY5mULpELVG.pdf#page=63) · [Field sites](https://nja.pastic.gov.pk/journals/index.php/PJF/article/download/40822/39805#page=2) |
| A | Hangu | ~900–1,400 general district belt | Wild olive, phulai and Dodonaea. Its elevation overlaps the pine belt elsewhere, illustrating why height cannot identify a species. | [Study](https://irrigation.gkp.pk/images/Tors/2021/sep/sarrozai%20TORs.pdf#page=2) · [Context](https://pakistanalmanac.com/kp-hangu/) |
| B | Nowshera | ~250–1,200 approximate district profile | Kabul floodplain to dry Cherat hills. Olive and acacia occur on slopes. Lowland agriculture and settlements complicate transfer. | [Study](https://www.ndma.gov.pk/storage/publications/April2025/TtHncZOomuIjouZx9lui.pdf#page=27) · [Context](https://www.researchgate.net/publication/354544443_The_Wild_Mammalian_Fauna_of_Nowshera_District_Khyber_Pakhtunkhwa_Pakistan) |
| B | Malakand | 500–900 sampled lower montane belt | Dargai phulai and olive woodland. Use district evidence here, since Malakand Division also covers much higher forests. | [Study](https://ediss.uni-goettingen.de/bitstream/handle/11858/00-1735-0000-0028-8741-2/Farooq%20Jan%20Ph.D%20thesis.%20Paleoecology.pdf?sequence=1#page=68) · [Context](https://academicjournals.org/article/article1380882767_Sher%20et%20al.pdf#page=2) |
| B | Lower Dir | 750–2,150 vegetation transect | Chir pine stands documented in the foothills. The upper transect extends beyond the main chir belt. | [Study](https://psa.pastic.gov.pk/article/123037/range-and-forest-vegetation-analysis-along-the-altitudinal-gradient-in-lower-dir) · [Context](https://www.pakbs.org/pjbot/paper_details.php?id=2042) |
| B | Buner | 1,100–1,500 Elum survey sites, 1,004–1,999 Mangal Thana sites | District profile identifies lower scrub and upper chir pine. Elum is shared mountain terrain with Swat. | [Study](https://pdf.usaid.gov/pdf_docs/PA00K764.pdf#page=26) · [Context](https://www.researchgate.net/publication/312220277_ANALYSIS_OF_GORAL_POPULATION_AND_ITS_EXTINCTION_CAUSES_IN_DISTRICT_BUNER_KHYBER_PUKHTUNKHWA) |
| C | Haripur | 625–2,031 Khanpur range | Scrub and subtropical chir pine occur within one forest range. Useful lower-elevation counterpart to Abbottabad. | [Study](https://www.forestscience.at/artikel/2018/2/quantifizierung-der-kohlenstoffvorraete-in-waeldern.html) · [Context](https://www.forestscience.at/content/dam/holz/forest-science/2018/heft2/CB1802_Artikel_1.pdf#page=5) |
| C | Abbottabad | 1,256 reported district mean, ~2,000 Ayubia study stand | Chir pine grades into moist temperate forest including fir. Treat the district mean and high stand separately. | [Study](https://nja.pastic.gov.pk/journals/index.php/SE/article/download/47734/46652/51685#page=3) · [Context](https://pakbs.org/pjbot/papers/1643958714.pdf#page=2) |
| C | Mansehra | 600–4,500 study area | Chir pine at lower sites, moist temperate Siran conifers and high mountain terrain. High elevations include land above forest. | [Study](https://www.mdpi.com/1999-4907/16/2/330) · [Context](https://mocc.gov.pk/SiteImage/Misc/files/Report%20of%20Carbon%20Stock%20Assessment%20in%20Siran.pdf#page=7) · [Field sites](https://www.pakbs.org/pjbot/paper_details.php?id=2042) |
| D | Tor Ghar | 450–3,000 district floristic survey | Indus slopes to moist temperate blue pine at higher elevations. Strong relief within a small footprint. | [Study](https://www.researchgate.net/publication/301200527_FIRST_FLORISTIC_EXPLORATION_OF_THE_DISTRICT_TORGHAR_KHYBER_PAKHTUNKHWA_PAKISTAN) |
| D | Battagram | 525–3,817 Nandiar Valley | Thorn and scrub below ~900, chir around 900–1,500, then blue pine and mixed conifers. A useful check on the elevation bands. | [Study](https://www.pakbs.org/pjbot/PDFs/42%28SI%29/PJB42%28SI%29213.pdf#page=2) |
| D | Kohistan | 700–5,200 Palas Valley | Cedar, pine, fir and other conifers, grading into high alpine terrain. Palas describes part of the historical footprint. | [Study](https://www.mdpi.com/2071-1050/14/24/16679) · [Context](https://jms.imde.ac.cn/en/article/doi/10.1007/s11629-020-6093-4) |
| E | Swat | 2,000–3,900 Kalam study area | Lower chir stands and upper dry temperate conifers including deodar. Kalam alone would misrepresent lower Swat. | [Study](https://www.pakbs.org/pjbot/paper_details.php?id=2042) · [Context](https://www.ppaf.org.pk/doc/programmes/Situational%20Analysis%20Report%20of%20PPR%20-%20District%20Profile%20Swat.pdf#page=30) · [Field sites](https://www.frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2024.1448648/full) |
| E | Shangla | 900–4,000 reported Puran–Takh Danda span | Field plots document chir pine, blue pine, spruce, fir and deodar. Different slopes support different assemblages. | [Study](https://dergipark.org.tr/en/download/article-file/1182572#page=2) · [Context](https://www.pakbs.org/pjbot/paper_details.php?id=11325) |

### What the literature supports

- **Dry forests are geographically coherent but span elevations.** The [Kohat Forest Division study](https://nja.pastic.gov.pk/journals/index.php/PJF/article/download/40822/39805#page=2) explicitly groups Karak, Kohat and Hangu. Phulai (*Acacia modesta*) and wild olive are diagnostic examples of the dry landscape. Hangu overlaps the elevational range of chir pine in Hazara. Neither presence of a species nor district mean elevation establishes dominance.
- **The foothill transition recurs across regions.** The [five-locality chir survey](https://www.pakbs.org/pjbot/paper_details.php?id=2042) sampled *Pinus roxburghii* in Lower Dir, Swat and Mansehra among other sites. Chir therefore occurs in B, C and E. Holding out one of these groups cannot remove the species from training.
- **Elevation alone cannot distinguish dry and moist temperate forests.** Contrast [Kalam](https://www.frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2024.1448648/full) with [Siran](https://mocc.gov.pk/SiteImage/Misc/files/Report%20of%20Carbon%20Stock%20Assessment%20in%20Siran.pdf#page=7) and [Ayubia](https://pakbs.org/pjbot/papers/1643958714.pdf#page=2). The [Shangla field survey](https://www.pakbs.org/pjbot/paper_details.php?id=11325) also found multiple conifers within a single district. Hence the separate tests for terrain and forest structure.
- **The strongest within-landscape gradient is well documented in Nandiar.** Its sequence from low thorn vegetation through chir, blue pine and mixed conifers gives a local basis for evaluating elevation-dependent transfer. Palas adds much higher, often non-forested terrain. A raw maximum elevation would poorly describe the forested part of either district.

## 7. Proximity check

I calculated great-circle distances with the haversine formula and Earth radius 6,371 km from the linked representative settlements. Each row gives the closest settlement inside its fold and the closest outside, rounded to the nearest kilometre. Numbers in the main fold table are maximum pairwise distances within each group. These are town distances, not distances between forest patches, administrative borders or road routes.

| Fold | District | Representative location and coordinate source | Latitude, longitude (°) | Nearest in fold (km) | Nearest outside (km) |
|---|---|---|---|---|---|
| A | Karak | [Karak](https://mapcarta.com/14693826) | 33.116, 71.095 | Hangu · 46 | Nowshera · 129 |
| A | Kohat | [Kohat](https://mapcarta.com/14692660) | 33.597, 71.440 | Hangu · 36 | Nowshera · 68 |
| A | Hangu | [Hangu](https://mapcarta.com/W451979575) | 33.529, 71.057 | Kohat · 36 | Nowshera · 101 |
| B | Nowshera | [Nowshera](https://urbanpolicyunit.gkp.pk/wp-content/uploads/2026/11/Nowshera-City-Master-Plan-2024-42.pdf#page=32) | 34.011, 71.988 | Batkhela · 67 | Kohat · 68 |
| B | Malakand | [Batkhela](https://mapcarta.com/14711858) | 34.616, 71.972 | Timergara · 26 | Mingora · 40 |
| B | Lower Dir | [Timergara](https://mapcarta.com/14568054) | 34.829, 71.843 | Batkhela · 26 | Mingora · 48 |
| B | Buner | [Daggar](https://mapcarta.com/14707252) | 34.511, 72.485 | Batkhela · 48 | Judba · 30 |
| C | Haripur | [Haripur](https://mapcarta.com/14699892) | 33.995, 72.933 | Abbottabad · 31 | Judba · 70 |
| C | Abbottabad | [Abbottabad](https://mapcarta.com/Abbottabad) | 34.144, 73.213 | Mansehra · 21 | Battagram · 63 |
| C | Mansehra | [Mansehra](https://mapcarta.com/14687580) | 34.336, 73.202 | Abbottabad · 21 | Battagram · 42 |
| D | Tor Ghar | [Judba](https://en.wikipedia.org/wiki/Judba) | 34.614, 72.789 | Battagram · 22 | Daggar · 30 |
| D | Battagram | [Battagram](https://www.timeanddate.com/worldclock/%401183105) | 34.683, 73.017 | Judba · 22 | Mansehra · 42 |
| D | Kohistan | [Dasu](https://mapcarta.com/34345610) | 35.269, 73.224 | Battagram · 68 | Alpuri · 66 |
| E | Swat | [Mingora](https://mapcarta.com/Mingora) | 34.773, 72.361 | Alpuri · 30 | Daggar · 31 |
| E | Shangla | [Alpuri](https://mapcarta.com/30317658) | 34.920, 72.633 | Mingora · 30 | Judba · 37 |

Daggar–Judba and Mingora–Daggar are both about 30 km across folds. District polygons can touch even when towns appear separated. Use measured tile-edge distances to document actual separation. If the apparent gain comes from one boundary pair, disclose that in the discussion.

## 8. Recommended literature for the IGARSS manuscript

### 8.1 Five IGARSS papers to include in related work

Read the first three for the evaluation design, forestry application and model choice. Cite the two 2025 papers together to distinguish related forestry tasks. The programme entries for papers 3986 and 3909 establish the topic and authorship. Check their papers before quoting numerical findings or details of their protocols.

| ID | Reference and link | How to use it |
|---|---|---|
| I1 | Z. A. Dastgheib et al. (2026). [Beyond Random Validation: Testing Spatial Generalization of Optical Machine Learning Models for Sediment Organic Matter](https://www.2020.lagirs.org/view_paper.php?PaperNum=3986&SessionID=1497). IGARSS, paper 3986, FR3.R18.4. | Closest methodological precedent among these five. Explain why spatial independence matters across Earth observation applications. Our paired test holds the target pixels fixed while removing regional labels. |
| I2 | J. C. Rojas-Lucero et al. (2026). [Aboveground Biomass Mapping in Tropical Forests Using Spectral Indices and Foundation Model Embeddings](https://doi.org/10.1109/IGARSS60577.2026.11731032). IGARSS, pp. 3525–3528. | Connect foundation-model representations to forest monitoring. Biomass is continuous, so its reported errors cannot serve as segmentation baselines. |
| I3 | E. Jalilvand et al. (2026). [Fine-Tuning NASA Prithvi EO V2.0 Foundation Model for Dynamic Irrigation Mapping](https://www.2020.lagirs.org/view_paper.php?PaperNum=3909&SessionID=1352). IGARSS, paper 3909, TU3.R15.4. | Establish prior use of Prithvi for applied mapping. Distinguish their fine-tuning task from our frozen encoder and source-only decoder training. |
| I4 | Z. Yao et al. (2025). [Forest-Type Change Detection by Synergizing Multi-Source Remote Sensing Data in a Deep Learning Model FCCDNet](https://doi.org/10.1109/IGARSS55030.2025.11242793). IGARSS, paper 4201. | Place the project alongside multi-source forest-change detection. We keep sensor and year fixed to study geographic transfer. |
| I5 | J. Shi et al. (2025). [Individual Tree Crown Segmentation Based on YOLOv5n-Seg Using High-Resolution Satellite Images of Tropical Rainforests](https://doi.org/10.1109/IGARSS55030.2025.11243801). IGARSS, paper 4074. | Establish the difference between individual crowns in high-resolution imagery and binary forest extent on a 30 m grid. |

[IGARSS 2026 accepted-paper index](https://2026.ieeeigarss.org/papers/accepted_papers.php) · [IGARSS 2025 accepted-paper index](https://2025.ieeeigarss.org/papers/accepted_papers.php)

### 8.2 Core papers beyond IGARSS

**Asad** — Start with AI-ForestWatch, Ploton et al., the ForTy split design and the two 2026 transfer studies. **Huzaifa** — Start with Prithvi, FoMo-Bench and Landsat-Bench. Each person should record the evaluation unit, the geographic exclusion rule and the source of the labels where applicable. These details matter more than comparing raw scores across different targets.

| Read first | What it changes in this paper |
|---|---|
| [Zulfiqar et al., AI-ForestWatch, 2021](https://doi.org/10.1117/1.JRS.15.024518) | Patches from the same districts supported the original evaluation. Re-run the comparator on the new partitions and imagery. Historical scores are background only. |
| [Ploton et al., spatial validation, Nature Communications, 2020](https://doi.org/10.1038/s41467-020-18321-y) | Nearby observations can give optimistic predictions of performance at new locations. The question here concerns deployment to unseen regions. |
| [FoMo-Bench](https://github.com/RolnickLab/FoMo-Bench) and [Landsat-Bench, 2025](https://arxiv.org/abs/2506.08780) | Foundation-model evaluation already exists for forestry and Landsat. Avoid a first-application claim. |
| [Prithvi-EO-2.0](https://arxiv.org/abs/2412.02732) | Justifies matched HLS surface reflectance and a single pretrained system that can be run with frozen features. |
| [ForTy benchmark, 2025](https://arxiv.org/abs/2505.01805) and [global forest typology, 2026](https://www.nature.com/articles/s41597-026-08299-5) | Geographic partitioning and embedding-based forest mapping already exist. Distinguish forest type from binary forest extent. |
| [Cross-biome forest cover fractions, 2026](https://doi.org/10.1016/j.srs.2026.100437) | Reports a transfer penalty for continuous cover. The present test concerns binary segmentation and paired regional removal. |
| [Cross-region coffee and forest segmentation, JSTARS 2026](https://doi.org/10.1109/JSTARS.2026.3704675) | Cross-region segmentation is prior work. This study excludes all target supervision in the transfer runs. |

### 8.3 Draft related-work paragraph

> Forest remote sensing studies at IGARSS have addressed forest-type change using multiple sensors [I4] and crown delineation from high-resolution imagery [I5]. Recent work has also used foundation-model embeddings to estimate tropical forest biomass [I2] and adapted Prithvi to map irrigation [I3]. A separate question concerns how well performance at familiar locations predicts performance elsewhere. Spatial validation has been investigated for optical sediment mapping [I1], while ForTy uses geographically separated blocks for forest-type evaluation. Building on AI-ForestWatch, we measure how much forest segmentation accuracy changes when training excludes an entire region, keeping the evaluation pixels fixed. We then test whether the model ranking persists across two independently produced national and provincial reference products.

Replace shorthand IDs with numbered IEEE citations. Cite Ploton et al. with I1, the ForTy benchmark at the geographic-block claim and Zulfiqar et al. for AI-ForestWatch. Include the cross-biome and coffee/forest studies when discussing geographic transfer. Cite the Nepal NLCMS, HLS, SRTM and Copernicus products where used. Keep the district literature in §§6–7 as the evidence base for fold design.

**Suggested contribution statement**

> We compare a pretrained Earth observation encoder and a conventional segmentation network on identical target locations under two training conditions, with and without regional supervision. We quantify how their geographic transfer losses vary across elevation bands and landscape types in 15 districts of Khyber Pakhtunkhwa, and test whether the observed ranking persists under bidirectional transfer between KP and western Nepal.

Use the final coverage and findings in the manuscript. A reversal between KP and Nepal, or an advantage confined to a particular landscape, is informative. Report it directly even if the primary hypothesis fails.

## 9. Four-page manuscript and submission plan

**Deadline — Monday, 11 January 2027.** Select the full-paper option for IEEE Xplore. The [paper kit](https://2027.ieeeigarss.org/Papers/paper_kit.php) specifies two columns, at least 800 words and up to four pages including figures and tables, with references excluded from that count. Use the official template. The [submission form](https://2027.ieeeigarss.org/Papers/Submission.asp) allows up to three topics. Select CCT.26 first, then L.3 (Forest and Vegetation, Application and Modelling) and SP.5 (Foundation Models and Embeddings for Earth Observation). Check [the topic list](https://2027.ieeeigarss.org/topics.php) at submission.

| Space | What the reader needs | Display |
|---|---|---|
| Page 1 | Abstract with paired transfer loss and absolute unseen-region IoU, deployment question, §8 synthesis and hypothesis. | End with the exact comparison the paper makes. |
| Page 2 | Explain the two reference sources, matched Landsat inputs, source-only training, fixed test blocks, exclusions and models. | **Fig. 1** — KP folds with sampled test footprints and a western Nepal inset. |
| Page 3 | Show each region’s within and held-out IoU for both systems. Give mean A and B, number of folds favouring each system and any ranking reversals. | **Table I** — Five regional rows and one mean. **Table II** — Both countries as targets, local versus foreign training for each model. |
| Page 4 | Explain the largest failure or reversal, report the Nepal wooded-land check, discuss differences between reference maps and conclude. | **Fig. 2** — Held-out Prithvi minus U-Net IoU by elevation and forest context in separate panels. Label support and mark zero. |

**Three checks before submitting**

1. **Match the claim to the systems tested.** Keep the agreed title. Name Prithvi-EO-2.0 and U-Net in the abstract. Only one foundation-model family is tested, so attribute any advantage to the evaluated pipeline. Do not claim that foundation models generally outperform supervised networks.
2. **Explain the Nepal sensitivity result.** Report the change in the model advantage after excluding Other Wooded Land on identical Nepal test blocks. If the ranking flips, foreground the dependence on label definitions. A stable ranking rules out that particular recoding as an explanation, while other reference differences remain.
3. **Report the real coverage.** Use measured tile distances and DEM summaries in the manuscript. Town distances and valley studies justify design choices. They cannot establish spatial independence or a causal effect of forest type. Preserve the manifest, code revision and district-level counts with the results.

**Suggested final sentence for the abstract, to fill after evaluation**

> Across five held-out KP regions, Prithvi lost [x] fewer/more forest-IoU points than U-Net and achieved [y] points higher/lower absolute IoU. The model ranking [persisted/reversed] in [direction], and excluding Nepal’s Other Wooded Land class changed the margin by [z] points.

Use the observed directions, delete alternatives and adapt this sentence if findings differ by transfer direction.
