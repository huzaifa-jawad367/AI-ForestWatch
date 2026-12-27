# Track B verification and external results

## District pilot

All six seed-42 evaluations completed. At 5% FPR, recall ceilings were 45.0–46.2% in Karak, 33.5–37.3% in Hangu and 51.8–55.3% in Kohistan. Other-district calibration realized only 0.51–0.71% FPR in Karak, with 15.08–17.41% recall. That large shortfall is partly an operating-point mismatch. Hangu retains a lower ceiling at the same allowed FPR, suggesting a score-ranking limitation under this burden in the pilot. The architecture comparison is district-dependent and uses one seed. [Pilot data](overnight-district-pilot/comparison.csv)

## Acquisition provenance

Verified all 3,163 fold-by-source references against the pinned SHA-256 values (1,053 Karak, 1,048 Hangu, 1,062 Kohistan) and verified district exclusion and no duplicate pickle bytes within folds. The same source can appear in multiple folds. Inspected the named georeferenced regional Landsat TIFFs, with B1–B11 and a separate BQA channel, and removed BQA for comparison. Exact 256-pixel grid matching of the 292 held tiles gave zero matches. The sampled pickle payload consists of image and mask arrays. Available raster tags describe bands and georeferencing but supply no acquisition date or scene ID for those tiles. Prior attempts also failed to link shifted crops. So the completed tests remain exploratory filename-district holdouts. [Audit output](provenance_checks.json) · [Earlier provenance follow-up](../../Docs/28-regional-source-provenance-followup.md)

## Public external check

ForTy/GVFT retained 8,190 resolved sites in nine coarse geographic zones. Scores sum the four forest classes, with tree crops/agroforestry outside the Forest class. Fit from other zones with a one-degree boundary buffer; bootstrap 10-degree evaluation cells conditional on fixed fitted thresholds. At a 5% target, unweighted achieved FPR was 2.59–8.76%, exceeding budget in six of nine zones. Retrospective recall ceilings at that cap were 77.88–91.72%. The global stratum-area-weight sensitivity gave realized FPR of 2.95–11.17%, exceeding budget in four zones, and ceilings of 83.35–97.58%. The stratified sample, different Forest definition and 10 m product make these a test of the diagnostic on external scores rather than a direct numerical comparison with AFW or an AFW checkpoint transfer. Both summaries support geographic variation and imperfect threshold transport. They do not establish a beneficial local adaptation rule. [Protocol](external-forty-gvft/protocol.md) · [Metrics and intervals](external-forty-gvft/operating_points.csv) · [Reference release](https://doi.org/10.25452/figshare.plus.33093404) · [ForTy paper](https://doi.org/10.1038/s41597-026-08299-5)

## Replication queue

Seeds 123 and 2024 repeat the existing three district by two architecture matrix, bringing the target to 18 runs total. The local RTX 5070 Ti runs jobs serially and evaluates each validation-loss-selected checkpoint. The replication launcher leaves the seed-42 results in place and publishes separate status and comparison files per seed. A rough estimate from the seed-42 timings is 11–13 hours if the replications have similar early stopping. The 60-interval training cap leaves room for a longer runtime. [Seed-123 status](overnight-district-pilot/status-s123.json) · [Launcher log](overnight-district-pilot/replicate.log)
