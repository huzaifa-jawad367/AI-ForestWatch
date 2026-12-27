# Track B sliding-window evaluation

The suite covers all 18 Track B models, two architectures by three district folds by three seeds. It reuses the minimum-validation-loss checkpoints and the exact test and separate calibration memberships from the quadrant evaluations. The new suite starts once the training queue releases the single GPU.

- Original-code reference: 128×128 windows with stride 128 (see old code/inference.py). On the 256×256 Track B sources this is the existing four-quadrant evaluation. The paper describes a raster scan; these historical pickles cannot be reconstructed as verified district-wide mosaics.
- Overlapping full tiles: 128×128 windows with stride 8, origins 0 through 128 inclusive in both axes (289 windows per source). Average Forest probabilities in overlaps, then count each valid reference pixel once. Refit cutoff options on the separate stitched calibration predictions, and log realized test FPR alongside Forest recall. Test-label ceilings are reported separately.
- Historical stride-8 crop-pooled sensitivity: origins 0 through 120 in both axes (256 windows per tile). Use the same predictions for those windows, count repeated pixels at their crop multiplicity and score at the fixed threshold of 0.50. This excludes the last eight rows and columns and differs from whole-tile stitching.

The 2021 paper is available at https://annuszulfiqar2021.github.io/papers/jars-spie-accepted-work.pdf#page=11. Results and comparisons are written incrementally. The 18-run original quadrant tables are preserved.
