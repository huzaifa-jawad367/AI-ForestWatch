# AI-ForestWatch failure analysis and explainability

Companion to the [eight-slide PDF](../../output/pdf/AI-ForestWatch_Failure_Analysis_and_Explainability.pdf). The diagnostics use archived predictions and frozen-model inference. No models were retrained. [Analysis protocol](../../research/12_failure_analysis/PROTOCOL.md)

## Slide 1 — Where the forest models fail

**What we ran.** We analyzed stitched predictions from 45 checkpoints across five model recipes, three seeds and three held districts. The 292 test tiles are shared across seeds within each district. The perturbation analysis used six tiles per district and two models, giving 36 tile–checkpoint pairs.

**How to read it.** Recall is the share of reference Forest detected. A 5% false-positive rate (FPR) cap allows up to 5% of labeled Non-Forest pixels to be called Forest. These thresholds were chosen retrospectively using held labels, so they measure attainable recall on these scores. Patch-size groups use the same district cutoff. Boundary and interior each get a separate cutoff under the same cap.

**What it means.** Small patches and boundaries stand out as recurring failure modes. The tiles had already been inspected, so these results are exploratory.

## Slide 2 — Small Forest patches have much lower recall

**What we ran.** We grouped reference Forest pixels into within-tile components that can connect by an edge or corner. Small patches contain at most 64 pixels. Large patches contain at least 1,024. Intermediate sizes are excluded from this contrast.

**How to read it.** Small-patch recall is 5.5–10.4%, versus 54.4–59.0% for large patches. Both groups use the original district cutoff, so 5% is a district-wide budget. Patch groups contain only Forest pixels and have no separate FPR denominator. The table shows pixel support and the fixed-cutoff tile-bootstrap range for Vanilla U-Net’s large-minus-small recall gap.

**What it means.** Small connected components are often missed at this operating point. Tile edges and unknown labels can break a stand into smaller components. Patch size and boundary proximity may also coincide, so this comparison cannot isolate size as the cause.

## Slide 3 — Boundary misses persist under a common budget

**What we ran.** On mixed-label tiles, we separated pixels within three pixels of the opposite known class from those farther away. Both strata contain Forest and Non-Forest. We repeated the comparison with a one-pixel boundary band.

**How to read it.** Each stratum gets its own retrospective threshold at the same 5% FPR cap. Boundary recall is 6.6–15.4%, versus 59.8–68.5% in interiors. The one-pixel check shows the same direction.

**What it means.** Even with a threshold chosen separately for boundary pixels, the scores separate Forest from Non-Forest less effectively at this budget. Mixed pixels, image–label misalignment and model behavior could all contribute. The experiment does not identify their relative roles.

## Slide 4 — Spectral contrast and Forest coverage vary in value

**What we ran.** Within each district, we ranked mixed tiles by Forest share and, separately, by the absolute difference between median NDVI of Forest and Non-Forest. Each eligible tile had at least 64 usable pixels of each class. We compared the bottom and top thirds, each at its own retrospective 5% FPR cap.

**How to read it.** Higher Forest coverage corresponds to better recall in Karak and Hangu, whereas Kohistan reverses the pattern (19.9% versus 49.3%). Higher NDVI separation corresponds to better recall in Hangu and Kohistan, with a slight reversal in Karak (38.4% versus 40.9%). The table shows the number of Forest and Non-Forest pixels in the NDVI groups.

**What it means.** These are district-specific associations. NDVI separation uses reference labels and may track patch geometry, scene composition or reference quality. This does not measure what adding NDVI to a model would improve.

## Slide 5 — Different models miss many of the same pixels

**What we ran.** We paired Vanilla U-Net with each alternative on identical Forest pixels at the same seed and district. Each checkpoint has its own retrospective threshold under the district-wide 5% FPR cap.

**How to read it.** The left heatmap shows common misses. The right shows Forest pixels the alternative detects and Vanilla misses. In Karak, MFF+SE detects 13.3% that Vanilla misses, Vanilla detects 4.0% that MFF+SE misses, and both miss 40.6%.

**What it means.** There is some complementary detection alongside substantial shared failure. A rule that flags Forest when either model does can also add false alarms. The slide counts only Forest outcomes, so it cannot establish an ensemble gain at matched FPR or identify reference errors.

## Slide 6 — Occlusion checks what changes the scores

**What we ran.** We used six selected tiles per district and two seed-42 models, Vanilla U-Net and MFF+SE. We replaced a Forest-rich 48 × 48 target patch with per-band medians in three conditions (all bands, visible, or NIR/SWIR). A distant, predominantly Non-Forest patch of the same size received all-band replacement as a control. The probe rebuilt derived indices, kept normalization and stitching fixed, and checked baseline reproduction and a no-op.

**How to read it.** The bars measure absolute score changes on reference Forest pixels inside the same target patch. The table reports how much larger the local all-band effect was than the distant effect, with bootstrap ranges over sampled tiles. All six model–district differences are positive (+2.5 to +5.9 points of Forest score).

**What it means.** Local median replacement changed target scores more than the distant control in this sample. The control differs in land cover as well as position. The edits can create atypical inputs, and recomputing indices changes multiple model features. This probe measures sensitivity to the specified edits and cannot rank the causal importance of individual bands.

## Slide 7 — Perturbations can raise or lower Forest scores

**What we ran.** We used the same probe to measure signed score differences and count binary flips at each checkpoint’s unperturbed district cutoff.

**How to read it.** All-band target replacement shifts the mean Forest score by +2.20 points in Karak, −1.08 in Hangu and +0.81 in Kohistan. In Karak, 6.2% of all reference Forest pixels inside the target flip from detected to missed and 13.2% flip in the opposite direction.

**What it means.** A small signed average can hide changes in both directions. A higher mean Forest score on reference Forest pixels does not establish a better segmentation result. The slide does not measure what happens to false positives after the intervention.

## Slide 8 — Matched maps show where the score changes

**What you see.** Each row shows one selected Vanilla U-Net example from Karak, Hangu or Kohistan. From left to right, the panels show RGB context, the original Forest score, the score change after tampering with the target patch, and the score change after editing the distant patch. Orange outlines mark the patch locations. Red indicates a lower Forest score, blue a higher score. Unknown pixels are blank in the score maps. RGB is contrast-stretched per tile.

**What it means.** The two change maps share a color scale, so you can compare the location and magnitude of the response and see whether it extends beyond the edited patch. These examples illustrate possible responses. They cannot establish how common a response is, whether a reference label is wrong, or which species produced the signal.
