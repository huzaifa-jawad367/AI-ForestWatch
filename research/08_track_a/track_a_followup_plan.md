---
type: experiment
project: ai-forest-watch
direction: regional-recoverability
status: draft
created: 2026-12-22
produced_by: experiment-design-review
proxy_metric: none
---

# Track A follow-up using the 45 Track B checkpoints

**Approved by the author.** [Execution and reproducibility record](followup/README.md)

## Question and evidence

Can a cutoff fitted with four local labeled tiles recover Forest recall on other tiles from the same district while keeping the realized non-Forest false-positive rate (FPR) at or below 5%? Compare against a pooled cutoff that receives exactly the same local and remote labels.

The original Track A established the diagnostic and tested local fitting and fixed shrinkage. At the two-tile budget, equal-information pooling reached 44.66% recall at 5.26% FPR, local-only reached 52.29% at 14.95% FPR, and primary shrinkage reached 41.40% at 5.14% FPR. This follow-up changes the evidence base to frozen district-holdout checkpoints and tests one new safeguard against dependence on a single calibration tile. The full Track B matrix shows the opportunity most clearly in Karak, with 14.88% transferred recall at 0.44% FPR and a 49.89% retrospective ceiling at the 5% cap. [Track A report](track_a_report.md) · [Track B results](../09_track_b/results_portfolio/QUALITATIVE_AUDIT.md)

## Inputs and separation

- All **45 frozen minimum-validation-loss checkpoints**. Five multispectral model recipes × Karak, Hangu and Kohistan × three training seeds. Reuse the saved stitched stride-8 test maps on **292 unique target tiles** (66, 40 and 186). The same tile IDs and valid masks must match across models within each district.
- Reuse the **51 remote calibration tiles per checkpoint** in the archived manifests, with each checkpoint's own normalization and stitched evaluation settings. The existing JSON preserves fitted remote thresholds, while the stitched runner saves the raw score maps for test only. For equal-information pooling, regenerate **only remote calibration scores** through frozen inference and cache them. Verify against the archived remote thresholds and confusion counts on one checkpoint per district before the sweep.
- Partition each target district into three disjoint folds of whole source tiles, balanced approximately by reference Forest prevalence and using a fixed split seed. Use the identical membership across architectures and training seeds. In each outer fold, draw local calibration tiles exclusively from the other two folds and apply the threshold exclusively to the target fold. Share draws across methods and checkpoints. Draws are uniform without replacement from the calibration pool and nested within each draw so that larger budgets add tiles. Log single-class support and fallback. If verified scene or overlap groups already exist in the archive, keep each group intact. With the current filename metadata, the result is a retrospective source-disjoint study. Acquisition independence is unverified.
- Use ten reproducible draws per fold and label budget, with four tiles primary. Two and eight are sensitivity budgets. Zero labels reuses the archived remote-only operating point. Use fixed fold seed 4201 and draw seed 4202, and save the actual source IDs. Fold construction and FPR limits are fixed before running any follow-up fits.

## Methods and controls

All fitted methods take the smallest threshold that meets the applicable empirical FPR cap on calibration data, using complete tied-score groups and an above-maximum threshold for the empty prediction. Given calibration labels, this maximizes recall among feasible threshold choices. Pool known negative pixels for the primary cutoff objective. Keep crop geometry, masking, checkpoint, calibration source access and evaluation support fixed when comparing matched methods.

| Method | Label access | Purpose |
| --- | --- | --- |
| Remote-only cutoff | Same 51 remote sources | Zero-local-label reference and replay check |
| Equal-information pooling | Remote sources plus the sampled local tiles | **Primary baseline** with the same data access as the proposed rule |
| Local-only cutoff | Same sampled local tiles | Tests whether local geography helps and shows budget instability |
| Fixed CDF shrinkage | Same remote and local sources | Reuse original primary rule and strength as an existing adaptation baseline |
| **Local cutoff with a leave-one-tile safeguard** | Same remote and local sources | Candidate rule. Calculate the local cutoff on all sampled tiles and on each leave-one-tile-out subset. Use the most conservative of those cutoffs. Fall back to equal-information pooling when fewer than three sampled tiles have valid non-Forest support or a required subset has no valid negatives. |

The most informative comparison is **candidate versus local-only** for the effect of the safeguard, and **candidate versus equal-information pooling** for a practical improvement. The candidate's leave-one-tile checks assess calibration sensitivity. They supply no guarantee of FPR on held tiles. Spatial and hierarchical dependence motivate validation on groups, and class-conditional error-control methods motivate inspecting the realized burden. The tile dependence here precludes inheriting pixel-level guarantees. [Roberts et al., spatial cross-validation](https://doi.org/10.1111/ecog.02881) · [Tong, Feng and Li, class-conditional error control](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/)

## Endpoints and decision rule

- **Primary comparison** uses four local tiles and a 5% target on all 45 checkpoints. For each district and draw, combine held-fold confusion counts to count each tile once. Report mean recall gain in percentage points, realized FPR change, cap violation frequency and excess above the cap, and the number of joint wins. A joint win means at least **+2 pp Forest recall** over equal-information pooling, realized FPR **≤5%**, and **no FPR increase versus pooling**. The strict equal-burden criterion carries forward the conservative Track A interpretation. Also show feasible recall gains that use otherwise unused FPR budget.
- **Overall decision.** Advance a positive adaptation claim if the equal-district mean recall gain is at least +2 pp, the candidate does not increase the cap-violation frequency relative to pooling, and the joint gain direction is supported in at least two districts. For this last check, require a district mean recall gain of at least +2 pp, mean realized FPR ≤5%, and no mean FPR increase versus pooling. Report exceptions and uncertainty. A gain confined to Karak can support a scoped case result. Failure of the joint criterion supports the diagnostic manuscript with a transparent negative adaptation result.
- **Sensitivity.** Report district and architecture results, individual seeds, source-macro recall/FPR with class support, leave-one-evaluation-tile influence conditional on fitted cutoffs, and a paired source bootstrap conditional on these districts and fitted cutoffs. Keep label-draw variability separate. Training seeds and overlapping draws share tiles. Give each district equal weight in the overall summary. Evaluate 1%, 10% and 20% targets at the four-tile budget and label-budget sensitivity at 5%. Treat all sensitivity results as descriptive.
- **Headroom.** Report the retrospective 5% recall ceiling on the corresponding held support. If the transferred operating point breaches the cap, report the breach and avoid describing its recall difference from the ceiling as recoverable gain. Keep target labels used for the ceiling out of all cutoff fits.

## Execution gates and ETA

| Stage after approval | Scope | Estimate |
| --- | --- | --- |
| Implement and preflight | Freeze the manifests and draws. Run synthetic tie and empty-support checks, then verify one frozen checkpoint per district against saved results. | 1–2 hours including implementation and review of checks |
| Generate missing remote caches | 45 × 51 tiles × 289 windows, existing GPU and frozen inference. Save one cache per checkpoint. The pilot logged roughly 2–5.5 minutes per checkpoint for both remote and target inference combined. | 45–120 minutes GPU, provisional |
| Fit and evaluate | Sort/cache per-source negative scores once, reuse across pooled/local fits, and score held folds via count lookups. Run grouped sensitivity and prepare tables and plots. | 1–3 hours CPU and reporting |

Allow **3–7 hours from approval to a checked report** if the checkpoint paths are intact and the GPU is available. The first usable preflight output should arrive within **1–2 hours**. If remote caches cannot be reconstructed, keep the archived remote-only control and pause the equal-information comparison for review. Keep the original results and report separate from the follow-up.

## Deliverables and review decisions

Save a manifest, a reproducible command, configs, logs, per-fit thresholds, per-tile confusion counts, regional and architecture tables, recall–FPR figures and a short decision report in a new Track A follow-up directory. Update the analysis registry after execution. Deposit the method literature records with the draft in the shared project workspace. No backbone retraining or new data are needed.

Before execution, approve or revise **four local tiles as the primary labeling budget**, **5% realized FPR as the primary cap**, and the **+2 pp joint improvement criterion**. These are study choices based on the prior Track A protocol and available tile support.
