# IGARSS 2027 experiment results

Each phase documents the protocol and results. Phase counts can overlap when fits or evaluations were reused. Paths to raw results and analysis code refer to the workstation checkout or the separate write-up bundle.

| Phase | Results | Scope |
| --- | --- | --- |
| 1 | [Seed-42 transfer baselines](experiments/01-seed-42-transfer-baselines.md) | Five supervised and foundation-model systems, including the original Prithvi–U-Net comparison |
| 2 | [VMamba architecture and training controls](experiments/02-vmamba-foundation-controls.md) | Frozen-head transfer, end-to-end comparison, and full-archive checks |
| 3 | [Three-seed foundation-model transfer matrix](experiments/03-three-seed-foundation-transfer-matrix.md) | 84 fits and 108 evaluations for Prithvi, DOFA, TerraMind, and U-Net |
| 4 | [KP source-label learning curve](experiments/04-kp-source-label-learning-curve.md) | 39 new fits and 54 new evaluations across pooled KP and two KP exclusions |
| 5 | [AlphaEarth local and external pilots](experiments/05-alphaearth-local-and-transfer-pilots.md) | Nepal local fit and Nepal-to-KP-2020 transfer |
| 6 | [Threshold, model selection, and test-tile sensitivity](experiments/06-threshold-selection-and-leverage-audits.md) | I1–I3 analysis of saved predictions, source-validation inference, and paired comparisons |
| 7 | [Shared KP-2020 georeferenced transfer evaluation](experiments/07-kp-2020-common-cohort.md) | I7 head-to-head comparison on 60 fixed JRC tiles |
| 8 | [I12 western Nepal local-label pilot](experiments/08-nepal-local-label-pilot-i12.md) | 24 training fits plus threshold-only and source-only controls |
| 9 | [Full I12 western Nepal local-label experiment](experiments/09-nepal-local-label-full-i12.md) | 160 fits and 248 evaluations across four models and five paired draws |
| 10 | [Partial encoder training](experiments/10-partial-encoder-transfer.md) | 18 matched fits and 27 evaluations on pooled KP, western Nepal, and KP Group A |
| 11 | [I12 matched learning rates](experiments/11-i12-matched-learning-rates.md) | 80 controlled fits comparing KP and local-only initialization for Prithvi and U-Net |
| 12 | [I12 extension to 32 local tiles](experiments/12-i12-32-local-tiles.md) | 40 additional training trajectories, two step budgets, and 90 evaluations |
| 13 | [Three-seed downstream transfer comparisons](experiments/13-downstream-three-seed-transfer.md) | 77 new fits and seven reused VMamba fits covering the four additional systems and all seven transfer setups |

The [combined three-seed report](../../output/igarss_2027/downstream-three-seed-matrix/COMBINED_REPORT.md) includes four foundation systems and four downstream systems.
