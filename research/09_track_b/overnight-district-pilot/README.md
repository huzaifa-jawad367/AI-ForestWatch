# Track B overnight district-holdout pilots

The queue runs six jobs serially on the local RTX 5070 Ti. Each district is paired across 18-channel Vanilla UNet and UNet+SE, seed 42. Karak and Hangu were chosen for contrasting archived regional recoverability. Kohistan provides a higher-performing historical control. Prior checkpoints trained on sources from all three districts. These models have fresh experiment initialization using the usual generic VGG weights.

| Order | Held district | Models |
| --- | --- | --- |
| 1–2 | Karak | Vanilla UNet, UNet+SE |
| 3–4 | Hangu | Vanilla UNet, UNet+SE |
| 5–6 | Kohistan | Vanilla UNet, UNet+SE |

## Scientific scope

These are exploratory whole filename-district holdouts. Individual tile footprint and acquisition independence remain unverified. The tests use historical AI-ForestWatch labeled data, with no external confirmation. Both the retained training and checkpoint-selection sets exclude all sources from the held district. Calibration draws original validation sources from five other district prefixes and has no sources in common with checkpoint selection. Each held district includes all its archived tiles, and reported comparisons use identical held support within each architecture pair. Each fold verifies source membership and exact duplicates against the historical audited image hashes. The repository loader verifies actual source file hashes. Training-only normalization and inverse-square-root frequency weights are recomputed per fold.

The training recipe uses Random-16 crop cycles, FP32, batch 32, weighted focal loss, AdamW at 3e-4, cosine decay, gradient clip 0.5 and dropout 0.6. Validation is every 465 optimizer updates, for up to 60 reporting intervals with patience 10. The minimum-validation-loss checkpoint is evaluated automatically. The evaluation counts each known pixel once. It records default-threshold metrics, AP, common-prevalence AP, the realized FPR and recall with thresholds fitted on separate calibration sources, and descriptive held-district recall ceilings at 1%, 5%, 10% and 20% FPR.

## Files

- status.json records the active job, completed jobs and failures.
- folds/ contains immutable manifests, normalization and source role plans.
- jobs/ contains resolved configs, per-run console logs, training curves, resumable checkpoints, evaluation predictions and fitted thresholds.
- comparison.csv is refreshed after successful evaluations.

Launch from the repository root with .venv/Scripts/python.exe -u research/09_track_b/overnight-district-pilot/run_queue.py queue. A restarted queue skips jobs with published evaluation results and uses the repository's last saved checkpoint if one exists.

## Overnight handoff

The first launch exposed the Random-16 wrapper's requirement for a dense reference index. The pilot now constructs that index in memory for the wrapper, which then replaces it with fresh random crops. The failed startup logs are retained. A second serial pass is already scheduled to retry any failed job after the current pass exits, reusing completed outputs and available last checkpoints. A Windows execution-state request keeps the machine awake while the primary or retry queue is active.

## Testing the paper workflow

Run these checks from the repository root using the project Python environment.

```powershell
python "Ablations/Sampling-Strategy/checks.py"
python research/09_track_b/overnight-district-pilot/check_stitching.py
```

The first command exercises synthetic CPU training, crop sampling, early stopping,
and checkpoint resume. The second checks the real stride-8 stitching and scoring
functions using a synthetic 256-pixel tile. Neither command downloads model weights.

For a dataset-backed check, install the data at the paths recorded in the frozen
manifests, then run one of the pilot smoke jobs. SegFormer also requires the pinned
Hugging Face snapshot recorded in the Experiment B pretrained metadata.

```powershell
python research/09_track_b/overnight-district-pilot/run_queue.py smoke karak UNet
```

Use a workspace with the original checkpoint and prediction artifacts for replaying
the completed evaluation and calibration analyses.
