# Track B architecture extension

The serial queue adds 27 multispectral jobs: UNet + MFF, UNet + MFF + SE, and SegFormer B3 across Karak, Hangu, and Kohistan and seeds 42, 123, and 2024. Training uses the archived district manifests, random-16 sampling, 465 optimizer updates per validation interval, a 60-interval cap, patience 10, and minimum validation loss for checkpoint selection.

The UNet variants use the pilot CNN recipe. SegFormer uses the pinned ImageNet MiT-B3 encoder snapshot, its native decoder regularization, and the repository's AdamW and per-update warmup/polynomial recipe over 27,900 updates. Its input projection is initialized for 18 bands. Interpret comparisons with SegFormer as comparisons of model recipes.

Each completed training job is evaluated on the original quadrant protocol and on stitched stride-8 windows with the same separate calibration membership as the pilot. The pilot's exploratory geographical provenance limitation applies.

Progress is recorded in `status.json`. Per-run logs are under `jobs/`. Stride-8 metrics are written incrementally to `sliding-window/comparison.csv`.

To resume after interruption, run from the repository root:

```powershell
.venv/Scripts/python.exe -u research/09_track_b/overnight-district-pilot/extended_architectures.py queue
```

The launcher skips finished evaluations and the trainer resumes from the most recent saved validation checkpoint when available. Start only one instance of the queue.
