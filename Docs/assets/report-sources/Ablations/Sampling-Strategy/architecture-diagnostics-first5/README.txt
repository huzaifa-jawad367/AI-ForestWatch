# Architecture diagnostics: first four runs plus MFF-SE seed 123

This is a read-only validation audit. It includes Vanilla UNet-MS seed 42, UNet-MFF-MS seed 42, UNet-SE-MS seed 42, UNet-MFF-SE-MS seed 42, and UNet-MFF-SE-MS seed 123. Seed 123 uses its completed `model_best.pth`. The queued seed-2024 run is outside this batch.

The coordinator waits for the active architecture training queue to finish before using the GPU. Launch it with:

```powershell
.venv\Scripts\python.exe -u Ablations\Sampling-Strategy\architecture-diagnostics-first5\diagnose.py --wait-for-training
```

All outputs are written under `results/`. The source configs, checkpoints, data split, training logs, and TensorBoard event files are only read. The validator sweeps forest-probability thresholds from 0.05 to 0.95 on the frozen validation split; it does not access the test split.
