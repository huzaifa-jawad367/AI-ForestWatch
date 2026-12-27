# Final-protocol MS architecture runs

Run the five jobs sequentially with:

```powershell
.venv\Scripts\python.exe -u Ablations\Sampling-Strategy\architecture-ms-final\run_queue.py
```

Order: UNet-MFF seed 42, UNet-SE seed 42, UNet-MFF-SE seeds 42 / 123 / 2024. The seed set is explicitly chosen here because no established three-seed set was documented.

Every job inherits the validation-selected `protocol-lr-weighting-p10/selected_config.json`. Architecture settings come from each canonical MS config, with explicit dropout 0.6. MFF and SE use process-local factory adapters to expose the underlying model's dropout argument. The root factories and configs are unchanged.

All jobs use fresh initialization, frozen split and normalization, FP32, corrected W1 focal loss gamma 2, LR 3e-4, AdamW weight decay 1e-4, cosine scheduler T_max 60 / eta_min 1e-6, batch size 32, gradient clip 0.5, dense stride-8 sampling and existing A1 augmentation. Maximum 60 epochs and early-stopping patience 10. Best checkpoint minimizes validation focal loss. No test evaluation or selection is performed by this training queue.

Configs, console logs, metrics, TensorBoard, best/last checkpoints and progress are isolated under `jobs/<job>`. `SUMMARY.md`, `comparison.csv` and `convergence.png` track validation performance. Re-running the coordinator skips completed jobs and resumes interrupted jobs from their last saved checkpoint. A failed job stops the queue for inspection.
