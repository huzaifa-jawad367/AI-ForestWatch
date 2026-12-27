# Track A follow-up execution

[Approved design](../track_a_followup_plan.md) · [Track B scope](../../09_track_b/results_portfolio/QUALITATIVE_AUDIT.md)

From the repository root, run these in separate terminals. The CPU evaluator waits for the calibration caches and writes each checkpoint result atomically.

```powershell
.venv/Scripts/python.exe -u research/08_track_a/followup/cache_remote.py *> research/08_track_a/followup/cache.log
.venv/Scripts/python.exe -u research/08_track_a/followup/evaluate.py *> research/08_track_a/followup/evaluation.log
```

Check cache.log and evaluation.log for progress and errors. The processes skip completed checkpoint files on resume. Launch one copy of each process. If the calibration cache process fails, restart it first. REPORT.md and experiment_registry.csv are created after all 45 checkpoint evaluations. The original Track A and Track B outputs are inputs and remain preserved.

The cutoff search works at float32 precision and keeps tied scores together. The original CDF shrinkage coefficient is retained with strength four, applied to exact empirical survival functions. The remote-only reference uses the archived cutoff. The ceiling is calculated on each held fold using one threshold at each FPR budget. Cap violations and unused budget are reported alongside recall.

The approved safeguard requires three sampled tiles with valid non-Forest pixels. It therefore falls back to equal-information pooling in every two-tile sensitivity setting. The other fitted methods remain informative at two tiles.
