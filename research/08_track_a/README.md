# Reproduce Track A

Run from the repository root using the existing project environment. Main cached scoring and additional validation-only frozen inference can run in parallel. Analyze after both commands finish.

```powershell
.\.venv\Scripts\python.exe -u -B research/08_track_a/scripts/run_track_a.py *> research/08_track_a/logs/run.log
.\.venv\Scripts\python.exe -u -B research/08_track_a/scripts/infer_extra.py *> research/08_track_a/logs/inference.log
.\.venv\Scripts\python.exe -u -B research/08_track_a/scripts/analyze_track_a.py *> research/08_track_a/logs/analysis.log
```

Inputs are the frozen larger split and the provenance manifests from the latest and historical archives. A complete policy row records source ID, region prefix, role, partition, threshold, budget, actual number of local sources and eligible class counts. The old split's training sources do not enter adaptation validation. Track A does not use any independent reserved source or train new backbones.

The local prior correction applies a prior-log-odds shift using a logistic calibration fitted on the other-region scores. It is tested as a fixed posterior decision policy, so realized FPR may change. Under an identically optimized FPR criterion, a strictly monotonic intercept shift yields the same underlying threshold decisions as the unshifted score. Both cases are included. The primary CDF shrinkage blends the two estimates of the nonforest score survival curve, using k/(k+4) for k local labeled sources. Comparison variants use k+2 or k+8, or interpolate threshold logits. These are fixed variants rather than a winner chosen on evaluation outcomes.

Validation command

```powershell
.\.venv\Scripts\python.exe -B research/08_track_a/scripts/verify_track_a.py *> research/08_track_a/logs/verification.log
```
