# Deadline feasibility

From Dec 15 to Jan 11 is 27 calendar days by date difference, 26 from Dec 16. Jan 2 evidence lock is much tighter than paper submission. Assume ~12 research workdays before lock including discussion and holiday capacity, 3–5 focused h/day (36–60 h), one researcher plus optional professor/remote-sensing reviewer, one shared GPU in short available windows, and 16–26 focused manuscript/verification hours from Jan 3–10. Confirm actual availability before committing. Add 25–35% contingency for failed reads, debug, unreliable metadata and new plots.

| Scenario | Time and compute estimates | Outcome |
| --- | --- | --- |
| Cache-ready A | 4–6 focused days (roughly 15–26 h) for verification, O5 eligibility, O1, basic O2 and figure preparation, then 16–26 h writing/review. 4–18 CPU h, 0 planned GPU hours. | Credible by deadline if fallback threshold and uncertainty fit the data. |
| Partial cache missing / optional geometry | 2–3 extra focused days, roughly 0–6 GPU h capped fixed inference plus data setup. Keep only one/two models. | Feasible with early fallback and simplification. |
| New geographic domain or reader adjudication | External dependency with uncertain lead time. | Off critical path. Present bounded conclusions if unavailable. |
| Train paired factorial or spectral ablation | Existing paired run timestamps show architecture-dependent per-update cost. Plan 30–80 and 25–70 GPU h respectively for scoped multi-run campaigns, with serious debugging and analysis time. These are estimates, not throughput guarantees. | Defer from first A paper. |
| Two IGARSS submissions | Separate result package, time and review likely exceed capacity. B has no validated held-out signal. | Plan one. Revisit later. |

Archive inspection found 32 latest NPZ prediction files totaling ~820.7 MB. Budget a few GB beyond this for merged arrays and outputs, benchmark I/O in the pilot, and avoid duplicating caches. Recompute selectively if checkpoints/inputs/hashes survive. Confirm reviewer availability before the holidays. The official cutoff is Jan 11, 11:59 p.m. AoE. Plan Jan 11 local upload. [Official cutoff](https://2027.ieeeigarss.org/papers.php) · [Archived timing](../../Docs/47-paired-depth-followup-analysis.md) · [Prediction manifests](../../Docs/56-eight-model-oracle-and-regional-analysis.md)
