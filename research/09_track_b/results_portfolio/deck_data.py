"""Snapshot comparable results for the IGARSS faculty presentation."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "overnight-district-pilot"
EXT = PILOT / "architecture-extension"
A = HERE.parents[2] / "research/08_track_a/tables"
original = pd.read_csv(PILOT / "sliding-window/comparison.csv")
extension = pd.read_csv(EXT / "sliding-window/comparison.csv")
status = json.loads((EXT / "status.json").read_text())
quadrants = [job for job in status["jobs"] if
             (EXT / "jobs" / job["run_id"] / "evaluation/operating_points.json").is_file()]
assert len(original) == 18 and len(extension) == len(quadrants) == 27
assert original.run.is_unique and extension.run.is_unique
matched = original[original.seed.isin([42, 123, 2024])]
policies = pd.read_csv(A / "primary_policy_summary.csv").query("requested == 2")
external = pd.read_csv(HERE.parent / "external-forty-gvft/operating_points.csv").query("budget == 0.05")
tiles = pd.read_csv(HERE / "qualitative_tile_counts.csv.gz").query(
    "policy == 'default' and stratum == 'all'"
)
influence = []
for district, group in tiles.groupby("district"):
    iou = {}
    omitted = {}
    for arch, rows in group.groupby("architecture"):
        table = rows.pivot(index="source_id", columns="seed", values=["tp", "fp", "fn"])
        tp = table["tp"]
        union = tp + table["fp"] + table["fn"]
        iou[arch] = tp.sum() / union.sum()
        omitted[arch] = ((tp.sum() - tp) / (union.sum() - union)).mean(axis=1)
    for arch in iou:
        change = iou[arch] - iou["UNet"]
        leave_one = omitted[arch] - omitted["UNet"]
        influence.append(dict(district=district, architecture=arch, mean_delta=change.mean(),
                              min_seed=change.min(), max_seed=change.max(),
                              min_omit=leave_one.min(), max_omit=leave_one.max()))
pd.DataFrame(influence).to_csv(HERE / "qualitative_iou_sensitivity.csv", index=False)
records = lambda frame: json.loads(frame.to_json(orient="records"))
data = {
    "date": datetime.now(timezone.utc).strftime("%d %b %Y · %H:%M UTC"),
    "original": records(matched), "extension": records(extension),
    "quadrants": quadrants, "total": len(status["jobs"]),
    "policies": records(policies), "external": records(external),
    "strata": records(pd.read_csv(HERE / "qualitative_strata_by_run.csv")),
    "examples": records(pd.read_csv(HERE / "qualitative_example_counts.csv")),
}
(HERE / "deck_snapshot.json").write_text(json.dumps(data, indent=2), encoding="utf8")
