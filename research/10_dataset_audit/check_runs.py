"""Verify exact saved runs against the audit's frozen fold manifests."""
import hashlib
import json
from pathlib import Path

from audit import OUT, ROOT, FOLDS, as_csv, read

pilot = FOLDS.parent
archive = ROOT.parent / "AI-ForestWatch-investigation/research/investigation/runs"
roots = [pilot, pilot / "architecture-extension"]
entries = []
for base in roots:
    for path in sorted((base / "sliding-window").glob("*-ms-s*.json")):
        result = read(path)
        entries.append((base, result, result["run"], result["district"]))
for path in sorted((archive / "stitched").glob("*.json")):
    result = read(path)
    entries.append((archive, result, result["run"], result["district"]))
assert len(entries) == 51, len(entries)
rows = []
for base, result, run, district in entries:
    job = base / "jobs" / run
    config = read(job / "config.json")
    args = config["train_data_loader"]["args"]
    fold = FOLDS / district
    split_hash = hashlib.sha256((fold / "manifest.json").read_bytes()).hexdigest()
    norm_hash = hashlib.sha256((fold / "normalization.json").read_bytes()).hexdigest()
    assert args["split_manifest_sha256"] == split_hash, run
    assert args["normalization_sha256"] == norm_hash, run
    assert read(fold / "normalization.json")["split_sha256"] == split_hash
    checkpoint = (job / "artifacts/models" / config["name"] / config["arch"]["type"] /
                  run / "checkpoints/best_val_loss.pth")
    if not checkpoint.is_file():
        candidates = list((job/"artifacts/models").rglob("best_val_loss.pth"))
        assert len(candidates) == 1, run
        checkpoint = candidates[0]
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    assert result["checkpoint_sha256"] == checkpoint_hash, run
    rows.append(dict(run=run, district=district, split_sha256=split_hash,
                     normalization_sha256=norm_hash, checkpoint_sha256=checkpoint_hash))
as_csv("checkpoint_bindings.csv", rows)
print(f"Verified {len(rows)} saved split, normalization and evaluated checkpoint bindings.")
