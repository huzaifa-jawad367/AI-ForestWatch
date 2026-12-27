"""Rebuild only the remote Track B stitched calibration maps."""
import argparse
import ctypes
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PILOT = ROOT / "research/09_track_b/overnight-district-pilot"
EXT = PILOT / "architecture-extension"
CACHE = HERE / "remote"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def roster():
    for folder in (PILOT, EXT):
        with (folder / "sliding-window/comparison.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                yield folder, row


def cache(folder, row):
    sys.path.insert(0, str(PILOT))
    import run_queue as queue
    modules = queue.modules
    if folder == EXT:
        import extended_architectures as extension
        modules = extension.modules
    spec = importlib.util.spec_from_file_location("stitch", PILOT / "sliding-window/evaluate.py")
    stitch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stitch)
    from metrics import at_threshold
    from utils.training_protocol import load_normalization, sha256_file

    run, arch, district = (row[key] for key in ("run", "architecture", "district"))
    record = read(folder / "sliding-window" / f"{run}.json")
    job = folder / "jobs" / run
    cfg = read(job / "config.json")
    checkpoint = job / "artifacts/models" / cfg["name"] / arch / run / "checkpoints/best_val_loss.pth"
    assert sha256_file(checkpoint) == record["checkpoint_sha256"] == row["checkpoint_sha256"]
    plan = read(PILOT / "folds" / district / "plan.json")
    with np.load(job / "evaluation/maps" / f"{run}_calibration_best_val_loss.npz", allow_pickle=False) as saved:
        ids, target = saved["source_ids"], saved["target"]
    assert list(ids) == list(plan["calibration"]) and len(ids) == 51
    args = cfg["train_data_loader"]["args"]
    for name in ids:
        assert sha256_file(Path(args["data_dir"]) / name) == plan["calibration"][name]
    _, diagnostic = modules()
    diagnostic.config = lambda _: cfg
    model, _ = diagnostic.load_model(dict(run_id=run, architecture=arch, seed=int(row["seed"])), checkpoint)
    norm = load_normalization(args["normalization_path"], args["normalization_sha256"],
                              args["split_manifest_sha256"], args["bands"])
    scores, _ = stitch.predict(model, diagnostic.DEVICE, diagnostic, args, ids, target, norm, False)
    neg = np.sort(scores[target == 0])
    for item in record["stitched_budgets"]:
        t, limit = (item[key] for key in ("threshold", "target_fpr"))
        if t > 1:
            actual = 0
            assert (neg >= 0).mean() > limit
        else:
            actual = (len(neg) - np.searchsorted(neg, np.float32(t))) / len(neg)
            k = int(np.floor(limit * len(neg)))
            excluded = neg[len(neg)-k-1]
            # The archived routine used observed positive score ties as well.
            if t > excluded:
                assert actual <= limit
            assert abs(actual - item["calibration_fpr"]) <= 2 / len(neg), (run, t, actual, item)
    with np.load(folder / "sliding-window" / f"{run}-test-maps.npz", allow_pickle=False) as saved:
        assert not set(ids) & set(saved["source_ids"])
        point = next(v for v in record["stitched_budgets"] if v["target_fpr"] == .05)
        replay = at_threshold(saved["target"], saved["probability"], point["threshold"])
        assert all(replay[k] == point[k] for k in ("tp", "tn", "fp", "fn"))
    tmp = CACHE / f"{run}.tmp.npz"
    np.savez_compressed(tmp, source_ids=ids, target=target, probability=scores,
                        checkpoint_sha256=record["checkpoint_sha256"])
    tmp.replace(CACHE / f"{run}.npz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--one")
    args = parser.parse_args()
    jobs = list(roster())
    assert len(jobs) == 45 and len({r["run"] for _, r in jobs}) == 45
    CACHE.mkdir(exist_ok=True)
    if args.one:
        folder, row = next(x for x in jobs if x[1]["run"] == args.one)
        cache(folder, row)
        return

    import subprocess
    preflight = [f"{d}-unet-ms-s42" for d in ("karak", "hangu", "kohistan")]
    order = preflight + [r["run"] for _, r in jobs if r["run"] not in preflight]
    kernel = ctypes.WinDLL("kernel32")
    kernel.SetThreadExecutionState(0x80000001)
    try:
        for run in order:
            if (CACHE / f"{run}.npz").exists():
                continue
            started = time.perf_counter()
            print(f"START {run}", flush=True)
            subprocess.run([sys.executable, "-u", __file__, "--one", run], cwd=ROOT, check=True)
            print(f"DONE {run} {time.perf_counter() - started:.1f} seconds", flush=True)
    finally:
        kernel.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
