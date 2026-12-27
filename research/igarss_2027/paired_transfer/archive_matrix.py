"""Prepare and run the serial KP archive / Nepal training matrix."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from .architecture_extensions import (EXTENSION_MODELS, EXTENSION_RATES, SEGFORMER_PIN,
                                      build_extension, config_path)
from .models import prithvi_files
from .nepal_pilot import BATCH, EPOCHS, PATIENCE, RATES, checked_manifest, feature_cache, fit
from .protocol import (FOLDS, IGNORE, MODELS, OUTPUT, PRITHVI_REVISION, REGION, ROOT,
                       RUN_ORDER, SEED, atomic_write, digest, file_digest, read_json, write_json)

PILOT = OUTPUT / "nepal-2022-pilot" / "manifest.json"
PILOT_RUN = OUTPUT / "nepal-2022-training"
MATRIX = OUTPUT / "archive-transfer-matrix"
LEDGER = ROOT / "research/10_dataset_audit/source_ledger.csv"
PICKLES = ROOT / "Data/AI_ForestWatch/Forest-Dataset/pickle_data"
ROLE = {"train": "train", "val": "validation", "test": "test"}


def priority(item):
    return digest([SEED, item])


def balanced(rows):
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda item: priority(item["tile_id"])):
        groups[row["district"]].append(row)
    districts = sorted(groups, key=priority)
    return [groups[name][i] for i in range(max(map(len, groups.values()), default=0))
            for name in districts if i < len(groups[name])]


def archived_tiles(output):
    with LEDGER.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    output_rows = []
    for row in rows:
        district = "nowshera" if row["district"] == "nowshehra" else row["district"]
        if district not in REGION:
            continue
        source = PICKLES / row["source"]
        if file_digest(source) != row["sha256"]:
            raise ValueError(f"Archived tile hash differs from audit: {source.name}")
        with source.open("rb") as stream:
            image, label = pickle.load(stream, encoding="latin1")
        if image.shape != (256, 256, 11) or label.shape != (256, 256):
            raise ValueError(f"Unexpected archived tile shape: {source.name}")
        image = np.moveaxis(image[16:240, 16:240, 1:7], -1, 0)
        label = label[16:240, 16:240]
        valid = np.isfinite(image).all(axis=0) & np.any(image != 0, axis=0)
        numbers = image[:, valid]
        if numbers.size and np.any(np.abs(numbers) > 2):
            raise ValueError(f"Unexpected TOA reflectance scale: {source.name}")
        if not np.isin(label, [0, 1, 2]).all():
            raise ValueError(f"Unknown archival label code: {source.name}")
        target = np.full(label.shape, IGNORE, np.uint8)
        target[valid & (label == 1)] = 0
        target[valid & (label == 2)] = 1
        support = int((target != IGNORE).sum())
        if support < label.size * 0.4:
            continue
        tile_id = "KP-" + source.stem
        path = output / "tiles" / f"{tile_id}.npz"
        atomic_write(path, lambda stream: np.savez_compressed(
            stream, reflectance=image * 10000, image_valid=valid, target=target,
            wooded=np.zeros_like(valid)))
        output_rows.append({"tile_id": tile_id, "country": "KP", "year": 2015, "district": district,
                            "region": REGION[district], "split": ROLE[row["temp_split_seed42_leakfree"]],
                            "valid_pixels": support, "forest_pixels": int((target == 1).sum()),
                            "source": source.name, "sha256": file_digest(path)})
    return output_rows


def prepare(output):
    frozen = output / "manifest.json"
    if frozen.is_file():
        return read_json(frozen)
    nepal, nepal_split = checked_manifest(PILOT)
    rows = archived_tiles(output)
    changes = []
    for name in REGION:
        group = sorted([row for row in rows if row["district"] == name], key=lambda r: priority(r["tile_id"]))
        counts = Counter(r["split"] for r in group)
        test = [r for r in group if r["split"] == "test"]
        for target, needs_forest in (("train", False), ("test", not any(r["forest_pixels"] for r in test))):
            if counts[target] and not needs_forest:
                continue
            for row in group:
                old = row["split"]
                if (old == target or counts[old] < 2
                        or (needs_forest and not row["forest_pixels"])):
                    continue
                changes.append({"tile": row["tile_id"], "from": old, "to": target})
                counts[old] -= 1
                counts[target] += 1
                row["split"] = target
                break
        if not (counts["train"] and counts["test"]):
            raise ValueError(f"{name}: no disjoint train/test support after archive coverage filtering")
    pool = balanced([r for r in rows if r["split"] == "train"])
    n = min(nepal["n"], *(sum(r["region"] != fold for r in pool) for fold in FOLDS))
    if n != nepal["n"]:
        raise ValueError("KP budget is smaller than the Nepal pilot budget. Freeze a new matched Nepal split first.")
    pooled = pool[:n]
    if {r["district"] for r in pooled} != set(REGION):
        raise ValueError("Pooled KP training selection lacks district support")
    plans = {"N": {role: list(nepal_split[role]) for role in ROLE.values()}}
    for key in ("K", *(f"K-{fold}" for fold in FOLDS)):
        held = key[2:] if key.startswith("K-") else None
        train = [r for r in pooled if r["region"] != held]
        inherited = {r["tile_id"] for r in train}
        train.extend(r for r in pool if r["region"] != held and r["tile_id"] not in inherited)
        val = [r for r in rows if r["split"] == "validation" and r["region"] != held]
        test = [r for r in rows if r["split"] == "test" and (held is None or r["region"] == held)]
        if not val or not test:
            raise ValueError(f"{key}: missing validation or test sources")
        plans[key] = {role: sorted(r["tile_id"] for r in group)
                      for role, group in zip(ROLE.values(), [train[:n], val, test])}
    matrix = {"n": n, "seed": SEED, "nepal_manifest_sha256": file_digest(PILOT),
              "kp_ledger_sha256": file_digest(LEDGER), "archive_split_changes": changes,
              "geometry_verified": {"KP": False, "NP": True}, "plans": plans,
              "tiles": {r["tile_id"]: r for r in rows}}
    write_json(frozen, matrix)
    print(f"Frozen {len(rows)} KP sources, {len(changes)} role adjustments, N={n}", flush=True)
    return matrix


def check_matrix(matrix, output):
    nepal, nepal_split = checked_manifest(PILOT)
    if (matrix["nepal_manifest_sha256"] != file_digest(PILOT)
            or matrix["kp_ledger_sha256"] != file_digest(LEDGER)
            or set(matrix["plans"]) != set(RUN_ORDER) or matrix["n"] != nepal["n"]):
        raise ValueError("Frozen inputs or seven-run roster changed")
    for key, split in matrix["plans"].items():
        if key == "N":
            if any(split[role] != nepal_split[role] for role in ROLE.values()):
                raise ValueError("Nepal training or test selection differs from the original pilot")
            continue
        held = key[2:] if key.startswith("K-") else None
        ids = [tile for role in ROLE.values() for tile in split[role]]
        if len(ids) != len(set(ids)) or len(split["train"]) != matrix["n"]:
            raise ValueError(f"{key}: overlapping roles or unequal training count")
        for role in ROLE.values():
            for tile in split[role]:
                row = matrix["tiles"][tile]
                if row["split"] != role or (role != "test" and row["region"] == held):
                    raise ValueError(f"{key}: invalid source role: {tile}")
        expected = [tile for tile in matrix["plans"]["K"]["test"]
                    if held is None or matrix["tiles"][tile]["region"] == held]
        if split["test"] != expected:
            raise ValueError(f"{key}: paired test membership differs")
    for item, row in matrix["tiles"].items():
        if file_digest(output / "tiles" / f"{item}.npz") != row["sha256"]:
            raise ValueError(f"Packed KP input changed: {item}")
    return nepal


def record(output, jobs, state):
    write_json(output / "queue-status.json", {"updated": datetime.now().astimezone().isoformat(),
                                              "state": state, "jobs": jobs})
    done = ("complete", "reused")
    primary = [job for job in jobs if job["model"] in MODELS]
    extension = [job for job in jobs if job["model"] in EXTENSION_MODELS]
    lines = ["# KP–Nepal serial training matrix", "",
             f"Primary matrix: {sum(job['status'] in done for job in primary)} of {len(primary)} complete or reused.",
             f"Architecture extension: {sum(job['status'] in done for job in extension)} of {len(extension)} complete.",
             "",
             "| Training setup | Model | Status | Best epoch |",
             "|---|---|---|---:|"]
    lines.extend(f"| {j['setup']} | {j['model']} | {j['status']} | {j.get('best_epoch', '—')} |"
                 for j in jobs)
    errors = [j for j in jobs if "error" in j]
    if errors:
        lines.extend(["", "## Run errors", ""])
        lines.extend(f"- {j['setup']} / {j['model']} — {j['error']}" for j in errors)
    lines.extend(["", "KP uses source-disjoint filename-district exclusions and archived 2015 TOA imagery.",
                  "Nepal uses the frozen 2022 HLS–NLCMS split.",
                  "Paired accuracy evaluation is a separate step after the fit queue."])
    atomic_write(output / "OVERNIGHT_STATUS.md", lambda f: f.write(("\n".join(lines) + "\n").encode()))


def verify_pilot(matrix, model):
    recipe = read_json(PILOT_RUN / "recipe.json")
    status = read_json(PILOT_RUN / model / "status.json")
    if (not status["complete"] or recipe["manifest_sha256"] != matrix["nepal_manifest_sha256"]
            or status["identity"] != digest(recipe) or recipe["seed"] != SEED
            or recipe["batch"] != BATCH or recipe["rates"] != RATES
            or recipe["maximum_epochs"] != EPOCHS or recipe["patience"] != PATIENCE
            or status["best_sha256"] != file_digest(PILOT_RUN / model / "best.pt")):
        raise ValueError(f"Existing Nepal fit failed exact-reuse checks: {model}")
    return status


def queue(output, matrix, hours, status_only):
    check_matrix(matrix, output)
    jobs = [{"setup": key, "model": model, "status": "waiting"}
            for key in RUN_ORDER for model in MODELS]
    jobs.extend({"setup": key, "model": model, "status": "waiting"}
                for model in EXTENSION_MODELS for key in RUN_ORDER)
    for job in jobs:
        if job["setup"] == "N" and job["model"] in MODELS:
            status = verify_pilot(matrix, job["model"])
            job.update(status="reused", best_epoch=status["best_epoch"])
        else:
            location = output / "fits" / job["setup"] / job["model"] / "status.json"
            if location.is_file():
                status = read_json(location)
                job.update(status="complete" if status["complete"] else "paused", best_epoch=status["best_epoch"])
    if status_only:
        record(output, jobs, "scheduled")
        return
    if not torch.cuda.is_available():
        raise ValueError("The serial queue requires CUDA")
    device = torch.device("cuda", 0)
    deadline = time.monotonic() + hours * 3600
    weights = OUTPUT / "prithvi" / PRITHVI_REVISION
    encoder = {path.name: file_digest(path) for path in prithvi_files(weights)}
    identity = {"matrix": digest(matrix), "encoder": encoder, "seed": SEED,
                "batch": BATCH, "rates": RATES, "maximum_epochs": EPOCHS, "patience": PATIENCE,
                "code": {name: file_digest(Path(__file__).with_name(name)) for name in
                         ("archive_matrix.py", "nepal_pilot.py", "models.py", "protocol.py")}}
    extension_identity = {
        **identity, "extension_code": file_digest(Path(__file__).with_name("architecture_extensions.py")),
        "configs": {name: file_digest(config_path(name)) for name in EXTENSION_MODELS},
        "segformer_pin": file_digest(SEGFORMER_PIN), "extension_rates": EXTENSION_RATES,
        "vgg": file_digest(Path(torch.hub.get_dir()) / "checkpoints/vgg11-8a719046.pth"),
        "architecture_source": {filename: file_digest(ROOT / "model/models" / filename) for filename in
                                ("unet.py", "unet_mff_se.py", "se_blocks.py", "segformer.py")},
    }
    for job in jobs:
        key, model = job["setup"], job["model"]
        extension = model in EXTENSION_MODELS
        if extension and any(row["model"] in MODELS and row["status"] not in ("complete", "reused")
                             for row in jobs):
            break
        if job["status"] == "reused":
            continue
        if time.monotonic() >= deadline:
            break
        split = matrix["plans"][key]
        try:
            job["status"] = "running"
            record(output, jobs, "running")
            root = PILOT.parent if key == "N" else output
            features = (feature_cache(output, split["train"] + split["validation"], matrix["tiles"],
                                      output, weights, digest(encoder), device) if model == "prithvi" else None)
            provenance = extension_identity if extension else identity
            options = ({"model_factory": build_extension, "learning_rate": EXTENSION_RATES[model]}
                       if extension else {})
            result = fit(model, root, split, output / "fits" / key, features,
                         digest({**provenance, "setup": key, "model": model}), device, deadline,
                         **options)
            job.update(status="complete" if result["complete"] else "paused", best_epoch=result.get("best_epoch"))
        except (ValueError, OSError, RuntimeError) as exc:
            job.update(status="failed", error=str(exc))
            print(f"{key}/{model}: {exc}", flush=True)
        finally:
            torch.cuda.empty_cache()
            record(output, jobs, "running")
    failed = any(job["status"] == "failed" for job in jobs)
    pending = any(job["status"] in ("waiting", "paused") for job in jobs)
    state = "finished_with_errors" if failed else "paused" if pending else "finished"
    record(output, jobs, state)
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, default=MATRIX)
    parser.add_argument("--hours", type=float, default=8)
    args = parser.parse_args()
    if args.hours <= 0:
        parser.error("Hours must be positive")
    matrix = prepare(args.output)
    queue(args.output, matrix, args.hours, args.action == "prepare")


if __name__ == "__main__":
    main()
