"""Train and report the 2022 Nepal U-Net and Prithvi pilot."""

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import torch

from .models import PrithviHead, UNetAdapter, encode, load_encoder, masked_loss, prithvi_files
from .protocol import (IGNORE, MEAN, MODELS, OUTPUT, PRITHVI_REVISION, SEED, STD,
                       atomic_write, confusion, digest, file_digest, iou, normalize,
                       read_json, write_json)


BATCH = 8
EPOCHS = 30
PATIENCE = 5
RATES = {"unet": 0.0003, "prithvi": 0.001}


def checked_manifest(path):
    manifest = read_json(path)
    split = manifest["plans"]["N"]
    rows = manifest["tiles"]
    groups = [split[role] for role in ("train", "validation", "test")]
    ids = [item for group in groups for item in group]
    if (any(not group for group in groups) or len(ids) != len(set(ids))
            or manifest["seed"] != SEED or len(groups[0]) != manifest["n"]
            or sorted(groups[2]) != sorted(manifest["test"]["NP"])):
        raise ValueError("Inconsistent or overlapping Nepal splits")
    blocks = [{rows[item]["block"] for item in group} for group in groups]
    if sum(map(len, blocks)) != len(set.union(*blocks)):
        raise ValueError("A spatial block occurs in multiple splits")
    for role, group in zip(("train", "validation", "test"), groups):
        for item in group:
            row = rows[item]
            tile_path = path.parent / "tiles" / f"{item}.npz"
            if (row["country"], row["year"], row["split"]) != ("NP", 2022, role):
                raise ValueError(f"Wrong country, year or split for {item}")
            if file_digest(tile_path) != row["sha256"]:
                raise ValueError(f"Frozen tile changed: {item}")
    return manifest, split


def load_tile(root, item):
    with np.load(root / "tiles" / f"{item}.npz", allow_pickle=False) as data:
        target, wooded = data["target"], data["wooded"]
        image = normalize(data["reflectance"], data["image_valid"])
    if not np.isin(target, [0, 1, IGNORE]).all() or np.any(wooded & (target != 0)):
        raise ValueError(f"Invalid target or Other Wooded Land mask: {item}")
    return image, target, wooded


def feature_cache(root, ids, rows, directory, weights, identity, device):
    directory = directory / "features" / identity
    paths = {item: directory / f"{rows[item]['sha256']}.npy" for item in ids}
    missing = [item for item, path in paths.items() if not path.is_file()]
    if not missing:
        return paths
    encoder = load_encoder(weights, device)
    for start in range(0, len(missing), 4):
        group = missing[start:start + 4]
        images = np.stack([load_tile(root, item)[0] for item in group])
        features = encode(encoder, torch.from_numpy(images).to(device)).cpu().numpy()
        for item, feature in zip(group, features):
            atomic_write(paths[item], lambda stream: np.save(stream, feature, allow_pickle=False))
        if (start + len(group)) % 32 == 0 or start + len(group) == len(missing):
            print(f"Prithvi features: {start + len(group)}/{len(missing)}", flush=True)
    return paths


def inputs(root, ids, paths=None):
    dataset = {}
    for item in ids:
        image, target, wooded = load_tile(root, item)
        if paths:
            image = np.load(paths[item], allow_pickle=False)
            if image.shape != (1024, 14, 14) or not np.isfinite(image).all():
                raise ValueError(f"Invalid Prithvi feature cache: {item}")
        dataset[item] = (image, target, wooded)
    return dataset


def batch(data, ids, device):
    return tuple(torch.from_numpy(np.stack([data[item][i] for item in ids])).to(device)
                 for i in (0, 1))


def evaluate_loss(model, data, ids, device):
    model.eval()
    losses = []
    with torch.inference_mode():
        for start in range(0, len(ids), BATCH):
            group = ids[start:start + BATCH]
            x, y = batch(data, group, device)
            losses.append((float(masked_loss(model(x), y)), len(group)))
    return sum(loss * count for loss, count in losses) / len(ids)


def build_model(name, device):
    return (UNetAdapter() if name == "unet" else PrithviHead()).to(device)


def fit(name, root, split, directory, paths, identity, device, deadline,
        *, model_factory=build_model, learning_rate=None, input_loader=inputs):
    run = directory / name
    last, best = run / "last.pt", run / "best.pt"
    status = run / "status.json"
    if status.is_file():
        previous = read_json(status)
        if previous["identity"] != identity:
            raise ValueError(f"{name}: experiment fingerprint changed")
        if previous["complete"]:
            if previous["best_sha256"] != file_digest(best):
                raise ValueError(f"{name}: selected checkpoint changed")
            return previous
    data = input_loader(root, split["train"] + split["validation"], paths)
    torch.manual_seed(SEED)
    model = model_factory(name, device)
    rate = RATES[name] if learning_rate is None else learning_rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    history, best_loss, best_epoch = [], float("inf"), 0
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"{name}: resume refused for changed experiment")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["gpu_rng"], device)
        history, best_loss, best_epoch = saved["history"], saved["best_loss"], saved["best_epoch"]
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history) + 1, EPOCHS + 1):
        if time.monotonic() >= deadline or (history and epoch - best_epoch > PATIENCE):
            break
        start_time = time.monotonic()
        order = np.random.default_rng(SEED + epoch).permutation(split["train"]).tolist()
        model.train()
        total = 0.0
        for start in range(0, len(order), BATCH):
            group = order[start:start + BATCH]
            x, y = batch(data, group, device)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError(f"{name}: nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(group)
        validation_loss = evaluate_loss(model, data, split["validation"], device)
        if not np.isfinite(validation_loss):
            raise ValueError(f"{name}: nonfinite validation loss")
        row = {"epoch": epoch, "train_loss": total / len(order), "validation_loss": validation_loss,
               "seconds": time.monotonic() - start_time}
        history.append(row)
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            atomic_write(best, lambda stream: torch.save(
                {"identity": identity, "epoch": epoch, "model": model.state_dict()}, stream))
        checkpoint = {"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state(device),
                      "history": history, "best_loss": best_loss, "best_epoch": best_epoch}
        atomic_write(last, lambda stream: torch.save(checkpoint, stream))
        complete = epoch == EPOCHS or epoch - best_epoch >= PATIENCE
        report = {"identity": identity, "complete": complete, "best_epoch": best_epoch,
                  "best_validation_loss": best_loss, "history": history,
                  "peak_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)}
        if complete:
            report["best_sha256"] = file_digest(best)
        write_json(status, report)
        print(f"{name} epoch {epoch:02d}: train={row['train_loss']:.5f} "
              f"val={validation_loss:.5f} best={best_epoch} ({row['seconds']:.1f}s)", flush=True)
        if complete:
            return report
    return read_json(status) if status.is_file() else {"complete": False}


def accumulate(total, counts):
    for key, value in counts.items():
        total[key] += value


def score(name, root, ids, rows, directory, paths, status, device):
    data = inputs(root, ids, paths)
    state = torch.load(directory / name / "best.pt", map_location="cpu", weights_only=True)
    if state["identity"] != status["identity"] or state["epoch"] != status["best_epoch"]:
        raise ValueError(f"{name}: selected checkpoint does not match validation record")
    model = build_model(name, device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    results = {}
    with torch.inference_mode():
        for start in range(0, len(ids), BATCH):
            group = ids[start:start + BATCH]
            x, _ = batch(data, group, device)
            scores = model(x).sigmoid().cpu().numpy()
            for item, probability in zip(group, scores):
                _, target, wooded = data[item]
                district = rows[item]["district"]
                results[item] = {"district": district, "main": confusion(target, probability),
                                 "without_wooded": confusion(np.where(wooded, IGNORE, target), probability),
                                 "wooded_pixels": int(wooded.sum())}
                atomic_write(directory / name / "predictions" / f"{item}.npz",
                             lambda stream: np.savez_compressed(stream, tile_id=item, probability=probability))
    write_json(directory / name / "test-counts.json", results)
    summary = {}
    for variant in ("main", "without_wooded"):
        district_counts = defaultdict(lambda: defaultdict(int))
        pooled = defaultdict(int)
        for row in results.values():
            accumulate(district_counts[row["district"]], row[variant])
            accumulate(pooled, row[variant])
        scores = {district: iou(counts) for district, counts in district_counts.items()}
        available = [value for value in scores.values() if value is not None]
        summary[variant] = {"pooled_iou": iou(pooled), "pooled_counts": dict(pooled),
                            "district_iou": scores, "district_counts": district_counts,
                            "equal_district_iou": float(np.mean(available)) if available else None}
    summary["wooded_pixels"] = sum(row["wooded_pixels"] for row in results.values())
    return summary


def percent(value):
    return f"{100 * value:.2f}%" if value is not None else "—"


def morning_report(directory, manifest, split, statuses, scores, provenance):
    names = {"unet": "U-Net", "prithvi": "Prithvi"}
    district = sorted({manifest["tiles"][item]["district"] for item in split["test"]})
    lines = [
        "# Morning report · Nepal 2022 forest segmentation",
        "",
        f"Generated {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}.",
        "",
        f"Both models trained on the same {len(split['train'])} HLS tiles and selected checkpoints",
        f"on the same {len(split['validation'])} validation tiles. Forest IoU was measured once on",
        f"the same {len(split['test'])} reserved spatial tiles across {len(district)} districts",
        "using the 2022 Nepal NLCMS reference and a fixed probability threshold of 0.5.",
        f"The nearest reserved test tile was {split['audit']['min_train_distance_m'] / 1000:.2f} km from training.",
        "",
        "## Training and test results",
        "",
        "| Model | Epochs | Best epoch | Validation loss | Pooled Forest IoU | Equal-district Forest IoU |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        run, test = statuses[name], scores[name]["main"]
        lines.append(f"| {names[name]} | {len(run['history'])} | {run['best_epoch']} | "
                     f"{run['best_validation_loss']:.4f} | {percent(test['pooled_iou'])} | "
                     f"{percent(test['equal_district_iou'])} |")
    lines.extend(["", "## District results", "", "| District | Test tiles | Forest pixels | U-Net IoU | Prithvi IoU |",
                  "|---|---:|---:|---:|---:|"])
    for key in district:
        counts = scores["unet"]["main"]["district_counts"][key]
        tiles = sum(manifest["tiles"][item]["district"] == key for item in split["test"])
        lines.append(f"| {key.title()} | {tiles} | {counts['tp'] + counts['fn']:,} | "
                     + " | ".join(percent(scores[name]["main"]["district_iou"][key]) for name in MODELS) + " |")
    lines.extend(["", "## Other Wooded Land sensitivity", "",
                  f"Masked {scores['unet']['wooded_pixels']:,} Other Wooded Land pixels in the saved predictions.",
                  "", "| Model | Pooled Forest IoU | Equal-district Forest IoU |",
                  "|---|---:|---:|"])
    for name in MODELS:
        result = scores[name]["without_wooded"]
        lines.append(f"| {names[name]} | {percent(result['pooled_iou'])} | {percent(result['equal_district_iou'])} |")
    gap = []
    for variant in ("main", "without_wooded"):
        p, u = (scores[name][variant]["equal_district_iou"] for name in ("prithvi", "unet"))
        gap.append(None if p is None or u is None else 100 * (p - u))
    if all(value is not None for value in gap):
        lines.extend(["", f"Prithvi minus U-Net equal-district IoU was {gap[0]:+.2f} percentage points "
                      f"before masking and {gap[1]:+.2f} points after masking."])
    lines.extend(["", "## Interpretation", "",
                  "This one-seed 2022 Nepal pilot measures agreement with the NLCMS map on spatially reserved tiles.",
                  "The paired regional-exclusion and Nepal–KP experiments are separate from this pilot.",
                  "",
                  "Runtime, source validation history, model initialization fingerprints, checkpoint hashes,",
                  "and tile-level confusion counts are available in the run directory."])
    write_json(directory / "results.json", {"provenance": provenance, "models": statuses, "scores": scores})
    atomic_write(directory / "MORNING_REPORT.md", lambda stream: stream.write(
        ("\n".join(lines) + "\n").encode("utf-8")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=OUTPUT / "nepal-2022-pilot" / "manifest.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "nepal-2022-training")
    parser.add_argument("--weights", type=Path, default=OUTPUT / "prithvi" / PRITHVI_REVISION)
    parser.add_argument("--hours", type=float, default=8)
    args = parser.parse_args()
    if args.hours <= 0 or not torch.cuda.is_available():
        parser.error("A positive overnight budget and CUDA are required")
    deadline = time.monotonic() + args.hours * 3600
    device = torch.device("cuda", 0)
    manifest, split = checked_manifest(args.manifest)
    root = args.manifest.parent
    encoder = {path.name: file_digest(path) for path in prithvi_files(args.weights)}
    source_files = [Path(__file__), Path(__file__).with_name("models.py"),
                    Path(__file__).with_name("protocol.py"),
                    Path(__file__).resolve().parents[3] / "model/models/unet.py",
                    Path(__file__).resolve().parents[3] / "model/models/se_blocks.py"]
    vgg = Path(torch.hub.get_dir()) / "checkpoints" / "vgg11-8a719046.pth"
    provenance = {"manifest_sha256": file_digest(args.manifest), "seed": SEED, "batch": BATCH,
                  "maximum_epochs": EPOCHS, "patience": PATIENCE, "rates": RATES,
                  "weight_decay": 0.01, "normalization_mean": MEAN, "normalization_std": STD,
                  "encoder": encoder, "vgg_sha256": file_digest(vgg),
                  "code": {path.name: file_digest(path) for path in source_files},
                  "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(device)}
    identity = digest(provenance)
    lock = args.output / "recipe.json"
    if lock.exists() and digest(read_json(lock)) != identity:
        raise ValueError("Frozen experiment changed. Choose a new --output directory.")
    write_json(lock, provenance)
    status = {}
    train_val = split["train"] + split["validation"]
    for name in MODELS:
        paths = (feature_cache(root, train_val, manifest["tiles"], args.output, args.weights,
                               digest(encoder), device) if name == "prithvi" else None)
        status[name] = fit(name, root, split, args.output, paths, identity, device, deadline)
        if not status[name]["complete"]:
            print(f"{name} paused at an epoch boundary. Re-run the command to resume.", flush=True)
            return
        torch.cuda.empty_cache()
    scores = {}
    for name in MODELS:
        paths = (feature_cache(root, split["test"], manifest["tiles"], args.output, args.weights,
                               digest(encoder), device) if name == "prithvi" else None)
        scores[name] = score(name, root, split["test"], manifest["tiles"], args.output, paths, status[name], device)
    morning_report(args.output, manifest, split, status, scores, provenance)
    print(f"Morning report saved to {args.output / 'MORNING_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
