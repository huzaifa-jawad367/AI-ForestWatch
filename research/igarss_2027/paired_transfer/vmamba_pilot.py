"""Fit and evaluate VMamba-Tiny on the three frozen pilot setups."""

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from .archive_matrix import MATRIX, PILOT, check_matrix
from .matrix_report import NAMES, paired, percent, points, score_target
from .nepal_pilot import BATCH, EPOCHS, PATIENCE, fit, load_tile
from .protocol import MEAN, OUTPUT, SEED, SIZE, STD, atomic_write, digest, file_digest, read_json, write_json
from .vmamba_model import (ARTIFACTS, FEATURE_CHANNELS, FEATURE_SIZE, REVISION, WEIGHT_FILE,
                           VMambaFeatures, VMambaHead, verify_scan)


SETUPS = ("K", "K-A", "N")
RATE = 0.001
CACHE_BATCH = 4
NAME = "vmamba"


def load_features(root, ids, paths):
    result = {}
    for item in ids:
        _, labels, wooded = load_tile(root, item)
        features = np.load(paths[item], allow_pickle=False)
        if features.shape != (FEATURE_CHANNELS, FEATURE_SIZE, FEATURE_SIZE) or not np.isfinite(features).all():
            raise ValueError(f"Invalid VMamba features on {item}")
        result[item] = features, labels, wooded
    return result


def cache_features(encoder, device, root, tiles, ids, directory):
    paths = {item: directory / f"{tiles[item]['sha256']}.npy" for item in ids}
    missing = [item for item, path in paths.items() if not path.exists()]
    for i in range(0, len(missing), CACHE_BATCH):
        group = missing[i:i + CACHE_BATCH]
        data = np.stack([load_tile(root, item)[0] for item in group])
        array = encoder(torch.from_numpy(data).to(device)).cpu().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"VMamba returned nonfinite features on {group}")
        for item, feature in zip(group, array):
            atomic_write(paths[item], lambda stream: np.save(stream, feature, allow_pickle=False))
        if (i + len(group)) % 32 == 0 or i + len(group) == len(missing):
            print(f"VMamba features {i + len(group)}/{len(missing)}", flush=True)
    return paths


def build_head(name, device):
    return VMambaHead().to(device)


def forest_rates(rows):
    district = defaultdict(lambda: [0, 0, 0])
    for row in rows.values():
        for index, key in enumerate(("tp", "fp", "fn")):
            district[row["district"]][index] += row["all"][key]
    precision = [tp / (tp + fp) for tp, fp, _ in district.values() if tp + fp]
    recall = [tp / (tp + fn) for tp, _, fn in district.values() if tp + fn]
    return {"precision": mean(precision) if precision else None,
            "recall": mean(recall) if recall else None}


def evaluate(encoder, device, matrix, domains, storage, cache, stages):
    test_ids = {region: matrix["plans"][split]["test"] for region, split in (("KP", "K"), ("NP", "N"))}
    scored = {}
    for setup in SETUPS:
        status = stages[setup]
        best = storage / "fits" / setup / NAME / "best.pt"
        sha = file_digest(best)
        if not status["complete"] or status["best_sha256"] != sha:
            raise ValueError(f"{setup}: selected checkpoint did not verify")
        checkpoint = torch.load(best, map_location="cpu", weights_only=True)
        if checkpoint["identity"] != status["identity"] or checkpoint["epoch"] != status["best_epoch"]:
            raise ValueError(f"{setup}: validation selection does not match checkpoint")
        model = build_head(NAME, device)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        targets = {"KP": matrix["plans"][setup]["test"]} if setup == "K-A" else test_ids
        for target, ids in targets.items():
            root, tiles = domains[target]
            paths = cache_features(encoder, device, root, tiles, ids, cache)
            values = load_features(root, ids, paths)
            binding = digest({"checkpoint": sha, "tiles": {t: tiles[t]["sha256"] for t in ids}})
            scored[setup, target] = score_target(
                model, values, ids, tiles, storage / "evaluation" / setup / target, binding, device)
            print(f"VMamba {setup} on {target}: {len(ids)} fixed test tiles", flush=True)
    group = scored["K-A", "KP"]
    within, held = paired({tile: scored["K", "KP"][tile] for tile in group}, group)
    kp_local, nepal_to_kp = paired(scored["K", "KP"], scored["N", "KP"])
    nepal_local, kp_to_nepal = paired(scored["N", "NP"], scored["K", "NP"])
    masked_local, masked_foreign = paired(scored["N", "NP"], scored["K", "NP"], "no_wooded")
    return {"within": within, "held": held, "drop": within - held, "kp_local": kp_local,
            "nepal_to_kp": nepal_to_kp, "nepal_local": nepal_local, "kp_to_nepal": kp_to_nepal,
            "nepal_local_masked": masked_local, "kp_to_nepal_masked": masked_foreign,
            "forest_rates": {label: forest_rates(scored[key]) for label, key in
                             (("Group A, held out", ("K-A", "KP")), ("Nepal to KP", ("N", "KP")),
                              ("KP to Nepal", ("K", "NP")), ("Nepal local", ("N", "NP")))}}


def report(storage, result, recipe, statuses, parameters):
    previous = read_json(MATRIX / "matrix-results.json")
    rows = []
    for model, values in previous["regional"].items():
        group = values["A"]
        transfer = previous["external"][model]
        rows.append((NAMES[model], group["within"], group["held"], group["loss"],
                     transfer["KP"]["all"]["foreign"], transfer["NP"]["all"]["foreign"]))
    rows.append(("VMamba-Tiny", result["within"], result["held"], result["drop"],
                 result["nepal_to_kp"], result["kp_to_nepal"]))
    lines = [
        "# VMamba-Tiny geographic-transfer pilot", "",
        f"Completed {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}.", "",
        "Three fits completed: pooled KP, KP excluding Group A, and Nepal. Each used 84 fixed "
        "training tiles, seed 42, and source-validation checkpoint selection.", "",
        f"The six-band system used {parameters['encoder']:,} frozen encoder parameters and "
        f"{parameters['trainable']:,} trainable head parameters. The encoder used the official "
        "ImageNet VMamba-Tiny s2l5 weights with a fixed six-band stem adaptation.", "",
        "| Architecture | A within IoU | A held-out IoU | A drop (pp) | Nepal→KP IoU | KP→Nepal IoU |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, within, held, drop, to_kp, to_np in rows:
        lines.append(f"| {name} | {percent(within)} | {percent(held)} | {points(drop)} | "
                     f"{percent(to_kp)} | {percent(to_np)} |")
    lines.extend(["", f"VMamba local IoU was {percent(result['kp_local'])} on KP and "
                  f"{percent(result['nepal_local'])} on Nepal. On Nepal with Other Wooded Land masked, "
                  f"it was {percent(result['nepal_local_masked'])} with Nepal training and "
                  f"{percent(result['kp_to_nepal_masked'])} with KP training.", "",
                  "| VMamba target | Forest precision | Forest recall |", "|---|---:|---:|"])
    for label, rate in result["forest_rates"].items():
        values = [percent(rate[k]) if rate[k] is not None else "—" for k in ("precision", "recall")]
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines.extend(["",
                  "Group A is the only regional exclusion in this pilot. The comparison changes "
                  "backbone, initialization and decoder, so differences are system-level results. "
                  "Cross-country tests also change year, imagery processing and reference product."])
    write_json(storage / "results.json", {"metrics": result, "recipe": recipe,
                                        "fits": statuses, "parameters": parameters})
    atomic_write(storage / "PILOT_REPORT.md", lambda stream: stream.write(("\n".join(lines) + "\n").encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "vmamba-pilot")
    parser.add_argument("--hours", type=float, default=8)
    args = parser.parse_args()
    if args.hours <= 0 or not torch.cuda.is_available():
        parser.error("A positive time budget and CUDA are required")
    storage = args.output
    matrix = read_json(MATRIX / "manifest.json")
    nepal = check_matrix(matrix, MATRIX)
    domains = {"KP": (MATRIX, matrix["tiles"]), "NP": (PILOT.parent, nepal["tiles"])}
    recipe = {
        "setups": list(SETUPS), "weights_revision": REVISION,
        "weights_sha256": file_digest(ARTIFACTS / WEIGHT_FILE),
        "upstream_sha256": file_digest(ARTIFACTS / "vmamba.py"),
        "manifest_sha256": file_digest(MATRIX / "manifest.json"),
        "nepal_manifest_sha256": file_digest(PILOT),
        "seed": SEED, "tile_size": SIZE, "batch": BATCH, "rate": RATE, "weight_decay": 0.01,
        "max_epochs": EPOCHS, "patience": PATIENCE, "input_mean": MEAN, "input_std": STD,
        "initialization": "ImageNet VMamba-Tiny (s2l5), fixed BGR plus averaged infrared kernels",
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "code": {name: file_digest(Path(__file__).with_name(name)) for name in
                 ("vmamba_pilot.py", "vmamba_model.py", "nepal_pilot.py", "models.py", "protocol.py")},
    }
    identity = digest(recipe)
    existing = storage / "recipe.json"
    if existing.is_file() and digest(read_json(existing)) != identity:
        raise ValueError("The existing VMamba experiment is bound to a different recipe")
    write_json(existing, recipe)
    cache = storage / "features" / identity
    device = torch.device("cuda", 0)
    verify_scan(device)
    encoder = VMambaFeatures().to(device)
    parameters = {"encoder": sum(p.numel() for p in encoder.parameters()),
                  "trainable": sum(p.numel() for p in VMambaHead().parameters())}
    print("Verified state-space scan. Parameters:", parameters, flush=True)
    stages = {}
    deadline = time.monotonic() + args.hours * 3600
    for setup in SETUPS:
        split = matrix["plans"][setup]
        root, tiles = domains["NP" if setup == "N" else "KP"]
        print(f"VMamba {setup}: preparing {len(split['train'])} train and "
              f"{len(split['validation'])} validation tiles", flush=True)
        training = split["train"] + split["validation"]
        paths = cache_features(encoder, device, root, tiles, training, cache)
        status = fit(NAME, root, split, storage / "fits" / setup, paths,
                     digest({"recipe": identity, "setup": setup}), device, deadline,
                     model_factory=build_head, learning_rate=RATE, input_loader=load_features)
        stages[setup] = status
        write_json(storage / "status.json", {"fits": stages, "parameters": parameters})
        if not status["complete"]:
            print(f"Paused at {setup}, resume using the same output path.", flush=True)
            return
        torch.cuda.empty_cache()
    metrics = evaluate(encoder, device, matrix, domains, storage, cache, stages)
    report(storage, metrics, recipe, stages, parameters)
    print(f"Report saved to {storage / 'PILOT_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
