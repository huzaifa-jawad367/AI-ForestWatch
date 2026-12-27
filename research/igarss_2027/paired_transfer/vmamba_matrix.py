"""Complete the seven-fit VMamba matrix using the three verified pilot fits."""

import argparse
from pathlib import Path
import time

import torch

from .archive_matrix import MATRIX, PILOT, check_matrix
from .matrix_report import NAMES, external, percent, points, regional, score_target
from .nepal_pilot import fit
from .protocol import FOLDS, OUTPUT, atomic_write, digest, file_digest, read_json, write_json
from .vmamba_model import ARTIFACTS, WEIGHT_FILE, VMambaFeatures, verify_scan
from .vmamba_pilot import NAME, SETUPS as PILOT_SETUPS, build_head, cache_features, load_features


SETUPS = ("K", *(f"K-{letter}" for letter in FOLDS), "N")
PILOT_DIR = OUTPUT / "vmamba-pilot"
MATRIX_DIR = OUTPUT / "vmamba-matrix"


def verify_recipe(recipe):
    inputs = {
        "weights_sha256": ARTIFACTS / WEIGHT_FILE,
        "upstream_sha256": ARTIFACTS / "vmamba.py",
        "manifest_sha256": MATRIX / "manifest.json",
        "nepal_manifest_sha256": PILOT,
    }
    code_matches = all(file_digest(Path(__file__).with_name(name)) == sha
                       for name, sha in recipe["code"].items())
    if (tuple(recipe["setups"]) != PILOT_SETUPS or not code_matches
            or any(file_digest(path) != recipe[key] for key, path in inputs.items())
            or recipe["torch"] != str(torch.__version__)
            or recipe["gpu"] != torch.cuda.get_device_name(0)):
        raise ValueError("The current inputs or runtime differ from the VMamba pilot recipe")


def report(comparison, regional_scores, transfer_scores):
    names = {**NAMES, NAME: "VMamba-Tiny"}
    lines = [
        "# VMamba-Tiny · seven-fit geographic transfer matrix", "",
        "Seven fits are complete. The pooled KP, KP excluding Group A, and Nepal fits "
        "were reused from the pilot. The four new fits exclude Groups B, C, D, and E.",
        "Each fit used 84 fixed training tiles, seed 42, and source-validation checkpoint selection. "
        "The ImageNet-pretrained VMamba-Tiny encoder stayed frozen with its fixed six-band input "
        "adaptation. Only the 258,305-parameter segmentation head was trained.", "",
        "## Paired KP results", "",
        "| Group | Test tiles | Within KP IoU | Held-out IoU | Drop (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, row in regional_scores.items():
        lines.append(f"| {group.title()} | {row['tiles']} | {percent(row['within'])} | "
                     f"{percent(row['held'])} | {points(row['loss'])} |")
    lines.extend(["", "## Architecture comparison", "",
                  "| Architecture | A held out | B held out | C held out | D held out | E held out | "
                  "Mean held out | Mean drop (pp) | KP local | Nepal → KP | Nepal local | KP → Nepal |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name, rows in comparison["regional"].items():
        targets = comparison["external"][name]
        held = [percent(rows[group]["held"]) for group in (*FOLDS, "mean")]
        transfer = [percent(targets[country]["all"][mode])
                    for country in ("KP", "NP") for mode in ("local", "foreign")]
        lines.append("| " + " | ".join([names[name], *held, points(rows["mean"]["loss"]), *transfer]) + " |")
    masked = transfer_scores["NP"]["no_wooded"]
    lines.extend(["",
                  f"With Other Wooded Land masked, VMamba reached {percent(masked['local'])} "
                  f"on local Nepal and {percent(masked['foreign'])} on KP → Nepal.", "",
                  "IoU is district-macro Forest IoU. The KP mean gives each of the five holdouts equal "
                  "weight. Model comparisons include differences in backbone, initialization, and decoder. "
                  "Cross-country tests also change imagery year, processing, and reference product."])
    atomic_write(MATRIX_DIR / "MATRIX_REPORT.md",
                 lambda stream: stream.write(("\n".join(lines) + "\n").encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=float("inf"))
    args = parser.parse_args()
    if not args.hours > 0 or not torch.cuda.is_available():
        parser.error("A positive time budget and CUDA are required")
    matrix = read_json(MATRIX / "manifest.json")
    nepal = check_matrix(matrix, MATRIX)
    recipe = read_json(PILOT_DIR / "recipe.json")
    verify_recipe(recipe)
    identity = digest(recipe)
    cache = PILOT_DIR / "features" / identity
    domains = {"KP": (MATRIX, matrix["tiles"]), "NP": (PILOT.parent, nepal["tiles"])}
    device = torch.device("cuda", 0)
    verify_scan(device)
    encoder = VMambaFeatures().to(device)
    deadline = time.monotonic() + args.hours * 3600
    statuses = {}
    for setup in SETUPS:
        reused = setup in PILOT_SETUPS
        directory = PILOT_DIR if reused else MATRIX_DIR
        split = matrix["plans"][setup]
        root, tiles = domains["NP" if setup == "N" else "KP"]
        fingerprint = digest({"recipe": identity, "setup": setup})
        run = directory / "fits" / setup
        if reused:
            status = read_json(run / NAME / "status.json")
            if not status["complete"] or status["identity"] != fingerprint:
                raise ValueError(f"{setup}: completed pilot fit did not verify")
            print(f"VMamba {setup}: reusing pilot checkpoint", flush=True)
        else:
            print(f"VMamba {setup}: {len(split['train'])} train and "
                  f"{len(split['validation'])} validation tiles", flush=True)
            paths = cache_features(encoder, device, root, tiles,
                                   split["train"] + split["validation"], cache)
            status = fit(NAME, root, split, run, paths, fingerprint, device, deadline,
                         model_factory=build_head, learning_rate=recipe["rate"], input_loader=load_features)
        statuses[setup] = {**status, "reused_from_pilot": reused}
        write_json(MATRIX_DIR / "status.json", statuses)
        if not status["complete"]:
            print(f"Paused at {setup}, resume with the same command.", flush=True)
            return

    scored = {}
    for setup, status in statuses.items():
        directory = PILOT_DIR if status["reused_from_pilot"] else MATRIX_DIR
        path = directory / "fits" / setup / NAME / "best.pt"
        sha = file_digest(path)
        if sha != status["best_sha256"]:
            raise ValueError(f"{setup}: selected checkpoint hash did not verify")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["identity"] != status["identity"] or checkpoint["epoch"] != status["best_epoch"]:
            raise ValueError(f"{setup}: validation selection does not match checkpoint")
        model = build_head(NAME, device)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        targets = (("KP", "K"), ("NP", "N")) if setup in ("K", "N") else (("KP", setup),)
        for country, target in targets:
            ids = matrix["plans"][target]["test"]
            root, tiles = domains[country]
            paths = cache_features(encoder, device, root, tiles, ids, cache)
            binding = digest({"checkpoint": sha, "tiles": {t: tiles[t]["sha256"] for t in ids}})
            scored[setup, country] = score_target(
                model, load_features(root, ids, paths), ids, tiles,
                directory / "evaluation" / setup / country, binding, device)
            print(f"VMamba {setup} on {country}: {len(ids)} fixed test tiles", flush=True)
    regional_scores = regional({NAME: scored})[NAME]
    transfer_scores = external({NAME: scored})[NAME]
    comparison = read_json(MATRIX / "matrix-results.json")
    comparison["regional"][NAME] = regional_scores
    comparison["external"][NAME] = transfer_scores
    write_json(MATRIX_DIR / "results.json", {
        "pilot_recipe_sha256": file_digest(PILOT_DIR / "recipe.json"), "fits": statuses,
        "regional": comparison["regional"], "external": comparison["external"],
    })
    report(comparison, regional_scores, transfer_scores)
    print(f"Report saved to {MATRIX_DIR / 'MATRIX_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
