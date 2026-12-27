"""Score the frozen matrix checkpoints and write the paired morning report."""

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .architecture_extensions import EXTENSION_MODELS, build_extension
from .archive_matrix import MATRIX, PILOT, PILOT_RUN, check_matrix, verify_pilot
from .nepal_pilot import BATCH, batch, build_model, feature_cache, inputs
from .models import prithvi_files
from .protocol import (FOLDS, IGNORE, MODELS, OUTPUT, PRITHVI_REVISION, atomic_write,
                       confusion, digest, file_digest, iou, read_json, write_json)


NAMES = {"unet": "U-Net", "prithvi": "Prithvi", "unet-se": "U-Net+SE",
         "unet-mff-se": "U-Net+MFF+SE", "segformer": "SegFormer B3"}
DONE = ("complete", "reused")
COUNTS = ("tn", "fp", "fn", "tp")


def score_target(model, data, ids, tiles, directory, binding, device):
    index = directory / "counts.json"
    if index.is_file():
        existing = read_json(index)
        if existing["binding"] == binding and set(existing["tiles"]) == set(ids):
            return existing["tiles"]
    values = {}
    with torch.inference_mode():
        for start in range(0, len(ids), BATCH):
            group = ids[start:start + BATCH]
            image, _ = batch(data, group, device)
            predictions = model(image).sigmoid().cpu().numpy()
            for item, probability in zip(group, predictions):
                _, reference, wooded = data[item]
                values[item] = {
                    "district": tiles[item]["district"], "region": tiles[item]["region"],
                    "all": confusion(reference, probability),
                    "no_wooded": confusion(np.where(wooded, IGNORE, reference), probability),
                    "wooded_pixels": int(wooded.sum()),
                }
                path = directory / "predictions" / f"{item}.npz"
                atomic_write(path, lambda handle: np.savez_compressed(handle, tile_id=item,
                                                                         probability=probability))
    write_json(index, {"binding": binding, "tiles": values})
    return values


def evaluated_jobs(directory, matrix, nepal, status):
    device = torch.device("cuda", 0)
    weights = OUTPUT / "prithvi" / PRITHVI_REVISION
    encoder_key = digest({path.name: file_digest(path) for path in prithvi_files(weights)})
    domains = {"KP": (directory, matrix["tiles"]), "NP": (PILOT.parent, nepal["tiles"])}
    results = defaultdict(dict)
    for job in status["jobs"]:
        key, name = job["setup"], job["model"]
        if job["status"] not in DONE:
            continue
        if job["status"] == "reused":
            selected = verify_pilot(matrix, name)
            run = PILOT_RUN / name
        else:
            run = directory / "fits" / key / name
            selected = read_json(run / "status.json")
        checkpoint = run / "best.pt"
        checkpoint_hash = file_digest(checkpoint)
        if not selected["complete"] or selected["best_sha256"] != checkpoint_hash:
            raise ValueError(f"{key}/{name}: checkpoint failed validation")
        target_ids = {"NP" if key == "N" else "KP": matrix["plans"][key]["test"]}
        if key == "K":
            target_ids["NP"] = matrix["plans"]["N"]["test"]
        if key == "N":
            target_ids["KP"] = matrix["plans"]["K"]["test"]
        model = (build_model(name, device) if name in MODELS else build_extension(name, device))
        weights_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (weights_dict["identity"] != selected["identity"]
                or weights_dict["epoch"] != selected["best_epoch"]):
            raise ValueError(f"{key}/{name}: checkpoint and validation selection differ")
        model.load_state_dict(weights_dict["model"], strict=True)
        model.eval()
        for country, ids in target_ids.items():
            root, tiles = domains[country]
            cache = (feature_cache(root, ids, tiles, directory, weights, encoder_key, device)
                     if name == "prithvi" else None)
            data = inputs(root, ids, cache)
            binding = digest({"checkpoint": checkpoint_hash, "tiles": {t: tiles[t]["sha256"] for t in ids}})
            results[name][key, country] = score_target(
                model, data, ids, tiles, directory / "evaluation" / key / name / country, binding, device)
            print(f"Scored {key}/{name} on {country}: {len(ids)} fixed test tiles", flush=True)
        del model
        torch.cuda.empty_cache()
    return results


def district_iou(rows, variant):
    grouped = defaultdict(lambda: dict.fromkeys(COUNTS, 0))
    for row in rows.values():
        counts = grouped[row["district"]]
        for key in COUNTS:
            counts[key] += row[variant][key]
    return {name: score for name, counts in grouped.items() if (score := iou(counts)) is not None}


def paired(rows_a, rows_b, variant="all"):
    if rows_a.keys() != rows_b.keys():
        raise ValueError("Paired results have different test tile membership")
    a, b = district_iou(rows_a, variant), district_iou(rows_b, variant)
    districts = sorted(a.keys() & b.keys())
    if not districts:
        raise ValueError("Paired result has no districts with defined Forest IoU")
    return tuple(float(np.mean([scores[d] for d in districts])) for scores in (a, b))


def regional(results):
    output = {}
    for model, scores in results.items():
        if any((key, "KP") not in scores for key in ("K", *(f"K-{letter}" for letter in FOLDS))):
            continue
        by_region = {}
        for letter in FOLDS:
            unseen = scores[f"K-{letter}", "KP"]
            within = {key: row for key, row in scores["K", "KP"].items() if row["region"] == letter}
            local, held = paired(within, unseen)
            by_region[letter] = {"within": local, "held": held, "loss": local - held, "tiles": len(unseen)}
        by_region["mean"] = {key: float(np.mean([row[key] for row in by_region.values()]))
                             for key in ("within", "held", "loss")}
        by_region["mean"]["tiles"] = sum(by_region[letter]["tiles"] for letter in FOLDS)
        output[model] = by_region
    return output


def external(results):
    output = {}
    for model, scores in results.items():
        keys = {(run, country) for run in ("K", "N") for country in ("KP", "NP")}
        if not keys <= scores.keys():
            continue
        output[model] = {}
        for country, local, away in (("KP", "K", "N"), ("NP", "N", "K")):
            variants = ["all", "no_wooded"] if country == "NP" else ["all"]
            output[model][country] = {}
            for variant in variants:
                local_score, away_score = paired(scores[local, country], scores[away, country], variant)
                output[model][country][variant] = {"local": local_score, "foreign": away_score}
    return output


def percent(value):
    return f"{value:.2%}"


def points(value):
    return f"{100 * value:+.2f}"


def report(directory, status, regions, transfers):
    primary = [job for job in status["jobs"] if job["model"] in MODELS]
    additions = [job for job in status["jobs"] if job["model"] in EXTENSION_MODELS]
    lines = ["# Morning report · KP 2015 and Nepal 2022", "",
             f"Generated {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}.", "",
             f"**Primary matrix:** {sum(job['status'] in DONE for job in primary)}/14 complete, including "
             f"{sum(job['status'] == 'reused' for job in primary)} reused Nepal fits.",
             f"**Architecture extension:** {sum(job['status'] in DONE for job in additions)}/21 complete.", "",
             "The queue used 84 training tiles per fit, seed 42, source-validation checkpoint selection, "
             "and a fixed 0.5 Forest threshold. KP uses archived 2015 top-of-atmosphere imagery and "
             "filename-district holdouts. Nepal uses 2022 HLS and NLCMS labels on spatially reserved blocks. "
             "The KP tile locations cannot confirm the proposed spatial buffers.", "",
             "## Five KP regional exclusions", ""]
    if set(MODELS) <= regions.keys():
        lines.extend(["| Group | Test tiles | U-Net within | U-Net held | Prithvi within | Prithvi held | Prithvi transfer advantage (pp) | Prithvi held-out advantage (pp) |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for label in (*FOLDS, "mean"):
            unet, prithvi = (regions[name][label] for name in MODELS)
            values = [unet["within"], unet["held"], prithvi["within"], prithvi["held"]]
            lines.append(f"| {label} | {unet['tiles']} | "
                         + " | ".join(map(percent, values))
                         + f" | {points(unet['loss'] - prithvi['loss'])} "
                           f"| {points(prithvi['held'] - unet['held'])} |")
        u, p = (regions[name]["mean"] for name in MODELS)
        a, b = u["loss"] - p["loss"], p["held"] - u["held"]
        transfer_advantage = [regions["unet"][letter]["loss"] - regions["prithvi"][letter]["loss"]
                              for letter in FOLDS]
        held_advantage = [regions["prithvi"][letter]["held"] - regions["unet"][letter]["held"]
                          for letter in FOLDS]
        lines.extend(["", f"Prithvi lost {abs(a) * 100:.2f} points {'less' if a >= 0 else 'more'} on average "
                      f"and had {abs(b) * 100:.2f} points {'higher' if b >= 0 else 'lower'} held-out IoU. "
                      f"The two-part Prithvi hypothesis {'is supported in this pilot' if a > 0 and b > 0 else 'is not supported in this pilot'}.",
                      f"Prithvi had a smaller drop in {sum(x > 0 for x in transfer_advantage)}/5 regions "
                      f"and higher held-out IoU in {sum(x > 0 for x in held_advantage)}/5. "
                      f"The transfer advantage ranged from {points(min(transfer_advantage))} to "
                      f"{points(max(transfer_advantage))} points."])
    else:
        lines.append("The complete U-Net–Prithvi regional comparison is pending.")
    if regions:
        lines.extend(["", "## Regional summary by architecture", "",
                      "| Architecture | Within IoU | Held-out IoU | Drop (pp) |",
                      "|---|---:|---:|---:|"])
        for model in (*MODELS, *EXTENSION_MODELS):
            if model in regions:
                row = regions[model]["mean"]
                lines.append(f"| {NAMES[model]} | {percent(row['within'])} | {percent(row['held'])} | {points(row['loss'])} |")
    if transfers:
        lines.extend(["", "## Bidirectional transfer on fixed target tiles", "",
                      "| Architecture | KP local | Nepal→KP | Nepal local | KP→Nepal |",
                      "|---|---:|---:|---:|---:|"])
        for model in (*MODELS, *EXTENSION_MODELS):
            if model in transfers:
                values = [transfers[model][c]["all"][mode] for c in ("KP", "NP") for mode in ("local", "foreign")]
                lines.append(f"| {NAMES[model]} | " + " | ".join(map(percent, values)) + " |")
        lines.extend(["", "Cross-country transfer combines changes in geography, year, imagery processing, "
                      "and reference map. The numbers describe agreement with the target reference."])
    if set(MODELS) <= transfers.keys():
        lines.extend(["", "## Nepal label sensitivity", "",
                      "Removing Other Wooded Land changes the Prithvi minus U-Net margin as follows.", "",
                      "| Training source | All valid pixels (pp) | Other Wooded Land masked (pp) |",
                      "|---|---:|---:|"])
        for mode, label in (("local", "Nepal"), ("foreign", "KP")):
            p, u = (transfers[name]["NP"] for name in ("prithvi", "unet"))
            lines.append(f"| {label} | {points(p['all'][mode] - u['all'][mode])} "
                         f"| {points(p['no_wooded'][mode] - u['no_wooded'][mode])} |")
    lines.extend(["", "## Run counts", "", "| Model | Completed or reused | Total epochs | Epoch time (min) |",
                  "|---|---:|---:|---:|"])
    for model in (*MODELS, *EXTENSION_MODELS):
        done = [job for job in status["jobs"] if job["model"] == model and job["status"] in DONE]
        histories = []
        for job in done:
            root = PILOT_RUN if job["status"] == "reused" else directory / "fits" / job["setup"]
            histories.extend(read_json(root / model / "status.json")["history"])
        lines.append(f"| {NAMES[model]} | {len(done)}/7 | {len(histories)} | "
                     f"{sum(item['seconds'] for item in histories) / 60:.1f} |")
    failures = [job for job in status["jobs"] if job["status"] not in DONE]
    if failures:
        lines.extend(["", "Incomplete fits: " + ", ".join(
            f"{NAMES[job['model']]} {job['setup']} ({job['status']})" for job in failures) + "."])
    write_json(directory / "matrix-results.json", {"status": status, "regional": regions, "external": transfers})
    atomic_write(directory / "MORNING_REPORT.md", lambda f: f.write(("\n".join(lines) + "\n").encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MATRIX)
    args = parser.parse_args()
    status = read_json(args.output / "queue-status.json")
    if status["state"] not in ("finished", "finished_with_errors", "paused"):
        raise ValueError("Wait for the serial training queue to release the GPU")
    matrix = read_json(args.output / "manifest.json")
    nepal = check_matrix(matrix, args.output)
    results = evaluated_jobs(args.output, matrix, nepal, status)
    report(args.output, status, regional(results), external(results))
    print(f"Report saved to {args.output / 'MORNING_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
