"""Fine-tune the full VMamba network on all eligible AI-ForestWatch training tiles."""

from pathlib import Path

import torch

from .archive_matrix import MATRIX, PILOT, check_matrix
from .matrix_report import paired, percent, points, score_target
from .nepal_pilot import BATCH, EPOCHS, PATIENCE, fit, inputs
from .protocol import OUTPUT, SEED, atomic_write, digest, file_digest, read_json, write_json
from .vmamba_finetune import DIRECTORY as PILOT_FINETUNE, NAME as PILOT_NAME, RATE, build_model
from .vmamba_matrix import PILOT_DIR, verify_recipe
from .vmamba_model import verify_scan


DESTINATION = OUTPUT / "vmamba-full-archive"
NAME = "vmamba-full-archive"


def main():
    device = torch.device("cuda", 0)
    matrix = read_json(MATRIX / "manifest.json")
    nepal = check_matrix(matrix, MATRIX)
    original = matrix["plans"]["K"]
    tiles = matrix["tiles"]
    train = sorted(tile for tile, row in tiles.items() if row["split"] == "train")
    if not set(original["train"]) <= set(train) or set(train) & set(original["validation"] + original["test"]):
        raise ValueError("The full archive pool does not preserve the frozen splits")
    split = {**original, "train": train}
    pilot_recipe = read_json(PILOT_DIR / "recipe.json")
    verify_recipe(pilot_recipe)
    previous = PILOT_FINETUNE / "fits" / PILOT_NAME / "best.pt"
    baseline = read_json(PILOT_FINETUNE / "results.json")
    previous_sha = file_digest(previous)
    if not baseline["status"]["complete"] or previous_sha != baseline["status"]["best_sha256"]:
        raise ValueError("The original end-to-end baseline did not verify")
    recipe = {"split": split, "pilot_recipe": pilot_recipe, "baseline_sha256": previous_sha,
              "learning_rate": RATE, "trainable": "encoder and decoder", "seed": SEED,
              "batch": BATCH, "max_epochs": EPOCHS, "patience": PATIENCE,
              "code": {name: file_digest(Path(__file__).with_name(name))
                       for name in ("vmamba_full_archive.py", "vmamba_finetune.py", "matrix_report.py")}}
    identity = digest(recipe)
    recipe_path = DESTINATION / "recipe.json"
    if recipe_path.exists() and digest(read_json(recipe_path)) != identity:
        raise ValueError("The full archive run is bound to a different recipe")
    write_json(recipe_path, recipe)
    verify_scan(device)
    print(f"VMamba end-to-end: {len(train)} train, {len(split['validation'])} validation, "
          f"{len(split['test'])} KP test tiles", flush=True)
    status = fit(NAME, MATRIX, split, DESTINATION / "fits", None, identity, device,
                 float("inf"), model_factory=build_model, learning_rate=RATE)
    path = DESTINATION / "fits" / NAME / "best.pt"
    sha = file_digest(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (not status["complete"] or sha != status["best_sha256"]
            or checkpoint["identity"] != identity or checkpoint["epoch"] != status["best_epoch"]):
        raise ValueError("The selected full archive checkpoint did not verify")
    model = build_model(NAME, device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if torch.equal(model[0].stem[0].weight.detach().cpu(), checkpoint["model"]["0.stem.0.weight"]):
        raise ValueError("The fine-tuned encoder stem matches initialization")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    results = {}
    for country, root, rows, ids in (
            ("KP", MATRIX, tiles, split["test"]),
            ("NP", PILOT.parent, nepal["tiles"], matrix["plans"]["N"]["test"])):
        hashes = {tile: rows[tile]["sha256"] for tile in ids}
        prior = read_json(PILOT_FINETUNE / "evaluation" / country / "counts.json")
        if prior["binding"] != digest({"checkpoint": previous_sha, "tiles": hashes}):
            raise ValueError(f"{country}: the 84-tile baseline is bound to a different cohort")
        current = score_target(model, inputs(root, ids), ids, rows, DESTINATION / "evaluation" / country,
                               digest({"checkpoint": sha, "tiles": hashes}), device)
        initial, full = paired(prior["tiles"], current)
        results[country] = {"test_tiles": len(ids), "original_iou": initial,
                            "full_iou": full, "delta": full - initial}
        print(f"{country}: {percent(initial)} with 84 tiles, {percent(full)} with {len(train)} tiles", flush=True)
    write_json(DESTINATION / "results.json", {"status": status, "targets": results,
                                              "trainable_parameters": trainable, "recipe_sha256": identity})
    lines = ["# End-to-end VMamba-Tiny on the full AI-ForestWatch archive split", "",
             f"Trained {trainable:,} encoder and head parameters using all {len(train)} eligible KP training "
             f"tiles across {len({tiles[tile]['district'] for tile in train})} districts. The original "
             f"{len(split['validation'])} validation tiles selected epoch {status['best_epoch']} "
             f"of {len(status['history'])}. The seed, ImageNet initialization, learning rate, and "
             "batch size match the original 84-tile end-to-end run.", "",
             "| Fixed test target | Tiles | 84-tile training | Full archive training | Change (pp) |",
             "|---|---:|---:|---:|---:|"]
    for country, row in results.items():
        lines.append(f"| {country} | {row['test_tiles']} | {percent(row['original_iou'])} | "
                     f"{percent(row['full_iou'])} | {points(row['delta'])} |")
    lines.extend(["", "District-macro Forest IoU at threshold 0.5. All training tiles are from 2015 KP. "
                  "The archive uses audited tile assignments and lacks verified georeferenced footprints."])
    atomic_write(DESTINATION / "FINETUNE_REPORT.md",
                 lambda stream: stream.write(("\n".join(lines) + "\n").encode("utf-8")))


if __name__ == "__main__":
    main()
