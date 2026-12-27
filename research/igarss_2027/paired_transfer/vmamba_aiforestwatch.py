"""End-to-end VMamba on the original 17-district AI-ForestWatch archive."""

import csv
from pathlib import Path
import pickle

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .archive_matrix import LEDGER, PICKLES
from .matrix_report import district_iou, percent, score_target
from .nepal_pilot import BATCH, EPOCHS, PATIENCE, fit
from .protocol import IGNORE, MEAN, OUTPUT, SEED, STD, atomic_write, digest, file_digest, read_json, write_json
from .vmamba_finetune import RATE, TrainableFeatures
from .vmamba_matrix import PILOT_DIR, verify_recipe
from .vmamba_model import VMambaHead, verify_scan


DESTINATION = OUTPUT / "vmamba-aiforestwatch-complete"
NAME = "vmamba-aiforestwatch-complete"
ARCHIVE_SIZE = 256
ROLES = {"train": "train", "val": "validation", "test": "test"}


class FullTileVMamba(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.encoder = TrainableFeatures().requires_grad_(True)
        self.head = VMambaHead()

    def forward(self, image):
        logits = self.head.conv(self.encoder(image))
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


def archive_inputs(root, ids, rows):
    result = {}
    mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(STD, dtype=np.float32)[:, None, None]
    for item in ids:
        path = root / item
        if file_digest(path) != rows[item]["sha256"]:
            raise ValueError(f"{item}: source differs from the audited archive")
        with path.open("rb") as stream:
            raster, source = pickle.load(stream, encoding="latin1")
        if (raster.shape != (ARCHIVE_SIZE, ARCHIVE_SIZE, 11) or source.shape != raster.shape[:2]
                or not np.isin(source, (0, 1, 2)).all()):
            raise ValueError(f"{item}: unexpected native image or mask")
        bands = np.moveaxis(raster[:, :, 1:7], -1, 0)
        valid = np.isfinite(bands).all(axis=0) & np.any(bands != 0, axis=0)
        if not ((source != 0) & valid).any() or np.any(np.abs(bands[:, valid]) > 2):
            raise ValueError(f"{item}: invalid optical scale or no scored pixels")
        image = np.where(valid, (bands * 10_000 - mean) / std, 0).astype(np.float32)
        target = np.full(source.shape, IGNORE, dtype=np.uint8)
        target[valid & (source == 1)] = 0
        target[valid & (source == 2)] = 1
        result[item] = image, target, np.zeros_like(valid)
    return result


def main():
    device = torch.device("cuda", 0)
    with LEDGER.open(encoding="utf-8", newline="") as stream:
        audited = list(csv.DictReader(stream))
    rows = {row["source"]: {**row, "region": None} for row in audited}
    split = {role: sorted(item for item, row in rows.items() if row["temp_split_seed42_leakfree"] == key)
             for key, role in ROLES.items()}
    if len(audited) != len(rows) or sum(map(len, split.values())) != len(rows):
        raise ValueError("The audited source split has duplicate or unassigned tiles")
    pilot = read_json(PILOT_DIR / "recipe.json")
    verify_recipe(pilot)
    recipe = {"ledger": file_digest(LEDGER), "pilot": pilot, "full_tile_size": ARCHIVE_SIZE,
              "regularization": {"learning_rate": RATE, "weight_decay": 0.01},
              "batch": BATCH, "epochs": EPOCHS, "patience": PATIENCE, "seed": SEED,
              "runner": file_digest(Path(__file__)), "encoder_adapter": file_digest(
                  Path(__file__).with_name("vmamba_finetune.py")), "split": split}
    identity = digest(recipe)
    path = DESTINATION / "recipe.json"
    if path.exists() and digest(read_json(path)) != identity:
        raise ValueError("The complete archive run is bound to a different recipe")
    write_json(path, recipe)
    verify_scan(device)
    print(f"Original AI-ForestWatch archive: {len(split['train'])} train, {len(split['validation'])} "
          f"validation, {len(split['test'])} test, {len({r['district'] for r in rows.values()})} districts",
          flush=True)
    status = fit(NAME, PICKLES, split, DESTINATION / "fits", rows, identity, device, float("inf"),
                 model_factory=lambda name, gpu: FullTileVMamba().to(gpu),
                 learning_rate=RATE, input_loader=archive_inputs)
    best = DESTINATION / "fits" / NAME / "best.pt"
    sha = file_digest(best)
    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    if (not status["complete"] or sha != status["best_sha256"]
            or checkpoint["identity"] != identity or checkpoint["epoch"] != status["best_epoch"]):
        raise ValueError("The selected archive checkpoint did not verify")
    model = FullTileVMamba().to(device)
    if torch.equal(model.encoder.stem[0].weight.detach().cpu(), checkpoint["model"]["encoder.stem.0.weight"]):
        raise ValueError("The encoder stem matches initialization")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    ids = split["test"]
    scored = score_target(model, archive_inputs(PICKLES, ids, rows), ids, rows, DESTINATION / "evaluation",
                          digest({"checkpoint": sha, "tiles": {tile: rows[tile]["sha256"] for tile in ids}}), device)
    ious = district_iou(scored, "all")
    macro = float(np.mean(list(ious.values())))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    write_json(DESTINATION / "results.json", {"district_macro_forest_iou": macro, "district_iou": ious,
                                              "trainable_parameters": trainable, "status": status})
    lines = ["# End-to-end VMamba-Tiny · complete AI-ForestWatch archive", "",
             f"District-macro Forest IoU: **{percent(macro)}** on {len(ids)} original test tiles.", "",
             f"All {trainable:,} parameters trained using {len(split['train'])} source training tiles. "
             f"The {len(split['validation'])} validation tiles selected epoch {status['best_epoch']} "
             f"of {len(status['history'])}. Training used six optical bands at native 256 × 256 size, "
             "the original audited split, masked BCE plus Dice, AdamW at 0.0001, and seed 42.", "",
             "This benchmark uses the original 17-district archive. It differs from the IGARSS "
             "15-district split in tile membership and evaluated pixels.", "",
             "| Test district | Forest IoU |", "|---|---:|"]
    lines.extend(f"| {name} | {percent(value)} |" for name, value in sorted(ious.items()))
    atomic_write(DESTINATION / "FINETUNE_REPORT.md",
                 lambda f: f.write(("\n".join(lines) + "\n").encode("utf-8")))
    print(f"Full archive Forest IoU: {percent(macro)}", flush=True)


if __name__ == "__main__":
    main()
