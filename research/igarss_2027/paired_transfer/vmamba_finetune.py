"""Fine-tune the complete VMamba segmentation system on pooled KP."""

from pathlib import Path

import torch
from torch import nn

from .archive_matrix import MATRIX, PILOT, check_matrix
from .matrix_report import paired, percent, points, score_target
from .models import masked_loss
from .nepal_pilot import BATCH, EPOCHS, PATIENCE, batch, fit, inputs
from .protocol import OUTPUT, SEED, atomic_write, digest, file_digest, read_json, write_json
from .vmamba_matrix import PILOT_DIR, verify_recipe
from .vmamba_model import VMambaFeatures, VMambaHead, parallel_selective_scan, upstream, verify_scan


DIRECTORY = OUTPUT / "vmamba-end-to-end"
NAME = "vmamba-end-to-end"
RATE = 0.0001


class TrainableFeatures(VMambaFeatures):
    def forward(self, image):
        # Reuse the exact pilot forward graph, with its inference-mode guard removed.
        return VMambaFeatures.forward.__wrapped__(self, image)


def build_model(name, device):
    with torch.random.fork_rng(devices=[]):
        encoder = TrainableFeatures().requires_grad_(True)
    return nn.Sequential(encoder, VMambaHead()).to(device)


def verify_gradients(device, data, train):
    verify_scan(device)
    _, reference = upstream()
    generator = torch.Generator().manual_seed(SEED)
    args = [torch.randn(shape, generator=generator).to(device).requires_grad_()
            for shape in ((2, 12, 49), (2, 12, 49), (12, 3), (2, 4, 3, 49), (2, 4, 3, 49))]
    outputs = [scan(args[0], args[1], -args[2].abs(), args[3], args[4])
               for scan in (parallel_selective_scan, reference)]
    actual, expected = (torch.autograd.grad(value.square().mean(), args) for value in outputs)
    for observed, target in zip(actual, expected):
        torch.testing.assert_close(observed, target, rtol=5e-4, atol=1e-5)
    model = build_model(NAME, device).train()
    image, target = batch(data, train[:BATCH], device)
    loss = masked_loss(model(image), target)
    loss.backward()
    missing = [name for name, p in model.named_parameters()
               if p.grad is None or not torch.isfinite(p.grad).all()]
    if not torch.isfinite(loss) or missing:
        raise ValueError(f"End-to-end gradient preflight failed: {missing}")
    stem = model[0].stem[0].weight
    before = stem.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    optimizer.step()
    if torch.equal(before, stem.detach()):
        raise ValueError("The end-to-end stem did not update during the preflight")
    peak = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Preflight passed: {count:,} trainable parameters, encoder updates verified, {peak} MiB peak", flush=True)
    write_json(DIRECTORY / "preflight.json", {"trainable_parameters": count, "peak_mib": peak})


def main():
    device = torch.device("cuda", 0)
    matrix = read_json(MATRIX / "manifest.json")
    nepal = check_matrix(matrix, MATRIX)
    pilot = read_json(PILOT_DIR / "recipe.json")
    verify_recipe(pilot)
    previous = PILOT_DIR / "fits" / "K" / "vmamba" / "best.pt"
    pilot_status = read_json(previous.with_name("status.json"))
    previous_sha = file_digest(previous)
    if not pilot_status["complete"] or pilot_status["best_sha256"] != previous_sha:
        raise ValueError("The selected frozen-head baseline did not verify")
    recipe = {"pilot_recipe": pilot, "baseline_sha256": previous_sha, "trainable": "encoder and decoder",
              "learning_rate": RATE, "setup": "K", "seed": SEED, "batch": BATCH,
              "max_epochs": EPOCHS, "patience": PATIENCE, "runner_sha256": file_digest(Path(__file__))}
    identity = digest(recipe)
    recipe_path = DIRECTORY / "recipe.json"
    if recipe_path.exists() and digest(read_json(recipe_path)) != identity:
        raise ValueError("End-to-end run already bound to a different recipe")
    write_json(recipe_path, recipe)
    split = matrix["plans"]["K"]
    print("Checking end-to-end gradients on a real batch before training K", flush=True)
    verify_gradients(device, inputs(MATRIX, split["train"][:BATCH]), split["train"])
    torch.cuda.empty_cache()
    status = fit(NAME, MATRIX, split, DIRECTORY / "fits", None, identity, device,
                 float("inf"), model_factory=build_model, learning_rate=RATE)
    if not status["complete"]:
        raise ValueError("End-to-end fit stopped before completion")
    best = DIRECTORY / "fits" / NAME / "best.pt"
    sha = file_digest(best)
    payload = torch.load(best, map_location="cpu", weights_only=True)
    if (sha, payload["identity"], payload["epoch"]) != (
            status["best_sha256"], identity, status["best_epoch"]):
        raise ValueError("End-to-end checkpoint does not match source validation selection")
    model = build_model(NAME, device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    result = {}
    for country, ids, root, tiles in (
            ("KP", split["test"], MATRIX, matrix["tiles"]),
            ("NP", matrix["plans"]["N"]["test"], PILOT.parent, nepal["tiles"])):
        data = inputs(root, ids)
        tile_hashes = {tile: tiles[tile]["sha256"] for tile in ids}
        baseline = read_json(PILOT_DIR / "evaluation" / "K" / country / "counts.json")
        if baseline["binding"] != digest({"checkpoint": previous_sha, "tiles": tile_hashes}):
            raise ValueError(f"{country}: baseline predictions do not match the frozen target")
        scored = score_target(model, data, ids, tiles, DIRECTORY / "evaluation" / country,
                              digest({"checkpoint": sha, "tiles": tile_hashes}), device)
        frozen_iou, tuned_iou = paired(baseline["tiles"], scored)
        result[country] = {"tiles": len(ids), "frozen_iou": frozen_iou, "end_to_end_iou": tuned_iou,
                           "delta": tuned_iou - frozen_iou}
        print(f"{country}: {percent(frozen_iou)} frozen, {percent(tuned_iou)} end-to-end", flush=True)
    write_json(DIRECTORY / "results.json", {"recipe": recipe, "status": status, "targets": result})
    lines = [
        "# VMamba-Tiny end-to-end fine-tuning", "",
        "One pooled KP fit on the original 84 training tiles and fixed source validation split. "
        "The complete encoder and segmentation head trained from the same six-band ImageNet initialization "
        "and head initialization as the frozen pilot. The end-to-end learning rate was 0.0001 "
        "and the frozen-head run used 0.001. The end-to-end encoder used training-mode stochastic depth.", "",
        f"Best validation epoch {status['best_epoch']} of {len(status['history'])}.", "",
        "| Target | Tiles | Frozen head IoU | End-to-end IoU | Change (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for country, row in result.items():
        lines.append(f"| {country} | {row['tiles']} | {percent(row['frozen_iou'])} | "
                     f"{percent(row['end_to_end_iou'])} | {points(row['delta'])} |")
    lines.extend(["", "Scores use district-macro Forest IoU and a 0.5 threshold. "
                  "This comparison covers one seed, one KP source setup, and two fixed targets."])
    atomic_write(DIRECTORY / "FINETUNE_REPORT.md",
                 lambda stream: stream.write(("\n".join(lines) + "\n").encode("utf-8")))


if __name__ == "__main__":
    main()
