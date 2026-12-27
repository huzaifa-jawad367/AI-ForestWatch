"""Exercise both segmentation paths and compare the evaluator with archived counts."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .models import PrithviHead, UNetAdapter, encode, load_encoder, masked_loss
from .protocol import (IGNORE, MODELS, OUTPUT, PRITHVI_REVISION, ROOT, SEED, SIZE,
                       confusion, iou, normalize, read_json, write_json)


def archive_counts():
    root = ROOT / "research/09_track_b/overnight-district-pilot/sliding-window"
    matches = {}
    for district in ("karak", "hangu", "kohistan"):
        stem = root / f"{district}-unet-ms-s42"
        with np.load(stem.with_name(stem.name + "-test-maps.npz"), allow_pickle=False) as archive:
            counts = confusion(archive["target"], archive["probability"])
        expected = read_json(stem.with_suffix(".json"))["stitched"]
        if any(counts[key] != expected[key] for key in counts):
            raise ValueError(f"{district}: recomputed confusion counts differ from Track B")
        matches[district] = {**counts, "forest_iou": iou(counts)}
    return matches


def fixture(device):
    y, x = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    forest = (x > 48) & (x < 180) & (y > 45) & (y < 176)
    spectral_signature = torch.tensor([-0.7, 0.2, -0.9, 1.8, -0.5, -0.6])
    image = (2 * forest.float() - 1)[None] * spectral_signature[:, None, None]
    batch = torch.stack([image, image.flip(-1)])
    target = torch.stack([forest, forest.flip(-1)]).to(torch.uint8)
    target[:, :, :8] = IGNORE
    return batch.to(device), target.to(device)


def hls_fixture(path, device):
    with np.load(path, allow_pickle=False) as arrays:
        image = normalize(arrays["reflectance"], arrays["image_valid"])
    return torch.from_numpy(image[None]).to(device)


def synthetic_overfit(name, device, weights, steps, hls_paths):
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    image, target = fixture(device)
    if name == "unet":
        model = UNetAdapter().to(device)
        rate = 3e-4
        training_input = image
        hls_input = [hls_fixture(path, device) for path in hls_paths]
    else:
        encoder = load_encoder(weights, device)
        frozen_before = torch.cuda.max_memory_allocated(device)
        training_input = encode(encoder, image).clone()
        hls_input = [encode(encoder, hls_fixture(path, device)).clone() for path in hls_paths]
        del encoder
        model = PrithviHead().to(device)
        rate = 1e-3
    def assess(value):
        model.eval()
        with torch.no_grad():
            logits = model(value)
            if logits.shape != (len(value), SIZE, SIZE) or not torch.isfinite(logits).all():
                raise ValueError(f"Unexpected dense output {logits.shape}")
            return logits

    initial = float(masked_loss(assess(training_input), target))
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = masked_loss(model(training_input), target)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    logits = assess(training_input)
    final = float(masked_loss(logits, target))
    score = iou(confusion(target.cpu().numpy(), logits.sigmoid().cpu().numpy()))
    for value in hls_input:
        assess(value)
    result = {"steps": steps, "initial_loss": initial, "final_loss": final,
              "synthetic_forest_iou": score, "seconds_per_step": seconds / steps,
              "peak_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
              "unlabelled_hls_forward_passes": len(hls_input)}
    if name == "prithvi":
        result["encoder_loaded_mib"] = round(frozen_before / 2**20, 1)
    if not (final < initial and score is not None and score >= 0.85):
        raise ValueError(f"Synthetic overfit check failed: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=OUTPUT / "prithvi" / PRITHVI_REVISION)
    parser.add_argument("--output", type=Path, default=OUTPUT / "smoke.json")
    parser.add_argument("--model", choices=("both", *MODELS), default="both")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--hls", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the overnight memory and timing check")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    device = torch.device("cuda", 0)
    result = {"gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
              "seed": SEED, "archived_counts": archive_counts(), "models": {}}
    names = MODELS if args.model == "both" else (args.model,)
    for name in names:
        try:
            result["models"][name] = synthetic_overfit(name, device, args.weights, args.steps, args.hls)
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            result["models"][name] = {"failed": str(exc)}
            print(f"{name}: {exc}", flush=True)
        torch.cuda.empty_cache()
        write_json(args.output, result)
        print(name, result["models"][name], flush=True)
    if any("failed" in row for row in result["models"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
