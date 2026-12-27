"""Shared constants and model-independent experiment utilities."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "output" / "igarss_2027"
FOLDS = {
    "A": ("karak", "kohat", "hangu"),
    "B": ("nowshera", "malakand", "lower_dir", "buner"),
    "C": ("haripur", "abbottabad", "mansehra"),
    "D": ("tor_ghar", "battagram", "kohistan"),
    "E": ("swat", "shangla"),
}
REGION = {district: region for region, districts in FOLDS.items() for district in districts}
GRID_CRS = {"KP": "EPSG:32643", "NP": "EPSG:32644"}
BANDS = ("B2", "B3", "B4", "B5", "B6", "B7")
MODELS = ("unet", "prithvi")
RUN_ORDER = ("K", "K-A", "N", "K-B", "K-C", "K-D", "K-E")
MEAN = (1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0)
STD = (2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0)
PRITHVI_REVISION = "9eb1b1102806593963daa333bcc491b1c6f8562f"
SEED = 42
SIZE = 224
PIXEL_METRES = 30
TILE_METRES = SIZE * PIXEL_METRES
IGNORE = 255


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    atomic_write(path, lambda stream: stream.write(text.encode("utf-8")))


def normalize(image, image_valid):
    """Accept HLS in reflectance × 10,000 with a joint-band validity mask."""
    image = np.asarray(image, dtype=np.float32)
    if image.shape != (len(BANDS), SIZE, SIZE) or image_valid.shape != (SIZE, SIZE):
        raise ValueError("Expected a six-band 224 × 224 tile and aligned image-valid mask")
    if not np.isfinite(image[:, image_valid]).all():
        raise ValueError("Nonfinite reflectance on valid imagery")
    mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(STD, dtype=np.float32)[:, None, None]
    return np.where(image_valid[None], (image - mean) / std, 0.0).astype(np.float32)


def confusion(target, probability, threshold=0.5):
    if target.shape != probability.shape:
        raise ValueError("Target and probability footprints differ")
    valid = target != IGNORE
    labels, scores = target[valid], probability[valid]
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Unexpected target code")
    if not (np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()):
        raise ValueError("Invalid probability on a scored pixel")
    counts = np.bincount(2 * labels.astype(np.int64) + (scores >= threshold), minlength=4)
    return dict(zip(("tn", "fp", "fn", "tp"), map(int, counts)))


def iou(counts):
    denominator = counts["tp"] + counts["fp"] + counts["fn"]
    return counts["tp"] / denominator if denominator else None
