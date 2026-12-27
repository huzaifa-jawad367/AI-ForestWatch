"""Evaluate the frozen Nepal AlphaEarth SVM on an independent KP JRC cohort."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
from urllib.request import urlopen

import ee
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds, Resampling

from .alphaearth_export import fetch
from .alphaearth_protocol import COLLECTION, DIRECTORY, SENTINEL, RECIPE
from .earth import export_transform, initialize, transform_list
from .protocol import FOLDS, GRID_CRS, IGNORE, ROOT, SIZE, TILE_METRES, PIXEL_METRES, SEED
from .protocol import atomic_write, confusion, digest, file_digest, iou, read_json, write_json


OUT = DIRECTORY / "nepal-to-kp-jrc2020"
JRC = "JRC/GFC2020/V4"
CRS = GRID_CRS["KP"]
CANDIDATES = 4
DISTRICTS = ROOT / "Data/AI_ForestWatch/Forest-Dataset"


def cohort():
    masks = {p.stem.removesuffix("_shapefile").replace("nowshehra", "nowshera"): p
             for p in DISTRICTS.glob("District_Shapefiles*/District_Shapefiles*/*_shapefile.tif")}
    best = {}
    for name in sorted(d for districts in FOLDS.values() for d in districts):
        mask_sha = file_digest(masks[name])
        with rasterio.open(masks[name]) as source:
            left, bottom, right, top = transform_bounds(source.crs, CRS, *source.bounds)
            x, y = (math.floor(v / TILE_METRES) * TILE_METRES for v in (left, bottom))
            columns, rows = (math.ceil((edge - origin) / TILE_METRES)
                             for edge, origin in ((right, x), (top, y)))
            top = y + rows * TILE_METRES
            packed = np.zeros((rows * SIZE, columns * SIZE), dtype=np.uint8)
            reproject(rasterio.band(source, 1), packed, dst_crs=CRS,
                      dst_transform=from_origin(x, top, PIXEL_METRES, PIXEL_METRES),
                      dst_nodata=0, resampling=Resampling.nearest)
        for j in range(rows):
            for i in range(columns):
                mask = packed[j*SIZE:(j+1)*SIZE, i*SIZE:(i+1)*SIZE] == 1
                count = int(mask.sum())
                if count < 0.4 * SIZE**2:
                    continue
                x0, y1 = x + i * TILE_METRES, top - j * TILE_METRES
                tile = f"KP-JRC-{x0}-{y1}"
                if tile not in best or best[tile][0] < count:
                    row = {"tile_id": tile, "crs": CRS, "district": name, "pixels": count,
                           "bounds": [x0, y1-TILE_METRES, x0+TILE_METRES, y1],
                           "district_mask_sha256": mask_sha}
                    best[tile] = count, row, mask
    by_district = defaultdict(list)
    for _, row, mask in best.values():
        by_district[row["district"]].append((row, mask))
    if len(by_district) != sum(map(len, FOLDS.values())):
        raise ValueError("Missing district support")
    selected = [pair for group in sorted(by_district) for pair in sorted(
        by_district[group], key=lambda pair: digest([SEED, pair[0]["tile_id"]]))[:CANDIDATES]]
    if len(selected) != CANDIDATES * len(by_district):
        raise ValueError("Too few eligible district tiles")
    return selected


def reference(image, row):
    transform = export_transform(row["bounds"])
    url = image.getDownloadURL({"format": "GEO_TIFF", "crs": CRS,
                                "crs_transform": transform_list(transform), "dimensions": [SIZE, SIZE]})
    with urlopen(url, timeout=75) as response:
        payload = response.read()
    with MemoryFile(payload) as file, file.open() as raster:
        if (raster.shape != (SIZE, SIZE) or raster.crs.to_string() != CRS
                or not raster.transform.almost_equals(transform, precision=1e-7)):
            raise ValueError(f"{row['tile_id']}: reference alignment did not verify")
        values = raster.read(1)
    if not np.isin(values, (0, 1)).all():
        raise ValueError("Unexpected JRC class")
    return values


def evaluate(pair, annual, jrc, coef, intercept, binding):
    row, district_mask = pair
    name = row["tile_id"]
    path = OUT / "tiles" / f"{name}.npz"
    sidecar = path.with_suffix(".json")
    if path.exists() and sidecar.exists():
        cached = read_json(sidecar)
        if cached["binding"] == binding and cached["file_sha256"] == file_digest(path):
            return cached["counts"]
    # JRC identifies forest at 10 m. Aggregate forest area and threshold at 50%.
    labels = reference(jrc, row)
    raw, _, _ = fetch(annual, row)
    covered = (raw != SENTINEL).all(axis=0)
    valid = district_mask & covered
    if valid.sum() != district_mask.sum():
        raise ValueError(f"{name}: embedding gaps on the selected district footprint")
    x = raw[:, valid].T.astype(np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if (norm == 0).any():
        raise ValueError(f"{name}: zero-length vector")
    margin = np.full(labels.shape, np.nan, dtype=np.float32)
    margin[valid] = (x / norm) @ coef + intercept
    target = np.where(valid, labels, IGNORE)
    counts = confusion(target, (margin >= 0).astype(np.float32))
    atomic_write(path, lambda stream: np.savez_compressed(stream, target=target, margin=margin))
    write_json(sidecar, {"binding": binding, "file_sha256": file_digest(path), "counts": counts})
    print(f"{name} {row['district']}: {int(valid.sum()):,} test pixels", flush=True)
    return counts


def fmt(value):
    return f"{value:.2%}" if value is not None else "Undefined"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    source_model = DIRECTORY / "results.json"
    model = read_json(source_model)
    coeff = np.asarray(model["coef"][0], dtype=np.float32)
    if coeff.shape != (64,) or model["threshold"] != 0:
        raise ValueError("Unexpected source model features or threshold")
    selected = cohort()
    recipe = {"cohort": [row for row, _ in selected], "label": JRC, "embedding_year": 2020,
              "sampling_seed": SEED, "nepal_model_sha256": file_digest(source_model),
              "evaluator_sha256": file_digest(Path(__file__))}
    cache_key = digest(recipe)
    write_json(OUT / "manifest.json", recipe)
    initialize(None)
    annual = ee.ImageCollection(COLLECTION).filterDate("2020-01-01", "2021-01-01")
    jrc = ee.Image(JRC).select("Map").unmask(0).eq(1).reduceResolution(
        reducer=ee.Reducer.mean(), maxPixels=256).gte(0.5).toByte()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate, pair, annual, jrc, coeff, model["intercept"][0], cache_key)
                   for pair in selected]
        counts = {pair[0]["tile_id"]: future.result() for pair, future in zip(selected, futures)}
    district = defaultdict(lambda: dict.fromkeys(("tn", "fp", "fn", "tp"), 0))
    for row, _ in selected:
        for key, value in counts[row["tile_id"]].items():
            district[row["district"]][key] += value
    scores = {name: iou(row) for name, row in district.items()}
    macro = float(np.mean([v for v in scores.values() if v is not None]))
    summary = {key: sum(v[key] for v in district.values()) for key in ("tn", "fp", "fn", "tp")}
    def rate(num, den):
        return num / den if den else None
    def district_rate(key, opposite):
        return float(np.mean([v[key] / (v[key] + v[opposite]) for v in district.values()
                              if v[key] + v[opposite]]))
    recall, fpr = district_rate("tp", "fn"), district_rate("fp", "tn")
    precision = district_rate("tp", "fp")
    write_json(OUT / "results.json", {"district_macro_iou": macro, "district_macro_recall": recall,
                                     "district_macro_fpr": fpr, "district_macro_precision": precision,
                                     "district": district, "tile_counts": counts})
    lines = ["# AlphaEarth transfer from Nepal 2022 to KP 2020", "", RECIPE["attribution"], "",
             f"**Forest IoU {fmt(macro)}** across {len(district)} equally weighted districts "
             f"and {len(selected)} fixed test tiles.", "",
             f"Forest precision {fmt(precision)}, recall {fmt(recall)}, false-positive rate {fmt(fpr)}. "
             f"JRC forest share {fmt(rate(summary['tp'] + summary['fn'], sum(summary.values())))}.",
             "", "The frozen Nepal-trained linear SVM used its original decision threshold. "
             "Each target tile was selected from district geometry before looking at JRC labels. "
             "JRC forest covers at least half of the 30 m pixel. AlphaEarth 10 m embeddings "
             "were averaged and normalized on the same grid.", "",
             "This test measures agreement with JRC 2020 on a separate cohort. It combines "
             "a change in country, year, and reference map. The original 2015 KP cohort is "
             "unavailable to AlphaEarth. JRC was used only for evaluation.", "",
             "Reference: [European Commission JRC Global Forest Cover 2020 v4](https://doi.org/10.2905/JRC.3KATEH8).",
             "", "| District | Forest IoU | JRC forest pixels |", "|---|---:|---:|"]
    lines.extend(f"| {name} | {fmt(scores[name])} | {row['tp'] + row['fn']:,} |"
                 for name, row in sorted(district.items()))
    atomic_write(OUT / "TRANSFER_REPORT.md", lambda stream: stream.write(("\n".join(lines) + "\n").encode()))
    print(f"KP JRC 2020 Forest IoU: {fmt(macro)}", flush=True)


if __name__ == "__main__":
    main()
