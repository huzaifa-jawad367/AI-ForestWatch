"""Export public 2022 AlphaEarth embeddings on the frozen Nepal grid."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import ee
import numpy as np
from rasterio.io import MemoryFile

from .alphaearth_protocol import (BANDS, COLLECTION, EXPORTS, RECIPE, SCALE, SENTINEL, YEAR,
                                  export_signature, frozen_data, signature_for)
from .earth import export_transform, initialize, transform_list
from .protocol import SIZE, atomic_write, file_digest, read_json, write_json


def fetch(annual, row):
    transform = export_transform(row["bounds"])
    crs = row["crs"]
    geo = ee.Geometry.Rectangle(row["bounds"], proj=crs, geodesic=False)
    transform_values = transform_list(transform)

    def aggregate(image):
        return (image.select(list(BANDS))
                .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=256)
                .reproject(crs=crs, crsTransform=transform_values))

    # Reducer runs on native 10 m vectors before mosaicking on the exact 30 m grid.
    image = annual.filterBounds(geo).map(aggregate).mosaic().select(list(BANDS))
    packed = image.multiply(SCALE).round().unmask(SENTINEL).toInt16()
    request = {"format": "GEO_TIFF", "crs": crs, "crs_transform": transform_values,
               "dimensions": [SIZE, SIZE]}
    for attempt in range(4):
        try:
            with urlopen(packed.getDownloadURL(request), timeout=90) as response:
                payload = response.read()
            break
        except (HTTPError, URLError, TimeoutError, ee.EEException) as error:
            if isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    with MemoryFile(payload) as memory, memory.open() as raster:
        if ((raster.width, raster.height, raster.count) != (SIZE, SIZE, len(BANDS))
                or raster.crs is None or raster.crs.to_string() != crs
                or not raster.transform.almost_equals(transform, precision=1e-7)
                or raster.dtypes != ("int16",) * len(BANDS)):
            raise ValueError(f"{row['tile_id']}: the exported grid or format did not verify")
        labels = tuple(item or "" for item in raster.descriptions)
        if any(labels) and labels != BANDS:
            raise ValueError(f"{row['tile_id']}: unexpected band order in TIFF")
        values = raster.read()
    missing = values == SENTINEL
    if not np.array_equal(missing.any(axis=0), missing.all(axis=0)):
        raise ValueError(f"{row['tile_id']}: partial embedding vectors")
    valid = ~missing[0]
    if not valid.any() or np.any(np.abs(values[:, valid]) > SCALE):
        raise ValueError(f"{row['tile_id']}: invalid 30 m embedding")
    return values, int(valid.sum()), len(payload)


def export_one(annual, row, signature):
    tile = row["tile_id"]
    path = EXPORTS / f"{tile}.npz"
    metadata = path.with_suffix(".json")
    binding = signature_for(signature, row)
    if path.is_file() and metadata.is_file():
        report = read_json(metadata)
        if report["binding"] == binding and report["sha256"] == file_digest(path):
            return report
    start = time.monotonic()
    values, valid, wire_bytes = fetch(annual, row)
    atomic_write(path, lambda stream: np.savez(stream, embedding=values, tile_id=tile))
    report = {"binding": binding, "sha256": file_digest(path), "valid_pixels": valid,
              "download_bytes": wire_bytes, "seconds": round(time.monotonic() - start, 2)}
    write_json(metadata, report)
    print(f"{tile}: {valid} covered pixels, {wire_bytes:,} bytes, {report['seconds']} s", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    manifest, plans = frozen_data()
    signature = export_signature()
    tiles = [item for role in ("train", "validation", "test") for item in plans[role]]
    if args.limit is not None:
        tiles = tiles[:args.limit]
    initialize(args.project)
    annual = ee.ImageCollection(COLLECTION).filterDate(f"{YEAR}-01-01", f"{YEAR + 1}-01-01")
    write_json(EXPORTS / "recipe.json", {"signature": signature, **RECIPE})
    completed, failures = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(export_one, annual, manifest["tiles"][tile], signature): tile for tile in tiles}
        for future in as_completed(futures):
            tile = futures[future]
            try:
                completed[tile] = future.result()
            except Exception as error:
                failures[tile] = str(error)
                print(f"{tile}: {error}", flush=True)
    write_json(EXPORTS / "status.json", {"requested": len(tiles), "complete": len(completed), "failed": failures})
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
