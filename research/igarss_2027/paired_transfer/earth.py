"""Export an annual HLS Landsat composite on the fixed study grid."""

import argparse
import math
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import ee
import numpy as np
from pyproj import Transformer
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from .protocol import (BANDS, GRID_CRS, OUTPUT, PIXEL_METRES, SIZE, TILE_METRES,
                       atomic_write, file_digest, read_json, write_json)


COLLECTION = "NASA/HLS/HLSL30/v002"
SMOKE_POINTS = {"KP": (71.440, 33.597), "NP": (80.671, 29.255)}
NODATA = -9999
COUNT_BAND = "observations"


def tile_at(country, x, y):
    column, row = math.floor(x / TILE_METRES), math.floor(y / TILE_METRES)
    xmin, ymin = column * TILE_METRES, row * TILE_METRES
    return {
        "tile_id": f"{country}-{column}-{row}", "country": country, "crs": GRID_CRS[country],
        "bounds": [xmin, ymin, xmin + TILE_METRES, ymin + TILE_METRES],
        "block": f"{country}-{column // 2}-{row // 2}",
    }


def export_transform(bounds):
    return from_origin(bounds[0], bounds[3], PIXEL_METRES, PIXEL_METRES)


def transform_list(affine):
    return list(affine)[:6]


def initialize(project):
    ee.Initialize(project=project)
    ee.data.setDeadline(120_000)


def composite(tile, year):
    crs = tile["crs"]
    transform = transform_list(export_transform(tile["bounds"]))
    area = ee.Geometry.Rectangle(tile["bounds"], proj=crs, geodesic=False)
    source = (ee.ImageCollection(COLLECTION).filterBounds(area)
              .filterDate(f"{year}-01-01", f"{year + 1}-01-01"))

    def prepare(image):
        raw = image.select(list(BANDS))
        valid = (image.select("Fmask").bitwiseAnd(31).eq(0)
                 .And(raw.mask().reduce(ee.Reducer.min()))
                 .And(raw.reduce(ee.Reducer.min()).gt(-1)))
        reflectance = (raw.updateMask(valid).resample("bilinear")
                       .reproject(crs=crs, crsTransform=transform)
                       .updateMask(valid.reproject(crs=crs, crsTransform=transform)))
        return reflectance.set("day", image.date().format("YYYY-MM-dd"))

    prepared = source.map(prepare)
    dates = prepared.aggregate_array("day").distinct().sort()
    # Adjacent MGRS granules from one acquisition day count once at shared pixels.
    daily = ee.ImageCollection.fromImages(dates.map(
        lambda day: prepared.filter(ee.Filter.eq("day", day)).mosaic()))
    count = daily.select(BANDS[0]).count().unmask(0).rename(COUNT_BAND).toFloat()
    median = daily.median().updateMask(count.gte(2)).unmask(NODATA).toFloat()
    return median.addBands(count), transform


def read_export(dataset, tile):
    if ((dataset.width, dataset.height, dataset.count) != (SIZE, SIZE, 7)
            or dataset.crs is None or dataset.crs.to_string() != tile["crs"]
            or not dataset.transform.almost_equals(export_transform(tile["bounds"]), precision=1e-6)):
        raise ValueError(f"Misaligned HLS export for {tile['tile_id']}")
    array = dataset.read()
    count = array[6]
    if not (np.isfinite(count).all() and np.all(count >= 0) and np.all(count == np.floor(count))):
        raise ValueError("Invalid clean-observation layer")
    valid = count >= 2
    if not np.all(np.isfinite(array[:6, valid])) or np.any(np.abs(array[:6, valid]) > 2):
        raise ValueError("HLS export must contain fractional surface reflectance on valid cells")
    if np.any(array[:6, ~valid] != NODATA):
        raise ValueError("Optical cells with fewer than two observations must be masked")
    return array, valid


def export(tile, directory, year):
    version = f"hls-l30-{year}-v1"
    path = directory / f"{tile['tile_id']}.tif"
    report = path.with_suffix(".json")
    if path.exists() and report.exists():
        previous = read_json(report)
        if (previous.get("version") == version and previous.get("tile") == tile
                and previous.get("sha256") == file_digest(path)):
            return previous
    error = None
    for attempt in range(3):
        try:
            image, transform = composite(tile, year)
            url = image.getDownloadURL({
                "format": "GEO_TIFF", "crs": tile["crs"], "crs_transform": transform,
                "dimensions": [SIZE, SIZE],
            })
            with urlopen(url, timeout=100) as response:
                payload = response.read(4_000_000)
            break
        except (HTTPError, URLError, TimeoutError, ee.EEException) as exc:
            error = exc
            if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if isinstance(exc, ee.EEException) and not any(
                text in str(exc).lower() for text in ("quota", "deadline", "timeout", "internal", "429")
            ):
                raise
            if attempt < 2:
                time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"HLS export failed for {tile['tile_id']}: {error}") from error
    with MemoryFile(payload) as memory, memory.open() as dataset:
        array, valid = read_export(dataset, tile)
        statistics = np.percentile(array[:6, valid], [5, 50, 95], axis=1).tolist() if valid.any() else None
    atomic_write(path, lambda stream: stream.write(payload))
    result = {"version": version, "year": year, "collection": COLLECTION, "tile": tile,
              "bands": [*BANDS, COUNT_BAND], "units": "fractional_reflectance",
              "valid_pixels": int(valid.sum()), "p05_p50_p95_by_band": statistics,
              "sha256": file_digest(path)}
    write_json(report, result)
    print(f"{tile['tile_id']}: {result['valid_pixels']} valid HLS pixels", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project")
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--year", type=int, default=2015)
    parser.add_argument("--country", choices=tuple(GRID_CRS))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must be in [0, --shards)")
    directory = args.output or OUTPUT / (
        f"hls-{args.year}" if args.candidates else f"hls-smoke-{args.year}")
    if args.candidates:
        tiles = read_json(args.candidates)["export_tiles"]
    else:
        tiles = [tile_at(country, *Transformer.from_crs("EPSG:4326", GRID_CRS[country],
                                                       always_xy=True).transform(*point))
                 for country, point in SMOKE_POINTS.items()]
    tiles = [tile for tile in tiles if args.country is None or tile["country"] == args.country]
    tiles = tiles[args.shard::args.shards]
    initialize(args.project)
    errors = []
    for tile in tiles:
        try:
            if tile.get("year", args.year) != args.year:
                raise ValueError("Imagery year must match the tile reference year")
            export(tile, directory, args.year)
        except (HTTPError, URLError, TimeoutError, ee.EEException, ValueError, RuntimeError) as exc:
            message = f"{tile['tile_id']}: {exc}"
            print(message, flush=True)
            errors.append(message)
    status = "status.json" if args.shards == 1 else f"status-{args.shard:02d}.json"
    write_json(directory / status, {"year": args.year, "requested": len(tiles), "failed": errors})
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
