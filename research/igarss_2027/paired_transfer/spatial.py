"""Build and audit immutable geographic splits from dated reference maps."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import io
import math
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from shapely.geometry import box, shape
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree

from .earth import export_transform, read_export, tile_at
from .protocol import (FOLDS, GRID_CRS, IGNORE, OUTPUT, REGION, SEED, SIZE,
                       TILE_METRES, atomic_write, digest, file_digest, read_json, write_json)


ROLES = ("train", "validation", "test")
TARGET_FRACTIONS = (0.60, 0.15, 0.25)


def reference_districts(spec_path, stack):
    spec = read_json(spec_path)
    districts = {}
    for row in spec["districts"]:
        country, name = row["country"], row["district"]
        key = (country, name)
        if key in districts or country not in GRID_CRS or (country == "KP" and name not in REGION):
            raise ValueError(f"Invalid or duplicate study district: {key}")
        year = row.get("year")
        if not isinstance(year, int) or year < 2013 or not row.get("reference") or not row.get("verified_by"):
            raise ValueError(f"{key}: dated reference provenance is required")
        label_path = (spec_path.parent / row["label"]).resolve()
        if "fnf_self" in label_path.name.lower() and country == "KP":
            raise ValueError(f"{key}: this archived raster has unverified reference provenance")
        boundary = (spec_path.parent / row["boundary"]).resolve()
        feature = read_json(boundary)
        if feature["type"] == "FeatureCollection":
            polygon = unary_union([shape(f["geometry"]) for f in feature["features"]])
        else:
            polygon = shape(feature["geometry"] if feature["type"] == "Feature" else feature)
        projection = Transformer.from_crs("EPSG:4326", GRID_CRS[country], always_xy=True)
        polygon = transform(projection.transform, polygon)
        if polygon.is_empty or not polygon.is_valid or polygon.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError(f"{key}: invalid district footprint")
        dataset = stack.enter_context(rasterio.open(label_path))
        if dataset.crs is None or dataset.count != 1 or not np.issubdtype(dataset.dtypes[0], np.integer):
            raise ValueError(f"{key}: expected a georeferenced, categorical single-band reference")
        forest = int(row["forest_code"])
        wooded = row.get("other_wooded_code")
        nonforest = set(row["nonforest_codes"])
        ignore = set(row["ignore_codes"])
        if (forest in nonforest or forest in ignore or nonforest & ignore
                or (country == "NP" and wooded not in nonforest)):
            raise ValueError(f"{key}: label classes overlap or Nepal Other Wooded Land is missing")
        fraction = float(row.get("min_valid_fraction", 0.4))
        if not 0 < fraction <= 1 or (fraction < 0.4 and not row.get("coverage_exception")):
            raise ValueError(f"{key}: invalid or undocumented minimum valid fraction")
        districts[key] = dict(raw=row, dataset=dataset, footprint=polygon, fraction=fraction,
                              forest=forest, nonforest=nonforest, ignore=ignore, wooded=wooded,
                              label_sha256=file_digest(label_path), boundary_sha256=file_digest(boundary))
    if not districts:
        raise ValueError("Provide at least one district")
    for country in GRID_CRS:
        years = {d["raw"]["year"] for (c, _), d in districts.items() if country == c}
        if len(years) > 1:
            raise ValueError(f"{country}: each country must use a common reference year")
    if any(country == "KP" for country, _ in districts):
        absent = set(REGION) - {name for country, name in districts if country == "KP"}
        if absent != set(spec.get("missing_kp_districts", {})):
            raise ValueError(f"Missing KP districts require documented provenance: {sorted(absent)}")
        for fold, names in FOLDS.items():
            if not (set(names) - absent):
                raise ValueError(f"KP fold {fold} has no verified districts")
    return spec, districts


def reference_tile(tile, district):
    transform_ = export_transform(tile["bounds"])
    raw = np.full((SIZE, SIZE), -32768, np.int32)
    dataset = district["dataset"]
    reproject(rasterio.band(dataset, 1), raw, dst_transform=transform_, dst_crs=tile["crs"],
              dst_nodata=-32768, resampling=Resampling.nearest)
    inside = geometry_mask([district["footprint"]], out_shape=raw.shape, transform=transform_, invert=True)
    expected = {-32768, district["forest"], *district["nonforest"], *district["ignore"]}
    unexpected = set(np.unique(raw[inside])) - expected
    if unexpected:
        raise ValueError(f"{tile['tile_id']}: unexpected raw reference classes {sorted(unexpected)}")
    forest = inside & (raw == district["forest"])
    other = inside & np.isin(raw, list(district["nonforest"]))
    target = np.full(raw.shape, IGNORE, np.uint8)
    target[other] = 0
    target[forest] = 1
    wooded = other & (raw == district["wooded"]) if district["wooded"] is not None else np.zeros_like(inside)
    return target, wooded


def grid_for(country, footprint):
    west, south, east, north = footprint.bounds
    for column in range(math.floor(west / TILE_METRES), math.ceil(east / TILE_METRES)):
        for row in range(math.floor(south / TILE_METRES), math.ceil(north / TILE_METRES)):
            yield tile_at(country, column * TILE_METRES, row * TILE_METRES)


def candidates(districts):
    ownership = {}
    for (country, name), district in sorted(districts.items()):
        for tile in grid_for(country, district["footprint"]):
            if not district["footprint"].intersects(box(*tile["bounds"])):
                continue
            target, _ = reference_tile(tile, district)
            valid = int(np.count_nonzero(target != IGNORE))
            tile_id = tile["tile_id"]
            old = ownership.get(tile_id)
            if old is None or valid > old["reference_pixels"]:
                ownership[tile_id] = {**tile, "district": name, "year": district["raw"]["year"],
                                      "region": REGION.get(name) if country == "KP" else None,
                                      "reference_pixels": valid}
    # Border ownership is based on the most labelled district even for ineligible tiles.
    return [row for row in ownership.values() if
            row["reference_pixels"] >= SIZE**2 * districts[row["country"], row["district"]]["fraction"]]


def priority(value):
    return digest([SEED, value])


def assign_blocks(rows, overrides=None):
    roles = {}
    for country in GRID_CRS:
        blocks = sorted({row["block"] for row in rows if row["country"] == country}, key=priority)
        if not blocks:
            continue
        train, val = round(0.60 * len(blocks)), round(0.15 * len(blocks))
        roles.update({block: "train" if i < train else "validation" if i < train + val else "test"
                      for i, block in enumerate(blocks)})
    if overrides:
        if set(overrides) - set(roles) or set(overrides.values()) - set(ROLES):
            raise ValueError("Block overrides contain an unknown block or split")
        roles.update(overrides)
    block_groups = defaultdict(set)
    for row in rows:
        block_groups[row["country"], row["district"]].add(row["block"])
    counts = {group: Counter(roles[block] for block in blocks)
              for group, blocks in block_groups.items()}
    groups_by_block = defaultdict(list)
    for group, blocks in block_groups.items():
        for block in blocks:
            groups_by_block[block].append(group)
    # Repair absent train/test roles by moving whole blocks. Never break an existing role.
    flags = set(overrides or {})
    for group, blocks in sorted(block_groups.items()):
        for wanted in ("train", "test"):
            if counts[group][wanted]:
                continue
            for block in sorted(blocks - flags, key=priority):
                previous = roles[block]
                groups = groups_by_block[block]
                if previous != "validation" and any(counts[g][previous] == 1 for g in groups):
                    continue
                roles[block] = wanted
                for g in groups:
                    counts[g][previous] -= 1
                    counts[g][wanted] += 1
                break
    return roles


def round_robin(rows, group_key):
    grouped = defaultdict(list)
    for row in sorted(rows, key=lambda r: priority(r["tile_id"])):
        grouped[group_key(row)].append(row)
    keys = sorted(grouped, key=priority)
    for index in range(max(map(len, grouped.values()), default=0)):
        yield from (grouped[key][index] for key in keys if index < len(grouped[key]))


def sample(rows, limit):
    grouped = {role: list(round_robin([r for r in rows if r["split"] == role], lambda r: r["block"]))
               for role in ROLES}
    cap = min(limit, len(rows))
    quotas = {role: min(len(grouped[role]), max(1, math.floor(cap * proportion)))
              for role, proportion in zip(ROLES, TARGET_FRACTIONS)}
    chosen = []
    for index in range(max(quotas.values())):
        for role in ROLES:
            if index < quotas[role]:
                chosen.append(grouped[role][index])
    reserve = list(round_robin([r for role in ROLES for r in grouped[role][quotas[role]:]],
                               lambda r: r["split"]))
    return (chosen + reserve)[:cap]


def discover(spec_path, path, reserve):
    with ExitStack() as stack:
        spec, districts = reference_districts(spec_path, stack)
        pool = candidates(districts)
    roles = assign_blocks(pool, spec.get("block_roles"))
    for row in pool:
        row["split"] = roles[row["block"]]
    exports = []
    for country in GRID_CRS:
        names = sorted(name for c, name in districts if c == country)
        selected = []
        for district in names:
            rows = [r for r in pool if r["country"] == country and r["district"] == district]
            limit = 24 if country == "KP" else max(1, 360 // len(names))
            selected.extend(sample(rows, limit + reserve))
        exports.extend(selected)
    report = {"spec_sha256": file_digest(spec_path),
              "reference_fingerprints": {"/".join(k): [v["label_sha256"], v["boundary_sha256"]]
                                         for k, v in sorted(districts.items())},
              "block_roles": roles, "candidate_count": len(pool), "export_tiles": exports}
    write_json(path, report)
    print(f"{len(pool)} candidates, {len(exports)} requested exports", flush=True)


def needs_support(rows, districts):
    for key in sorted(districts):
        sides = {r["split"] for r in rows if (r["country"], r["district"]) == key}
        if not {"train", "test"} <= sides:
            raise ValueError(f"{key}: insufficient train/test tile coverage after HLS masking")


def make_plans(rows, districts):
    plans = {}
    for country in GRID_CRS:
        country_rows = [r for r in rows if r["country"] == country]
        if not country_rows:
            continue
        test = [r for r in country_rows if r["split"] == "test"]
        footprints = [box(*r["bounds"]) for r in test]
        index = STRtree(footprints)
        if not footprints:
            raise ValueError(f"{country}: no reserved test blocks")
        eligible = [r for r in country_rows if r["split"] != "test" and not len(
            index.query(box(*r["bounds"]), predicate="dwithin", distance=1000))]
        keys = ("K", *(f"K-{region}" for region in FOLDS)) if country == "KP" else ("N",)
        for key in keys:
            held = key[2:] if key.startswith("K-") else None
            extent = unary_union([d["footprint"] for (c, name), d in districts.items()
                                  if c == country and REGION.get(name) == held]) if held else None
            source = [r for r in eligible if extent is None or not extent.intersects(box(*r["bounds"]))]
            val = [r for r in source if r["split"] == "validation"]
            train = list(round_robin([r for r in source if r["split"] == "train"], lambda r: r["district"]))
            target = [r for r in test if held is None or r["region"] == held]
            if not train or not val or not target:
                raise ValueError(f"{key}: insufficient training, validation or test support")
            if held is None and {r["district"] for r in train} != {r["district"] for r in country_rows}:
                raise ValueError(f"{key}: buffer removed all training support for a district")
            plans[key] = dict(train_pool=train, validation=val, test=target)
    n = min(150, *(len(plan["train_pool"]) for plan in plans.values()))
    for key, plan in plans.items():
        pool = plan.pop("train_pool")
        if key.startswith("K-"):
            available = {row["tile_id"]: row for row in pool}
            inherited = [available[row["tile_id"]] for row in plans["K"]["train"]
                         if row["tile_id"] in available]
            selected = {r["tile_id"] for r in inherited}
            plan["train"] = (inherited + [r for r in pool if r["tile_id"] not in selected])[:n]
        else:
            plan["train"] = pool[:n]
    for key, plan in plans.items():
        if key in ("K", "N") and {r["district"] for r in plan["train"]} != {r["district"] for r in plan["test"]}:
            raise ValueError(f"{key}: common training count cannot cover all test districts")
        target = plan["test"]
        source_footprints = [box(*r["bounds"]) for r in plan["train"]]
        distances = [min(box(*r["bounds"]).distance(geom) for geom in source_footprints) for r in target]
        support = Counter((r["district"], r["split"]) for role in ROLES for r in plan[role])
        if min(distances) < 1000:
            raise ValueError(f"{key}: leaked training footprint")
        plan["audit"] = {"min_train_distance_m": min(distances),
                         "median_train_distance_m": float(np.median(distances)),
                         "support": [[d, role, count] for (d, role), count in sorted(support.items())]}
        for role in ROLES:
            plan[role] = sorted(r["tile_id"] for r in plan[role])
    return n, plans


def pack(spec_path, candidates_path, exports, directory):
    recipe = read_json(candidates_path)
    if recipe["spec_sha256"] != file_digest(spec_path):
        raise ValueError("Reference spec changed after tile discovery")
    rows, absent, pending = [], [], []
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        raise ValueError(f"Manifest is frozen. Choose a new output directory: {manifest_path}")
    with ExitStack() as stack:
        spec, districts = reference_districts(spec_path, stack)
        for key, info in districts.items():
            if recipe["reference_fingerprints"]["/".join(key)] != [info["label_sha256"], info["boundary_sha256"]]:
                raise ValueError(f"Reference files changed: {key}")
        for candidate in recipe["export_tiles"]:
            tile_id = candidate["tile_id"]
            image_path = exports / f"{tile_id}.tif"
            metadata_path = image_path.with_suffix(".json")
            if not image_path.exists() or not metadata_path.exists():
                pending.append(candidate)
                continue
            metadata = read_json(metadata_path)
            if (metadata["version"] != f"hls-l30-{candidate['year']}-v1" or metadata["tile"] != candidate
                    or metadata["sha256"] != file_digest(image_path)):
                raise ValueError(f"HLS export does not match the frozen geometry: {tile_id}")
            with rasterio.open(image_path) as dataset:
                array, image_valid = read_export(dataset, candidate)
            district = districts[candidate["country"], candidate["district"]]
            target, wooded = reference_tile(candidate, district)
            target[~image_valid] = IGNORE
            valid = int((target != IGNORE).sum())
            if valid < district["fraction"] * SIZE**2:
                absent.append(tile_id)
                continue
            wooded &= target != IGNORE
            path = directory / "tiles" / f"{tile_id}.npz"
            atomic_write(path, lambda stream: np.savez_compressed(
                stream, reflectance=array[:6] * 10_000.0, image_valid=image_valid,
                target=target, wooded=wooded))
            forest = int((target == 1).sum())
            rows.append({**candidate, "valid_pixels": valid, "forest_pixels": forest,
                         "forest_fraction": forest / valid, "sha256": file_digest(path)})
        if any(r["country"] == "KP" for r in pending):
            raise ValueError(f"{len(pending)} requested exports are pending, including KP")
        if any(r["country"] == "NP" for r in pending):
            if not any(r["country"] == "KP" for r in rows):
                raise ValueError(f"{len(pending)} requested Nepal exports are pending")
            rows = [r for r in rows if r["country"] == "KP"]
        active = {k: d for k, d in districts.items() if k[0] == "KP" or any(r["country"] == "NP" for r in rows)}
        if any(r["country"] == "NP" for r in recipe["export_tiles"]) and not ("NP" in {r["country"] for r in rows}) and not pending:
            raise ValueError("No eligible Nepal tiles after HLS masking")
        needs_support(rows, active)
        n, plans = make_plans(rows, active)
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: r["tile_id"]))
    atomic_write(directory / "tiles.csv", lambda stream: stream.write(table.getvalue().encode("utf-8")))
    cohorts = {country: sorted(r["tile_id"] for r in rows if r["country"] == country and r["split"] == "test")
               for country in GRID_CRS}
    manifest = {"seed": SEED, "n": n, "provisional": not {"K", "N"} <= plans.keys(), "plans": plans,
                "test": cohorts, "tiles": {row["tile_id"]: row for row in rows},
                "references": recipe["reference_fingerprints"], "missing_kp_districts": spec.get("missing_kp_districts", {}),
                "rejected_hls_support": sorted(absent), "pending_exports": [r["tile_id"] for r in pending]}
    write_json(manifest_path, manifest)
    print(f"Frozen {len(rows)} tiles, N={n}, provisional={manifest['provisional']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("discover", "pack"))
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=OUTPUT / "candidates.json")
    parser.add_argument("--exports", type=Path, default=OUTPUT / "hls")
    parser.add_argument("--output", type=Path, default=OUTPUT / "study")
    parser.add_argument("--reserve-per-district", type=int, default=0)
    args = parser.parse_args()
    if args.reserve_per_district < 0:
        parser.error("Reserve count must be nonnegative")
    if args.action == "discover":
        discover(args.references, args.candidates, args.reserve_per_district)
    else:
        pack(args.references, args.candidates, args.exports, args.output)


if __name__ == "__main__":
    main()
