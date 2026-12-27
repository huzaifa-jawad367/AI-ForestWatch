"""Read-only audit of local AFW inputs. Outputs go to this report directory."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import pickle
import re

import numpy as np
from scipy.ndimage import distance_transform_edt
import tifffile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / "Data/AI_ForestWatch/Forest-Dataset"
BASE = ROOT / "Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree"
FOLDS = OUT.parent / "09_track_b/overnight-district-pilot/folds"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def as_csv(name, rows, fields=None):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        if fields or rows:
            writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def load(name):
    return pickle.loads((DATA / "pickle_data" / name).read_bytes(), encoding="latin1")


def group(name):
    return re.fullmatch(r"(.+)_(20\d{2})_\d+\.pkl", name).groups()


def pixel_hash(image):
    # Candidate lookup only. Every match is verified against full band arrays.
    bits = np.asarray(image, dtype=np.float32, order="C").view(np.uint32)
    hashed = bits[..., 3].astype(np.uint64) * np.uint64(0x9e3779b185ebca87)
    hashed ^= bits[..., 4].astype(np.uint64) * np.uint64(0xc2b2ae3d27d4eb4f)
    hashed ^= bits[..., 5].astype(np.uint64) * np.uint64(0x165667b19e3779f9)
    return hashed


def model_folds(frozen):
    roles = {}
    role_rows = []
    for district in ("karak", "hangu", "kohistan"):
        manifest_path = FOLDS / district / "manifest.json"
        manifest = read(manifest_path)
        plan = read(FOLDS / district / "plan.json")
        assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == plan["manifest_sha256"]
        parts = {role: block["file_ids"] for role, block in manifest["splits"].items()}
        parts["calibration"] = list(plan["calibration"])
        for role, ids in parts.items():
            assert len(ids) == len(set(ids)) == plan["source_counts"][role]
            if role != "calibration":
                windows = manifest["splits"][role]["samples"]
                assert sorted(map(tuple, windows)) == [(i, r, c) for i in range(len(ids))
                                                        for r in (0, 128) for c in (0, 128)]
            for name in ids:
                digest = (plan["calibration"][name] if role == "calibration"
                          else manifest["files"][name]["sha256"])
                assert digest == frozen["files"][name]["sha256"]
                assert (group(name)[0] == district) == (role == "test")
        assert len(set().union(*map(set, parts.values()))) == sum(map(len, parts.values()))
        assert set(parts["test"]) == {name for name in frozen["files"] if group(name)[0] == district}
        assert set(parts["train"]) == {n for n in frozen["splits"]["train"]["file_ids"]
                                       if group(n)[0] != district}
        roles[district] = {n: role for role, ids in parts.items() for n in ids}
        for role, ids in parts.items():
            role_rows.append(dict(protocol=district, role=role, sources=len(ids)))
    return roles, role_rows


def audit_datamaps(frozen):
    assignments, summaries = {}, []
    for directory in ("temp_split_seed42_leakfree", "temp_split_seed42"):
        membership = {}
        root = DATA / directory
        with (root / "split_membership.csv").open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                assert row["filename"] not in membership
                membership[row["filename"]] = row["split"]
        assert set(membership) == set(frozen["files"])
        for role in ("train", "val", "test"):
            source_paths, windows = pickle.loads((root / f"{role}_datamap.pkl").read_bytes(),
                                                 encoding="latin1")
            sources = [Path(path.replace(chr(92), "/")).name for path in source_paths]
            assert len(sources) == len(set(sources))
            assert set(sources) == {name for name, assigned in membership.items() if assigned == role}
            if directory.endswith("leakfree"):
                assert sources == frozen["splits"][role]["file_ids"]
            coords = {(Path(path.replace(chr(92), "/")).name, r, c) for path, r, c in windows}
            origins = range(0, 128, 8) if role == "train" else (0,)
            assert len(coords) == len(windows)
            assert coords == {(name, r, c) for name in sources for r in origins for c in origins}
            if directory.endswith("leakfree"):
                assert coords == {(sources[i], r, c) for i, r, c in frozen["splits"][role]["samples"]}
            summaries.append(dict(protocol=directory, role=role, sources=len(sources), windows=len(windows)))
        assignments[directory] = membership
    return assignments, summaries


def cross_roles(a, b, assignments):
    return ";".join(f"{protocol}:{roles[a]}/{roles[b]}"
                    for protocol, roles in assignments.items()
                    if a in roles and b in roles and roles[a] != roles[b])


def exact_shift_scan(names, anchors, assignments):
    records = np.concatenate(anchors)
    records.sort(order="hash")
    # Repetitive values are poor spatial anchors. Retain only globally unique keys.
    hashes, multiplicity = np.unique(records["hash"], return_counts=True)
    records = records[np.repeat(multiplicity == 1, multiplicity)]
    keys = records["hash"].copy()
    checked, hits = set(), []
    for index, name in enumerate(names):
        image, _ = load(name)
        hashed = pixel_hash(image).ravel()
        lookup = np.searchsorted(keys, hashed)
        lookup = np.minimum(lookup, len(keys)-1)
        positions = np.flatnonzero((keys[lookup] == hashed) & (records["tile"][lookup] != index))
        votes = {}
        for flat in positions:
            record = records[lookup[flat]]
            other = int(record["tile"])
            y, x = divmod(int(flat), 256)
            dy, dx = y-int(record["row"]), x-int(record["col"])
            votes[other, dy, dx] = votes.get((other, dy, dx), 0) + 1
        for (other, dy, dx), count in votes.items():
            if count < 2 or min(256-abs(dy), 256-abs(dx)) < 32:
                continue
            pair = ((index, other, dy, dx) if index < other else (other, index, -dy, -dx))
            if pair in checked:
                continue
            checked.add(pair)
            y0, y1 = max(0, dy), min(256, 256+dy)
            x0, x1 = max(0, dx), min(256, 256+dx)
            peer, _ = load(names[other])
            left = image[y0:y1, x0:x1]
            right = peer[y0-dy:y1-dy, x0-dx:x1-dx]
            exact = np.all(left == right, axis=-1)
            informative = np.isfinite(left).all(-1) & np.any(left != 0, axis=-1)
            if informative.sum() < 1024:
                continue
            fraction = exact[informative].mean()
            if fraction >= .9:
                hits.append(dict(tile_a=name, tile_b=names[other], dy=dy, dx=dx, votes=count,
                                 overlap_height=y1-y0, overlap_width=x1-x0,
                                 informative_pixels=int(informative.sum()), equal_fraction=float(fraction),
                                 cross_roles=cross_roles(name, names[other], assignments)))
        if index % 300 == 0:
            print("Shift scan", index, len(hits), flush=True)
    return hits, dict(unique_anchors=len(keys), translations_verified=len(checked))


def raster_inventory():
    rows = []
    for path in sorted(DATA.rglob("*.tif")):
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            tags = page.tags
            rows.append(dict(path=str(path.relative_to(DATA)), shape=str(page.shape),
                             affine_tags=any(key in tags for key in ("ModelTiepointTag", "ModelTransformationTag")),
                             tiff_datetime=str(tags["DateTime"].value) if "DateTime" in tags else "",
                             filename_years=";".join(re.findall(r"20\d{2}", path.stem))))
    return rows


def main():
    frozen = read(BASE / "split_manifest.json")
    names = sorted(frozen["files"])
    assert len(names) == 1162
    assert set(names) == {p.name for p in (DATA / "pickle_data").glob("*.pkl")}
    assignments, role_rows = audit_datamaps(frozen)
    folds, fold_counts = model_folds(frozen)
    assignments.update(folds)
    ledger, anchors, signatures = [], [], []
    anchor_y, anchor_x = np.mgrid[8:256:16, 8:256:16]
    for index, name in enumerate(names):
        payload = (DATA / "pickle_data" / name).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        assert digest == frozen["files"][name]["sha256"], name
        image, mask = pickle.loads(payload, encoding="latin1")
        assert image.shape == (256, 256, 11) and mask.shape == (256, 256)
        assert np.isin(mask, (0, 1, 2)).all(), name
        finite = np.isfinite(image).all(axis=-1)
        nonzero = np.any(image != 0, axis=-1)
        district, year = group(name)
        known = mask != 0
        row = dict(source=name, district=district, filename_year=year,
                   imagery_year_verified="", reference_year_per_tile_verified="", parent_raster_verified="",
                   dtype=str(image.dtype), sha256=digest,
                   image_sha256=hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
                   mask_sha256=hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest(),
                   forest=int((mask==2).sum()), nonforest=int((mask==1).sum()),
                   unknown=int((mask==0).sum()), known_nonfinite=int((known & ~finite).sum()),
                   known_all_zero=int((known & finite & ~nonzero).sum()))
        row.update({protocol: roles.get(name, "unused") for protocol, roles in assignments.items()})
        ledger.append(row)
        valid = (finite & nonzero)[anchor_y, anchor_x]
        data = image[anchor_y, anchor_x][valid].reshape(1, -1, 11)
        records = np.empty(int(valid.sum()), dtype=[("hash","u8"),("tile","u2"),("row","u1"),("col","u1")])
        records["hash"] = pixel_hash(data).ravel()
        records["tile"] = index
        records["row"], records["col"] = anchor_y[valid], anchor_x[valid]
        anchors.append(records)
        block = np.nan_to_num(image[..., (3,4,5)], nan=0, posinf=0, neginf=0)
        block = block.reshape(16,16,16,16,3).mean((1,3), dtype=np.float64)
        block -= block.mean((0,1))
        block /= np.maximum(block.std((0,1)), 1e-12)
        signatures.append(block.ravel() / max(np.linalg.norm(block), 1e-12))
    as_csv("source_ledger.csv", ledger)
    as_csv("split_counts.csv", role_rows + [dict(**r,windows=r["sources"]*4 if r["role"]!="calibration" else "")
                                            for r in fold_counts])
    stats = []
    for protocol, roles in assignments.items():
        for district in ["ALL", *sorted({row["district"] for row in ledger})]:
            for role in sorted(set(roles.values())):
                rows = [r for r in ledger if r[protocol]==role and (district=="ALL" or r["district"]==district)]
                if rows:
                    counts = {k:sum(r[k] for r in rows) for k in ("forest","nonforest","unknown","known_nonfinite","known_all_zero")}
                    stats.append(dict(protocol=protocol,district=district,role=role,sources=len(rows),
                                      forest_tiles=sum(r["forest"]>0 for r in rows),
                                      forest_fraction=counts["forest"]/max(counts["forest"]+counts["nonforest"],1),
                                      **counts))
    as_csv("district_role_statistics.csv", stats)
    duplicate_groups = {}
    for field in ("sha256","image_sha256","mask_sha256"):
        groups = {}
        for row in ledger:
            groups.setdefault(row[field], []).append(row["source"])
        duplicate_groups[field] = [dict(sources=items, cross_roles=sorted({cross_roles(a,b,assignments)
                                                  for a,b in itertools.combinations(items,2)}-{""}))
                                   for items in groups.values() if len(items)>1]
    as_csv("raster_inventory.csv", raster_inventory())
    sig = np.asarray(signatures)
    similarity = sig @ sig.T
    candidates = []
    for a,b in zip(*np.where(np.triu(similarity >= .97, 1))):
        pair_roles = cross_roles(names[a],names[b],assignments)
        if not pair_roles:
            continue
        left,_ = load(names[a]); right,_ = load(names[b])
        keep = np.isfinite(left).all(-1) & np.isfinite(right).all(-1) & np.any(left!=0,axis=-1) & np.any(right!=0,axis=-1)
        details = []
        for band in (1,2,3,4,5,6):
            x,y = left[...,band][keep], right[...,band][keep]
            details.append(float(np.corrcoef(x,y)[0,1]) if len(x)>1 and x.std()>0 and y.std()>0 else -1.)
        candidates.append(dict(tile_a=names[a],tile_b=names[b],signature_similarity=similarity[a,b],
                               min_six_band_correlation=min(details),mean_six_band_correlation=np.mean(details),
                               common_valid_pixels=int(keep.sum()),cross_roles=pair_roles))
    as_csv("aligned_similarity_candidates.csv", sorted(candidates,key=lambda r:-r["min_six_band_correlation"]),
           ["tile_a","tile_b","signature_similarity","min_six_band_correlation","mean_six_band_correlation",
            "common_valid_pixels","cross_roles"])
    print("Verified hashes and membership for all sources. Starting shifted exact-overlap screen.", flush=True)
    shift, coverage = exact_shift_scan(names, anchors, assignments)
    as_csv("shifted_overlap_candidates.csv",shift,["tile_a","tile_b","dy","dx","votes","overlap_height",
           "overlap_width","informative_pixels","equal_fraction","cross_roles"])
    summary = dict(sources=len(names), districts=sorted({r["district"] for r in ledger}),
                   filename_years=sorted({r["filename_year"] for r in ledger}),
                   exact_duplicate_groups=duplicate_groups, aligned_candidates=len(candidates),
                   shift_hits=len(shift), shift_cross_role_hits=sum(bool(r["cross_roles"]) for r in shift),
                   **coverage)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k!="exact_duplicate_groups"},indent=2),flush=True)


if __name__ == "__main__":
    main()
