"""Frozen Nepal grid and AlphaEarth embedding export provenance."""

from pathlib import Path

from .protocol import OUTPUT, digest, file_digest, read_json


NEPAL = OUTPUT / "nepal-2022-pilot" / "manifest.json"
DIRECTORY = OUTPUT / "alphaearth-linear-svm"
EXPORTS = DIRECTORY / "embeddings"
YEAR = 2022
BANDS = tuple(f"A{i:02d}" for i in range(64))
COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
SCALE = 32767
SENTINEL = -32768
RECIPE = {"collection": COLLECTION, "year": YEAR, "bands": BANDS, "scale": SCALE,
          "reduce": "native vector mean on exact Nepal 30 m grid, then L2 normalize at scoring",
          "nodata": SENTINEL, "attribution": "The AlphaEarth Foundations Satellite Embedding dataset "
          "is produced by Google and Google DeepMind."}


def frozen_data():
    manifest = read_json(NEPAL)
    plans = manifest["plans"]["N"]
    ids = [tile for role in ("train", "validation", "test") for tile in plans[role]]
    if (len(ids) != len(set(ids)) or sorted(plans["test"]) != sorted(manifest["test"]["NP"])
            or any(manifest["tiles"][tile]["year"] != YEAR for tile in ids)):
        raise ValueError("The Nepal study split or year changed")
    return manifest, plans


def export_signature():
    return digest({"recipe": RECIPE, "manifest": file_digest(NEPAL),
                   "exporter": file_digest(Path(__file__).with_name("alphaearth_export.py"))})


def signature_for(signature, tile):
    return digest({"export": signature, "tile": tile})
