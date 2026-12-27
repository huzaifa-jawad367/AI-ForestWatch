"""Train a linear SVM on Nepal AlphaEarth embeddings and score the locked test tiles."""

from collections import defaultdict

import numpy as np
import sklearn
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .alphaearth_protocol import (BANDS, DIRECTORY, EXPORTS, NEPAL, RECIPE, SCALE, SENTINEL,
                                  export_signature, frozen_data, signature_for)
from .matrix_report import NAMES, percent
from .protocol import IGNORE, OUTPUT, SEED, SIZE, atomic_write, confusion, file_digest, read_json, write_json


PER_TILE = 4096
REGULARIZATION = (0.0001, 0.001, 0.01, 0.1, 1.0)
KEYS = ("tn", "fp", "fn", "tp")
BASELINE = OUTPUT / "vmamba-matrix" / "results.json"


def load_tile(tile, meta, signature):
    path = EXPORTS / f"{tile}.npz"
    record = read_json(path.with_suffix(".json"))
    if record["binding"] != signature_for(signature, meta) or record["sha256"] != file_digest(path):
        raise ValueError(f"{tile}: embedding provenance mismatch")
    reference = NEPAL.parent / "tiles" / f"{tile}.npz"
    if file_digest(reference) != meta["sha256"]:
        raise ValueError(f"{tile}: frozen reference changed")
    with np.load(reference, allow_pickle=False) as arrays:
        target, wooded = arrays["target"], arrays["wooded"]
    with np.load(path, allow_pickle=False) as arrays:
        packed = arrays["embedding"]
        if arrays["tile_id"].item() != tile or packed.dtype != np.int16 or packed.shape != (len(BANDS), SIZE, SIZE):
            raise ValueError(f"{tile}: malformed embedding cache")
    valid = target != IGNORE
    if (packed[:, valid] == SENTINEL).any():
        raise ValueError(f"{tile}: embeddings miss original reference pixels")
    vectors = packed.transpose(1, 2, 0)[valid].astype(np.float32) / SCALE
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms < 1e-6).any():
        raise ValueError(f"{tile}: valid embedding with zero norm")
    return vectors / norms, target, wooded


def aggregate(rows, variant):
    district = defaultdict(lambda: np.zeros(len(KEYS), dtype=np.int64))
    for row in rows.values():
        district[row["district"]] += [row[variant][k] for k in KEYS]
    per_district = {}
    for name, (tn, fp, fn, tp) in district.items():
        metrics = {
            "iou": (tp, tp + fp + fn), "precision": (tp, tp + fp), "recall": (tp, tp + fn),
            "accuracy": (tp + tn, tp + tn + fp + fn), "fpr": (fp, fp + tn),
        }
        per_district[name] = {k: float(num / den) if den else None for k, (num, den) in metrics.items()}
    macro = {k: float(np.mean([v[k] for v in per_district.values() if v[k] is not None]))
             for k in next(iter(per_district.values()))}
    return {"macro": macro, "districts": per_district}


def score(model, data, tiles, threshold, prediction_dir=None):
    rows = {}
    for item, (vectors, target, wooded) in data.items():
        valid = target != IGNORE
        margin = np.full(target.shape, np.nan, dtype=np.float32)
        margin[valid] = model.decision_function(vectors)
        prediction = (margin >= threshold).astype(np.float32)
        rows[item] = {"district": tiles[item]["district"], "all": confusion(target, prediction),
                      "no_wooded": confusion(np.where(wooded, IGNORE, target), prediction)}
        if prediction_dir is not None:
            atomic_write(prediction_dir / f"{item}.npz",
                         lambda stream: np.savez_compressed(stream, tile_id=item, margin=margin))
    return rows


def main():
    manifest, plans = frozen_data()
    signature = export_signature()
    tiles = manifest["tiles"]
    rng = np.random.default_rng(SEED)
    features, labels = [], []
    for tile in plans["train"]:
        vectors, target, _ = load_tile(tile, tiles[tile], signature)
        subset = rng.choice(len(vectors), min(len(vectors), PER_TILE), replace=False)
        features.append(vectors[subset])
        labels.append(target[target != IGNORE][subset])
    x, y = np.concatenate(features), np.concatenate(labels)
    del features, labels
    sample_count = len(y)
    print(f"Training pool: {sample_count:,} sampled pixels on {len(plans['train'])} tiles", flush=True)
    validation = {tile: load_tile(tile, tiles[tile], signature) for tile in plans["validation"]}
    trials, best_model = [], None
    for c in REGULARIZATION:
        model = LinearSVC(C=c, dual=False, max_iter=5000, tol=1e-5, random_state=SEED)
        with threadpool_limits(limits=4):
            model.fit(x, y)
            val_rows = score(model, validation, tiles, 0)
        if model.n_iter_ >= model.max_iter:
            raise ValueError(f"Linear SVM did not converge at C={c}")
        metric = aggregate(val_rows, "all")["macro"]["iou"]
        if not trials or metric > max(t["validation_iou"] for t in trials):
            best_model = model
        trials.append({"C": c, "validation_iou": metric, "iterations": int(model.n_iter_)})
        print(f"C={c:g}: validation Forest IoU {percent(metric)}", flush=True)
    del validation, x, y
    selected = max(trials, key=lambda t: t["validation_iou"])
    test = {tile: load_tile(tile, tiles[tile], signature) for tile in plans["test"]}
    with threadpool_limits(limits=4):
        rows = score(best_model, test, tiles, 0, DIRECTORY / "predictions")
    evaluation = {variant: aggregate(rows, variant) for variant in ("all", "no_wooded")}
    payload = {"export_signature": signature, "split_sha256": file_digest(NEPAL), "seed": SEED,
               "training_tiles": len(plans["train"]), "training_sampling_cap_per_tile": PER_TILE,
               "training_pixels": sample_count,
               "regularization_trials": trials, "selected": selected, "sklearn": sklearn.__version__,
               "coef": best_model.coef_.tolist(), "intercept": best_model.intercept_.tolist(),
               "test": evaluation, "test_counts": rows, "threshold": 0}
    write_json(DIRECTORY / "results.json", payload)
    report(payload, plans)
    print(f"Test Forest IoU {percent(evaluation['all']['macro']['iou'])}", flush=True)


def report(payload, plans):
    comparisons = read_json(BASELINE)["external"]
    metrics = payload["test"]["all"]["macro"]
    names = {**NAMES, "vmamba": "VMamba-Tiny"}
    lines = ["# AlphaEarth Foundations plus linear SVM · western Nepal 2022", "",
             RECIPE["attribution"], "",
             f"2022 annual 10 m embeddings were averaged on the fixed 30 m grid and normalized to unit "
             f"length. The model trained on {payload['training_pixels']:,} randomly selected labeled pixels "
             f"across all {len(plans['train'])} training tiles (up to {PER_TILE:,} pixels per tile). "
             f"We selected C={payload['selected']['C']:g} on the original {len(plans['validation'])} source "
             f"validation tiles. All {len(plans['test'])} fixed test tiles and their original valid pixels "
             "were scored using the standard zero SVM margin cutoff.", "",
             "| Local Nepal model | Forest IoU |", "|---|---:|"]
    local = [(names[m], row["NP"]["all"]["local"]) for m, row in comparisons.items()]
    local.append(("AlphaEarth + linear SVM", metrics["iou"]))
    lines.extend(f"| {name} | {percent(value)} |" for name, value in sorted(local, key=lambda v: -v[1]))
    lines.extend(["", f"District-macro Forest precision **{percent(metrics['precision'])}**, recall "
                  f"**{percent(metrics['recall'])}**, accuracy **{percent(metrics['accuracy'])}**. "
                  f"Forest IoU with Other Wooded Land masked was "
                  f"**{percent(payload['test']['no_wooded']['macro']['iou'])}**.", "",
                  "AlphaEarth combines additional satellite sources and annual observations. This is a "
                  "comparison of complete mapping systems. The 2015 KP archive cannot be scored with "
                  "public AlphaEarth annual embeddings, which begin in 2017, and lacks verified tile footprints."])
    atomic_write(DIRECTORY / "BENCHMARK.md",
                 lambda stream: stream.write(("\n".join(lines) + "\n").encode("utf-8")))


if __name__ == "__main__":
    main()
