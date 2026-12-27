"""Read-only probes of the six models on the frozen geographic test splits."""

from collections import defaultdict
from itertools import product

import numpy as np
from scipy.ndimage import binary_dilation

from .archive_matrix import MATRIX, PILOT
from .matrix_report import NAMES, paired, percent, points
from .protocol import FOLDS, IGNORE, OUTPUT, atomic_write, confusion, read_json, write_json


MODELS = {**NAMES, "vmamba": "VMamba-Tiny"}
DESTINATION = OUTPUT / "diagnostic-probes"
BINS = 1000
THRESHOLDS = np.linspace(0.05, 0.95, 91)


def score_dir(model, setup, country):
    if model != "vmamba":
        return MATRIX / "evaluation" / setup / model / country
    directory = "vmamba-pilot" if setup in ("K", "N", "K-A") else "vmamba-matrix"
    return OUTPUT / directory / "evaluation" / setup / country


def edge_band(labels):
    """Expand known four-neighbour forest/non-forest transitions by two grid steps."""
    labels = labels.astype(np.int16)
    vertical = np.abs(np.diff(labels, axis=0)) == 1
    horizontal = np.abs(np.diff(labels, axis=1)) == 1
    edge = np.zeros(labels.shape, dtype=bool)
    edge[1:] |= vertical
    edge[:-1] |= vertical
    edge[:, 1:] |= horizontal
    edge[:, :-1] |= horizontal
    return binary_dilation(edge, iterations=2, mask=labels != IGNORE)


def collect(country, root, manifest, local, foreign):
    ids = manifest["plans"][local]["test"]
    plans = {"local": (local, ids), "foreign": (foreign, ids)}
    if country == "KP":
        plans.update({f"K-{group}": (f"K-{group}", manifest["plans"][f"K-{group}"]["test"])
                      for group in FOLDS})
    totals = defaultdict(lambda: {"counts": np.zeros((3, 2, 2), dtype=np.int64),
                                  "hist": np.zeros((2, BINS + 1), dtype=np.int64),
                                  "squared_error": 0.0})
    indexes = {}
    for model, (condition, (setup, tiles)) in product(MODELS, plans.items()):
        folder = score_dir(model, setup, country)
        saved = read_json(folder / "counts.json")["tiles"]
        if saved.keys() != set(tiles):
            raise ValueError(f"{folder}: frozen cohort changed")
        indexes[model, condition] = folder, saved
    for tile in ids:
        row = manifest["tiles"][tile]
        with np.load(root / "tiles" / f"{tile}.npz", allow_pickle=False) as source:
            target = source["target"]
        if not np.isin(target, (0, 1, IGNORE)).all():
            raise ValueError(f"{tile}: invalid label code")
        edge = edge_band(target)
        label_masks = [(target == label, (target == label) & edge) for label in (0, 1)]
        for (model, condition), (folder, saved) in indexes.items():
            if tile not in saved:
                continue
            with np.load(folder / "predictions" / f"{tile}.npz", allow_pickle=False) as pred:
                if pred["tile_id"].item() != tile:
                    raise ValueError(f"{folder}: unexpected prediction tile")
                probability = pred["probability"]
            if confusion(target, probability) != saved[tile]["all"]:
                raise ValueError(f"{folder}: saved confusion differs for {tile}")
            role = "held" if condition.startswith("K-") else condition
            record = totals[model, role, row["district"]]
            for label, (mask, boundary_mask) in enumerate(label_masks):
                p = probability[mask].astype(np.float64)
                called = p >= 0.5
                called_edge = called[boundary_mask[mask]]
                all_counts = np.array([p.size - called.sum(), called.sum()])
                edge_counts = np.array([called_edge.size - called_edge.sum(), called_edge.sum()])
                record["counts"][:, label] += (all_counts, edge_counts, all_counts - edge_counts)
                record["hist"][label] += np.bincount((p * BINS).astype(int), minlength=BINS + 1)
                record["squared_error"] += np.square(p - label).sum()
    return totals


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def mean(values):
    defined = [value for value in values if value is not None]
    return float(np.mean(defined)) if defined else None


def counts_metrics(confusion_matrix):
    tn, fp, fn, tp = (int(n) for n in confusion_matrix.flat)
    return {"iou": ratio(tp, tp + fp + fn), "recall": ratio(tp, tp + fn),
            "fpr": ratio(fp, fp + tn)}


def summarize(totals):
    grouped = defaultdict(dict)
    for (model, condition, district), record in totals.items():
        grouped[model, condition][district] = record
    output = {model: {} for model in MODELS}
    for (model, condition), records in grouped.items():
        district = {}
        thresholds = np.rint(THRESHOLDS * BINS).astype(int)
        for name, row in records.items():
            scores = {key: counts_metrics(counts)
                      for key, counts in zip(("all", "edge", "interior"), row["counts"])}
            negative, positive = row["hist"]
            rankings = np.cumsum(negative) - negative / 2
            cumulative = np.cumsum(row["hist"][:, ::-1], axis=1)[:, ::-1]
            fp, tp = cumulative[:, thresholds]
            scores["auroc"] = ratio(np.dot(positive, rankings), positive.sum() * negative.sum())
            scores["brier"] = ratio(row["squared_error"], row["counts"][0].sum())
            scores["curve"] = [ratio(t, positive.sum() + f) for t, f in zip(tp, fp)]
            district[name] = scores
        curve = [mean(values) for values in zip(*(row["curve"] for row in district.values()))]
        best = max((i for i, value in enumerate(curve) if value is not None), key=curve.__getitem__)
        metrics = {scope: {k: mean(row[scope][k] for row in district.values())
                           for k in ("iou", "recall", "fpr")} for scope in ("all", "edge", "interior")}
        support = sum(row["counts"] for row in records.values())
        output[model][condition] = {**metrics, "districts": district, "support": support.tolist(),
                                    "auroc": mean(row["auroc"] for row in district.values()),
                                    "brier": mean(row["brier"] for row in district.values()),
                                    "oracle": {"threshold": float(THRESHOLDS[best]), "iou": curve[best]},
                                    "curve": curve}
    return output


def proposal_scores():
    result = {}
    for model in MODELS:
        pooled = read_json(score_dir(model, "K", "KP") / "counts.json")["tiles"]
        result[model] = {}
        for group in FOLDS:
            held = read_json(score_dir(model, f"K-{group}", "KP") / "counts.json")["tiles"]
            within, unseen = paired({t: row for t, row in pooled.items() if row["region"] == group}, held)
            result[model][group] = {"within": within, "held": unseen, "loss": within - unseen}
    return result


def report(targets, regions):
    lines = ["# Forest segmentation diagnostic probes", "",
             "Six frozen systems, paired test pixels, and source-selected checkpoints.", "",
             "## Proposal metrics for Prithvi versus U-Net", "",
             "| KP group | Prithvi loss (pp) | U-Net loss (pp) | Transfer advantage A (pp) | Deployment advantage B (pp) |",
             "|---|---:|---:|---:|---:|"]
    advantages = []
    for group in FOLDS:
        p, u = regions["prithvi"][group], regions["unet"][group]
        values = p["loss"], u["loss"], u["loss"] - p["loss"], p["held"] - u["held"]
        advantages.append(values)
        lines.append(f"| {group} | " + " | ".join(map(points, values)) + " |")
    lines.append("| Mean | " + " | ".join(map(points, np.mean(advantages, axis=0))) + " |")
    a, b = np.array(advantages)[:, 2:].T
    lines.extend(["", f"Prithvi lost less in {int((a > 0).sum())}/5 groups "
                  f"(A range {points(a.min())} to {points(a.max())} pp) and scored higher when held out "
                  f"in {int((b > 0).sum())}/5 (B range {points(b.min())} to {points(b.max())} pp). "
                  "The joint hypothesis required positive means for both.", ""])
    for country, title in (("KP", "KP test target"), ("NP", "Nepal test target")):
        lines.extend([f"## {title}", "",
                      "| Model | Training | IoU at 0.5 | Recall | False-positive rate | AUROC | Brier | Target oracle IoU | Oracle threshold | Edge IoU | Interior IoU |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for model, conditions in targets[country].items():
            for condition, measures in conditions.items():
                main, oracle = measures["all"], measures["oracle"]
                values = [percent(main[k]) for k in ("iou", "recall", "fpr")]
                values.extend([percent(measures["auroc"]), f"{measures['brier']:.3f}",
                               percent(oracle["iou"]), f"{oracle['threshold']:.2f}",
                               percent(measures["edge"]["iou"]), percent(measures["interior"]["iou"])])
                lines.append(f"| {MODELS[model]} | {condition.capitalize()} | " + " | ".join(values) + " |")
        support = np.array(targets[country]["unet"]["local"]["support"]).sum(axis=2)
        lines.extend(["", f"Edge support: {support[1, 1]:,} forest and {support[1, 0]:,} non-forest pixels. "
                      f"Interior support: {support[2, 1]:,} forest and {support[2, 0]:,} non-forest pixels.", ""])
    lines.extend([
        "## Reading the probes", "",
        "- The diagnostic tables weight districts equally. The stitched KP holdouts in this table "
        "use district weights, and the primary proposal table weights each region equally.",
        "- The target oracle fits one threshold per model and condition over 0.05–0.95 using target labels. "
        "Treat its headroom as exploratory. Select deployment thresholds using source validation.",
        "- AUROC uses 0.001 probability bins. Brier is the mean squared probability error. "
        "Each metric averages districts where it is defined.",
        "- Edge slices use known four-neighbour reference transitions expanded by two grid steps. "
        "Transitions into ignored pixels do not count as forest edges. Edge and interior also differ in class mix.",
        "- SRTM elevation and Copernicus forest context require verified spatial alignment. "
        "KP archive tile footprints are still unavailable.",
    ])
    atomic_write(DESTINATION / "PROBE_REPORT.md",
                 lambda stream: stream.write(("\n".join(lines) + "\n").encode("utf-8")))


def main():
    kp, nepal = read_json(MATRIX / "manifest.json"), read_json(PILOT)
    targets = {country: summarize(collect(country, root, manifest, local, foreign))
               for country, root, manifest, local, foreign in
               (("KP", MATRIX, kp, "K", "N"), ("NP", PILOT.parent, nepal, "N", "K"))}
    regions = proposal_scores()
    write_json(DESTINATION / "results.json", {"targets": targets, "regional": regions,
                                            "threshold_grid": THRESHOLDS.tolist()})
    report(targets, regions)
    print(DESTINATION / "PROBE_REPORT.md")


if __name__ == "__main__":
    main()
