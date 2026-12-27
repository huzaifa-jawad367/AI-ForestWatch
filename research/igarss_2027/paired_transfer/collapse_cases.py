"""Inspect two near-zero Forest IoU cases on the exact saved KP test targets."""

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Patch

from .archive_matrix import MATRIX
from .diagnostic_probes import score_dir
from .matrix_report import percent, points
from .protocol import IGNORE, OUTPUT, confusion, iou, read_json, write_json


OUT = OUTPUT / "collapse-cases"
PALETTE = np.array([(247, 246, 234), (209, 139, 42), (174, 53, 128), (25, 95, 77), (141, 148, 149)])
KEYS = ("tn", "fp", "fn", "tp")
THRESHOLDS = np.r_[0.01, np.linspace(0.05, 0.95, 91)]


def fraction(num, den):
    return float(num / den) if den else None


def details(matrix):
    tn, fp, fn, tp = map(int, matrix)
    valid, reference, predicted = tn + fp + fn + tp, tp + fn, tp + fp
    return {"valid": valid, "reference_forest": reference, "predicted_forest": predicted,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "iou": fraction(tp, tp + fp + fn), "recall": fraction(tp, reference),
            "precision": fraction(tp, predicted), "fpr": fraction(fp, tn + fp),
            "accuracy": fraction(tn + tp, valid)}


def pair_inputs(model, shifted, ids):
    paths = [score_dir(model, setup, "KP") for setup in ("K", shifted)]
    indexes = [read_json(path / "counts.json")["tiles"] for path in paths]
    if set(indexes[1]) != set(ids) or not set(ids) <= set(indexes[0]):
        raise ValueError(f"{model}: scores and split membership differ")
    return paths, indexes


def probabilities(path, tile, reference, index):
    with np.load(path / "predictions" / f"{tile}.npz", allow_pickle=False) as data:
        if data["tile_id"].item() != tile:
            raise ValueError(f"{tile}: mask belongs to another tile")
        values = data["probability"]
    if confusion(reference, values) != index[tile]["all"]:
        raise ValueError(f"{tile}: counts differ from saved evaluation")
    return values


def cases(model, shifted, manifest):
    ids = manifest["plans"]["K" if shifted == "N" else shifted]["test"]
    paths, indexes = pair_inputs(model, shifted, ids)
    per_district = defaultdict(lambda: np.zeros((2, 4), dtype=np.int64))
    random = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    sweeps = defaultdict(lambda: np.zeros((2, len(THRESHOLDS)), dtype=np.int64))
    rng = np.random.default_rng(42)
    samples = {}
    tile_rows = []
    score_groups = [[], []]
    for tile in ids:
        with np.load(MATRIX / "tiles" / f"{tile}.npz", allow_pickle=False) as source:
            labels = source["target"]
        district = manifest["tiles"][tile]["district"]
        a, b = (probabilities(path, tile, labels, index) for path, index in zip(paths, indexes))
        known = labels != IGNORE
        scores = [index[tile]["all"] for index in indexes]
        per_district[district] += [[score[k] for k in KEYS] for score in scores]
        random[district] += list(confusion(labels, rng.random(labels.shape)).values())
        for i, cls in enumerate((labels == 0, labels == 1)):
            values = np.sort(b[cls])
            score_groups[i].append(values)
            sweeps[district][i] += len(values) - np.searchsorted(values, THRESHOLDS.astype(values.dtype))
        reference_share = float((labels == 1).sum() / known.sum())
        if reference_share >= 0.05:
            gap = iou(scores[0]) - iou(scores[1])
            if district not in samples or gap > samples[district][0]:
                samples[district] = (gap, tile)
        tile_rows.append({"id": tile, "district": district, "reference_share": reference_share,
                          "local": scores[0], "shifted": scores[1]})
    district_rows = {d: [details(row) for row in counts] for d, counts in per_district.items()}
    pooled = [details(row) for row in sum(per_district.values())]
    macro = [{key: float(np.mean([row[i][key] for row in district_rows.values()
                                 if row[i][key] is not None]))
              for key in ("iou", "recall", "precision", "fpr", "accuracy")} for i in range(2)]
    district_curves = []
    for d, preds in sweeps.items():
        fp, tp = preds
        denominator = district_rows[d][1]["reference_forest"] + fp
        district_curves.append(np.divide(tp, denominator, where=denominator > 0,
                                         out=np.full(denominator.shape, np.nan)))
    curve = np.nanmean(district_curves, axis=0)
    best = int(np.nanargmax(curve))
    spread = [np.percentile(np.concatenate(scores), [50, 90, 99, 99.9]).tolist() for scores in score_groups]
    examples = [tile for _, tile in sorted(samples.values(), reverse=True)[:3]]
    return {
        "districts": district_rows, "pooled": pooled, "macro": macro, "tiles": tile_rows,
        "random_iou": float(np.mean([details(row)["iou"] for row in random.values()])),
        "all_nonforest_iou": 0.0,
        "forest_tiles": sum(tile["reference_share"] > 0 for tile in tile_rows),
        "zero_calls_on_forest_tiles": sum(t["reference_share"] > 0 and t["shifted"]["tp"] + t["shifted"]["fp"] == 0
                                         for t in tile_rows),
        "zero_tp_on_forest_tiles": sum(t["reference_share"] > 0 and t["shifted"]["tp"] == 0 for t in tile_rows),
        "quantiles": spread, "oracle": [float(THRESHOLDS[best]), float(curve[best])],
        "examples": examples,
    }


def figure(name, model, shifted, data, filename):
    paths, indexes = pair_inputs(model, shifted, [t["id"] for t in data["tiles"]])
    figure, axes = plt.subplots(len(data["examples"]), 5, figsize=(11.8, 7.8), facecolor="#F8F7F0")
    figure.subplots_adjust(left=.10, right=.98, top=.86, bottom=.13, hspace=.16, wspace=.13)
    figure.suptitle(name, color="#142820", fontsize=21, fontweight="bold", y=.988)
    figure.text(.5, .934, "KP 2015 fixed test tiles   /   Error maps at a forest probability of 0.5",
                ha="center", color="#455B50", fontsize=11)
    label = "KP excluding A" if shifted == "K-A" else "Nepal-trained"
    for axis, title in zip(axes[0], ("Landsat RGB", "Forest reference", "Pooled KP trained",
                                     label, "Shifted forest score")):
        axis.set_title(title, fontsize=10, color="#142820", fontweight="bold")
    for row, tile in zip(axes, data["examples"]):
        with np.load(MATRIX / "tiles" / f"{tile}.npz", allow_pickle=False) as pack:
            rgb = pack["reflectance"][[2, 1, 0]].transpose(1, 2, 0)
            display = np.clip((rgb - 100) / 3300, 0, 1) ** .65
            display[~pack["image_valid"]] = PALETTE[4] / 255
            target = pack["target"]
        a, b = (probabilities(path, tile, target, index) for path, index in zip(paths, indexes))
        known = target != IGNORE
        reference = PALETTE[np.where(known, 3 * target, 4)]
        overlays = [PALETTE[np.where(known, 2 * (target == 1) + (value >= .5), 4)] for value in (a, b)]
        for axis, pixels in zip(row[:4], (display, reference, *overlays)):
            axis.imshow(pixels, interpolation="nearest")
        cmap = plt.get_cmap("viridis").with_extremes(bad="#8D9495")
        row[-1].imshow(np.ma.array(b, mask=~known), norm=Normalize(0, 1), cmap=cmap, interpolation="nearest")
        district, _, suffix = tile.removeprefix("KP-").rsplit("_", 2)
        row[0].set_ylabel(district.replace("_", " ").title() + "\nTile " + suffix, fontsize=9)
        for axis in row:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        for axis, index in zip(row[2:4], indexes):
            score = iou(index[tile]["all"])
            axis.set_xlabel(f"Forest IoU {percent(score)}", fontsize=9)
    patches = [Patch(facecolor=rgb / 255, edgecolor="#697770", label=label)
               for rgb, label in zip(PALETTE, ("Correct non-forest", "False forest", "Missed forest",
                                               "Correct forest", "Ignored"))]
    figure.legend(handles=patches, loc="lower left", bbox_to_anchor=(.10, .065), ncols=5, fontsize=8, frameon=False)
    bar = figure.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap="viridis"),
                          cax=figure.add_axes([.816, .079, .145, .014]), orientation="horizontal", ticks=[0, .5, 1])
    bar.ax.tick_params(labelsize=8)
    figure.text(.10, .033, "Selected high-loss tiles from distinct districts. Full-cohort metrics are reported separately.",
                color="#455B50", fontsize=9)
    figure.savefig(OUT / filename, dpi=150)
    plt.close(figure)


def main():
    manifest = read_json(MATRIX / "manifest.json")
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for key, model, setup, title in (
            ("group-a", "unet-mff-se", "K-A", "U-Net+MFF+SE misses forest when Group A is held out"),
            ("nepal-to-kp", "unet-se", "N", "Nepal-trained U-Net+SE rarely calls forest in KP")):
        result[key] = cases(model, setup, manifest)
        figure(title, model, setup, result[key], f"{key}.png")
    write_json(OUT / "results.json", result)
    for name, row in result.items():
        print(name, {k: row[k] for k in ("macro", "pooled", "random_iou", "oracle", "quantiles",
                                         "forest_tiles", "zero_calls_on_forest_tiles",
                                         "zero_tp_on_forest_tiles", "examples")}, flush=True)
        print({d: (round(v[0]["iou"] * 100, 2), round(v[1]["iou"] * 100, 2))
               for d, v in row["districts"].items()}, flush=True)


if __name__ == "__main__":
    main()
