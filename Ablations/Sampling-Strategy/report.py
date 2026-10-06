"""Live and final comparisons using optimizer updates as the common x-axis."""

import csv
import json
import math
from pathlib import Path

from sampling import STRATEGIES


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def finite_values(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_values(v) for v in value]
    return value


def build_reports(output):
    output = Path(output)
    suite_path = output / "suite_status.json"
    suite_status = json.loads(suite_path.read_text()) if suite_path.exists() else {}
    selected = set(suite_status.get("strategies", STRATEGIES))
    rows, histories = [], {}
    for strategy in STRATEGIES:
        status_path = output / "runs" / strategy / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        summaries = list((output / "runs" / strategy).rglob("summary.json"))
        if len(summaries) > 1:
            raise ValueError(f"Ambiguous results for {strategy}")
        if not summaries:
            rows.append({"strategy": strategy, "status": status.get("status", "pending" if strategy in selected else "not scheduled")})
            continue
        summary = json.loads(summaries[0].read_text(encoding="utf-8"))
        best, last = summary.get("best", {}), summary.get("last", {})
        row = {"strategy": strategy, "status": status.get("status", summary["status"]),
               "best_epoch": best.get("budget_epoch"),
               "best_sampling_epoch": best.get("sampling_epoch"),
               "best_step": best.get("total_optimizer_steps"),
               "total_optimizer_steps": last.get("total_optimizer_steps"),
               "crop_exposures": last.get("crop_exposures"),
               "runtime_seconds": status.get("runtime_seconds", summary.get("runtime_seconds"))}
        metrics = ("loss", "f1_forest", "iou_forest", "mean_iou", "mean_boundary_iou",
                   "boundary_iou_forest", "gap_loss", "gap_f1_forest", "gap_iou_forest")
        for point, values in (("best", best), ("last", last)):
            for metric in metrics:
                if metric.startswith("gap_"):
                    row[f"{point}_{metric}"] = values.get(metric)
                else:
                    for phase in ("train", "val"):
                        row[f"{point}_{phase}_{metric}"] = values.get(f"{phase}_{metric}")
        rows.append(row)
        history_path = summaries[0].with_name("metrics.jsonl")
        if history_path.exists():
            history = [json.loads(line) for line in history_path.read_text().splitlines() if line]
            # A resumed failed block can have a stale row beyond its checkpoint.
            histories[strategy] = {r["total_optimizer_steps"]: r for r in history}
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    def fmt(value):
        return "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)
    columns = ["strategy", "status", "best_epoch", "best_step", "best_val_loss",
               "best_val_f1_forest", "best_val_iou_forest", "best_val_mean_iou",
               "best_val_boundary_iou_forest", "best_gap_f1_forest", "total_optimizer_steps",
               "crop_exposures", "runtime_seconds"]
    report_status = suite_status.get("status", "running")
    status_note = ("Suite interrupted at user request. Random-8 has complete validation through budget epoch 46; its resumable last checkpoint is epoch 46."
                   if report_status == "interrupted" else
                   "Live results; pending/running rows are not final conclusions.")
    lines = ["# UNet-MS sampling ablation — seed 42", "",
             f"{status_note} Best means minimum validation focal loss.", "",
             "Budget epoch = one reference epoch's optimizer updates. Loss gap = val − train; F1/IoU gaps = train − val.", "",
             "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines += ["| " + " | ".join(fmt(row.get(k)) for k in columns) + " |" for row in rows]
    if histories:
        common = set.intersection(*(set(history) for history in histories.values()))
        if common:
            step = max(common)
            lines += ["", f"Latest shared observed update budget: {step:,} steps (among {len(histories)} started strategies).",
                      "", "| strategy | step | train loss | val loss | train Forest F1 | val Forest F1 | val Forest IoU | val mIoU | val Forest Boundary IoU | F1 gap |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for strategy, history in histories.items():
                r = history[step]
                keys = ("total_optimizer_steps", "train_loss", "val_loss", "train_f1_forest",
                        "val_f1_forest", "val_iou_forest", "val_mean_iou",
                        "val_boundary_iou_forest", "gap_f1_forest")
                lines.append("| " + strategy + " | " + " | ".join(fmt(r[k]) for k in keys) + " |")
            atomic_json(output / "matched_budget.json", {"step": step, "strategies": {s: h[step] for s, h in histories.items()}})
        plot_histories(output, histories)
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def plot_histories(output, histories):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    panels = [("loss", "Focal loss"), ("f1_forest", "Forest F1"),
              ("iou_forest", "Forest IoU"), ("mean_iou", "Mean IoU"),
              ("boundary_iou_forest", "Forest Boundary IoU"), ("gap_f1_forest", "Forest F1 gap")]
    colors = dict(zip(STRATEGIES, ("#202020", "#0072b2", "#d55e00", "#009e73")))
    for ax, (metric, title) in zip(axes.flat, panels):
        for strategy, history in histories.items():
            rows = [history[s] for s in sorted(history)]
            steps = [r["total_optimizer_steps"] for r in rows]
            if metric.startswith("gap_"):
                ax.plot(steps, [r[metric] for r in rows], color=colors[strategy],
                        marker="o", markersize=3, label=strategy)
            else:
                for phase, style in (("train", "--"), ("val", "-")):
                    ax.plot(steps, [r[f"{phase}_{metric}"] for r in rows], style,
                            color=colors[strategy], marker="o", markersize=3,
                            label=f"{strategy} {phase}")
        ax.set_title(title)
        ax.set_xlabel("Optimizer updates")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("UNet-MS sampling strategies, seed 42 (solid: validation; dashed: training)")
    fig.savefig(output / "curves.png", dpi=160)
    plt.close(fig)
