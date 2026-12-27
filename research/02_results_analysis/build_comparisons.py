"""Derive retrospective tables from registered runs without running inference."""
import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
csv.field_size_limit(10_000_000)
with (OUT.parent / "01_experiment_registry/experiment_registry.csv").open(encoding="utf8", newline="") as handle:
    registry = list(csv.DictReader(handle))
for run in registry:
    run["results"] = json.loads(run["quantitative_results"])
docs = {int(p.name.split("-")[0]):p for p in (ROOT/"Docs").glob("[0-9]*-*.md")}

def cohort(phase, kinds=("training_run",)):
    return [r for r in registry if r["phase_id"] == f"P{phase:02}" and r["record_type"] in kinds]

def evidence(phases, chapters, names=None):
    runs = [r for i in phases for r in cohort(i, ("training_run","diagnostic_attempt","planned_or_config_only","historical_checkpoint_only"))
            if (names is None and r["record_type"]=="training_run") or (names is not None and r["run_name"] in names and r["record_type"]!="planned_or_config_only")]
    assert runs, (phases, chapters, names)
    return "Evidence: " + ", ".join(dict.fromkeys(r["experiment_id"] for r in runs)) + ". " + " · ".join(f"[Doc {n}](../../Docs/{docs[n].name})" for n in chapters)

def metric(run, filename, split=None, policy=None):
    found=[e["metrics"] for e in run["results"] if Path(e["source"]).name==filename
           and (split is None or e.get("split")==split) and (policy is None or e.get("policy")==policy)]
    assert len(found)==1, (run["run_name"],filename,split,policy,len(found))
    return found[0]

def table(header, rows):
    return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join(["---"]*len(header))+" |"]+["| "+" | ".join(map(str,r))+" |" for r in rows])

def pct(value):return f"{100*float(value):.2f}"
def delta(value,baseline):return f"{100*(float(value)-float(baseline)):+.2f}"
def save(name, body):(OUT/name).write_text(body.strip()+"\n",encoding="utf8")

def performance():
    sections=["# Performance analysis", """## Reading the tables

Scores are percentages unless marked as loss or steps. Differences are in percentage points (pp) against the listed baseline. Mean ± sample SD describes the recorded seed variation. The cohorts differ in training and evaluation protocol, so they do not form a common leaderboard. Run IDs identify the training run and the adjacent source references identify checkpoint and evaluation policy."""]
    small=sorted(cohort(7)+cohort(8),key=lambda r:-float(r["learning_rate"]))
    baseline=next(metric(r,"summary.json",policy="saved_best") for r in small if r["run_name"]=="lr-3e-4")
    rows=[]
    for r in small:
        m=metric(r,"summary.json",policy="saved_best")
        rows.append((r["experiment_id"],r["run_name"],f'{float(m["val_common_unweighted_focal_loss"]):.6f}',*(pct(m[k]) for k in ("val_precision_forest","val_recall_forest","val_f1_forest","val_iou_forest","val_mean_iou")),delta(m["val_iou_forest"],baseline["val_iou_forest"])))
    sections+=["## Small dataset LR and weighting\n\nDense stride-8 validation, 2,360 updates for every selected row. W0 and W1 used their own objective for checkpoint selection. The loss column uses the common unweighted calculation.",table(["ID","Trial","Common loss","Forest P","Forest R","Forest F1","Forest IoU","mIoU","Δ Forest IoU vs W0 3e-4"],rows),evidence([7,8],[9,10])]
    rows=[]
    for r in cohort(4):
        m=metric(r,"summary.json",policy="saved_best")
        rows.append((r["experiment_id"],r["run_name"],m["budget_epoch"],r["optimizer_updates_observed"],pct(m["val_iou_forest"]),pct(m["val_f1_forest"])))
    sections+=["## Small dataset sampling\n\nMinimum-loss checkpoints occur at different budgets. The late matched-budget snapshot at step 108,560 is the appropriate comparison for persistence of the gap.",table(["ID","Sampler","Selected epoch","Total updates","Forest IoU","Forest F1"],rows),table(["Sampler","Train F1 at 108,560","Val F1 at 108,560","Gap (pp)"],[("Random-32","88.76","48.81","39.95"),("Random-16","88.92","47.61","41.31"),("Random-8","89.00","49.47","39.53")]),evidence([4],[5])]
    early_rows=[]
    for r in cohort(11):
        for criterion, observed, saved in (
            ("Loss","observed_min_loss","best_val_loss"),
            ("Forest IoU","observed_max_forest_iou","best_val_forest_iou"),
            ("mIoU","observed_max_miou","best_val_miou"),
        ):
            val=metric(r,"validation_metrics.csv","val",observed)
            test=metric(r,"test_results.csv","test",saved)
            assert int(float(val["global_step"]))==int(float(test["global_step"]))
            early_rows.append((r["experiment_id"],r["run_name"],criterion,int(float(val["global_step"])),
                               pct(val["iou_forest"]),pct(val["mean_iou"]),
                               pct(test["iou_forest"]),pct(test["mean_iou"])))
    sections += ["## Experiment A early checkpoint timing\n\nBoth Random-16 runs reached 5,000 updates. Validation and descriptive test each covered 37 source tiles with unique-pixel quadrants. Validation policies were fixed before test inference.",table(["ID","Run","Validation policy","Step","Val Forest IoU","Val mIoU","Test Forest IoU","Test mIoU"],early_rows),evidence([11],[17,18])]
    base_runs=cohort(13); raw=[]
    for r in base_runs:
        m=metric(r,"experiment_B_final_test_results.csv","test")
        raw.append((r,m))
    baseline_by_seed={r["seed"]:m for r,m in raw if r["architecture"]=="UNet"}
    rows=[]
    for r,m in raw:
        b=baseline_by_seed[r["seed"]]
        rows.append((r["experiment_id"],r["architecture"],r["seed"],r["optimizer_updates_observed"],*(pct(m[k]) for k in ("accuracy","recall_forest","iou_forest","miou")),delta(m["iou_forest"],b["iou_forest"])))
    sections+=["## Experiment B corrected split, original MS matrix\n\nSame 117 test sources, four quadrants, threshold 0.50, minimum validation loss. Reported comparisons are between the complete recipes with architecture-dependent stopping.",table(["ID","Model","Seed","Updates","Accuracy","Forest R","Forest IoU","mIoU","Δ IoU vs same-seed Vanilla"],rows)]
    means=[]
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    seeds=[42,123,2024]
    for architecture in ("UNet","UNetSE","UNetMFFSE"):
        group=sorted([(int(r["seed"]),m) for r,m in raw if r["architecture"]==architecture])
        assert [s for s,m in group]==seeds
        cols=[[100*float(m[key]) for s,m in group] for key in ("accuracy","iou_forest","miou")]
        diffs=[100*(float(m["iou_forest"])-float(baseline_by_seed[str(seed)]["iou_forest"])) for seed,m in group]
        means.append((architecture,*(f"{stats.mean(v):.2f} ± {stats.stdev(v):.2f}" for v in cols+[diffs])))
        ax.plot(range(3),cols[1],marker="o",label=architecture)
    ax.set(xticks=range(3),xticklabels=seeds,xlabel="Training seed",ylabel="Forest IoU (%)",title="Experiment B test results on the same 117 sources")
    ax.grid(axis="y",alpha=.3);ax.legend()
    fig.savefig(OUT/"experiment_b_seed_comparison.png",dpi=160);plt.close(fig)
    sections += [table(["Architecture","Accuracy","Forest IoU","mIoU","Paired Δ IoU (pp)"],means),"![Same-source test Forest IoU by seed](experiment_b_seed_comparison.png)",evidence([13],[22,42])]
    paired=cohort(31)
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for r in paired:
        d=ROOT/r["run_directory"]/"validation_metrics.csv"
        with d.open(encoding="utf-8-sig",newline="") as f:h=list(csv.DictReader(f))
        ax.plot([int(x["global_step"]) for x in h],[100*float(x["iou_forest"]) for x in h],label="Vanilla MS" if r["run_name"]=="vanilla-s42" else "Full-width MFF + encoder SE MS")
    ax.set(xlabel="Optimizer updates",ylabel="Validation Forest IoU (%)",title="Paired 60-epoch validation trajectories")
    ax.grid(alpha=.3);ax.legend();fig.savefig(OUT/"paired_architecture_trajectories.png",dpi=160);plt.close(fig)
    base=next(r for r in paired if r["run_name"]=="vanilla-s42")
    bm=metric(base,"validation_metrics.csv","val","observed_min_loss")
    rows=[]
    for r in paired:
        m=metric(r,"validation_metrics.csv","val","observed_min_loss")
        peak=metric(r,"validation_metrics.csv","val","observed_max_forest_iou")
        rows.append((r["experiment_id"],r["run_name"],m["global_step"],pct(m["iou_forest"]),pct(m["mean_iou"]),pct(peak["iou_forest"]),peak["global_step"],delta(m["iou_forest"],bm["iou_forest"])))
    sections+=["## Paired 60-epoch validation\n\nSame data stream, compatible shared initialization and 27,900 updates each. Peak and loss-selected values are distinct summaries.",table(["ID","Run","Min-loss step","IoU there","mIoU there","Observed peak IoU","Peak step","Δ IoU at min loss"],rows),"![Validation Forest IoU at matched updates](paired_architecture_trajectories.png)",evidence([31],[44,45,47])]
    screens=cohort(34)+cohort(35)+cohort(36)
    bm={mod:metric(next(r for r in screens if r["run_name"]==f"{mod}-reference"),"test_metrics.csv","test") for mod in ("rgb","ms")}
    rows=[]
    for r in screens:
        m=metric(r,"test_metrics.csv","test");mod=m["modality"].lower()
        rows.append((r["experiment_id"],r["run_name"],r["epochs_observed"],m["epoch"],*(pct(m[k]) for k in ("accuracy","precision_forest","recall_forest","iou_forest","miou")),delta(m["iou_forest"],bm[mod]["iou_forest"])))
    sections+=["## SegFormer optimization\n\nDescriptive test results at common-validation-loss-selected checkpoints. Deltas use same-modality reference scores. Search trials were adaptive and often changed several settings relative to the reference. RGB reference reached 60 epochs, retaining its epoch-3 checkpoint. Other rows are 20-epoch screens.",table(["ID","Trial","Trained epochs","Selected epoch","Accuracy","Forest P","Forest R","Forest IoU","mIoU","Δ IoU vs modality ref"],rows),evidence([34,35,36],[48,50,51,52])]
    latest=cohort(40);rows=[];changes=[]
    for r in latest:
        a=metric(r,"metrics.csv","test","best_val_loss")
        b=metric(r,"metrics.csv","test","best_val_accuracy")
        rows.append((r["experiment_id"],r["run_name"],a["epoch"],pct(a["accuracy"]),pct(a["recall_forest"]),pct(a["iou_forest"]),b["epoch"],pct(b["accuracy"]),pct(b["recall_forest"]),pct(b["iou_forest"]),delta(b["accuracy"],a["accuracy"]),delta(b["iou_forest"],a["iou_forest"])))
        changes.append((r["run_name"].removesuffix("-s42"),100*(float(b["accuracy"])-float(a["accuracy"])),100*(float(b["iou_forest"])-float(a["iou_forest"]))))
    fig,ax=plt.subplots(figsize=(7,4.8),layout="constrained")
    y=range(len(changes))
    ax.barh([i-.18 for i in y],[x[1] for x in changes],height=.35,label="Accuracy")
    ax.barh([i+.18 for i in y],[x[2] for x in changes],height=.35,label="Forest IoU")
    ax.set(yticks=list(y),yticklabels=[x[0] for x in changes],xlabel="Change on test (percentage points)",title="Maximum validation accuracy vs minimum validation loss")
    ax.axvline(0,color="0.3",linewidth=.8);ax.legend();fig.savefig(OUT/"checkpoint_policy_tradeoff.png",dpi=160);plt.close(fig)
    sections+=["## Latest eight runs on the same test population\n\nEach comparison within a row uses weights from the same full-run trajectory. Across architectures, SegFormer and UNet use different recipes.",table(["ID","Run","Loss epoch","Acc.","Forest R","Forest IoU","Acc. epoch","Acc.","Forest R","Forest IoU","Δ Acc.","Δ IoU"],rows),"![Test metric changes after switching validation checkpoint criterion](checkpoint_policy_tradeoff.png)",evidence([40],[54,55])]
    p=ROOT/"Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/oracle_analysis/global_metrics.csv"
    with p.open(newline="",encoding="utf8") as f: rows=list(csv.DictReader(f))
    t=[(r["split"],r["policy"],r["method"],*(pct(r[k]) for k in ("accuracy","recall_forest","iou_forest","miou"))) for r in rows if r["method"] in ("oracle_perfect_selector","majority_vote_ties_nonforest","mean_probability_0p5")]
    sections+=["## Latest oracle and inference-time combinations\n\nRows use the same eight registered runs. Compare each policy within its own split. Oracle rows use true labels.",table(["Split","Checkpoint policy","Rule","Accuracy","Forest R","Forest IoU","mIoU"],t),evidence([40],[56])]
    save("performance_analysis.md","\n\n".join(sections))
if __name__=="__main__":performance()
