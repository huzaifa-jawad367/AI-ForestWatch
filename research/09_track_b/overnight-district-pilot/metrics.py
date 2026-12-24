"""Track A-compatible diagnostics and frozen calibration for Track B jobs."""
import csv
import json

import numpy as np

BUDGETS=(.01,.05,.10,.20)


def curve(y,p):
    keep=y!=255
    y,p=y[keep],p[keep]
    n1=int(y.sum())
    n0=len(y)-n1
    assert n0 and n1 and np.isfinite(p).all()
    rank=np.argsort(-p,kind="stable")
    y,p=y[rank],p[rank]
    ends=np.r_[np.flatnonzero(p[:-1]!=p[1:]),len(p)-1]
    tp=np.cumsum(y,dtype=np.int64)[ends]
    fp=ends+1-tp
    thresholds=np.r_[2.,p[ends]]
    recall=np.r_[0.,tp/n1]
    fpr=np.r_[0.,fp/n0]
    precision=tp/(tp+fp)
    return dict(threshold=thresholds, recall=recall, fpr=fpr,
                ap=float(np.diff(recall)@precision),auc=float(np.trapezoid(recall,fpr)),
                ap_prior_025=float(np.diff(recall)@(.25*recall[1:]/(.25*recall[1:]+.75*fpr[1:]))))


def at_threshold(y,p,t):
    valid=y!=255
    y,p=y[valid],p[valid]
    keep=p.astype(np.float64)>=t
    tp=int(y[keep].sum())
    fp=int(keep.sum())-tp
    fn=int(y.sum())-tp
    tn=len(y)-tp-fp-fn
    return dict(recall=tp/(tp+fn),fpr=fp/(fp+tn),forest_iou=tp/(tp+fp+fn),
                accuracy=(tp+tn)/len(y),precision=tp/(tp+fp) if tp+fp else None,
                tn=tn,fp=fp,fn=fn,tp=tp)


def summarize(directory,run):
    root=directory/"evaluation"
    def load(split):
        with np.load(root/"maps"/f"{run}_{split}_best_val_loss.npz",allow_pickle=False) as arr:
            return arr["target"],arr["probability"],set(arr["source_ids"])
    yc,pc,c=load("calibration")
    y,p,e=load("test")
    assert not c&e
    cal=curve(yc,pc)
    test=curve(y,p)
    rows=[]
    for b in BUDGETS:
        j=np.searchsorted(cal["fpr"],b,side="right")-1
        k=np.searchsorted(test["fpr"],b,side="right")-1
        t=float(cal["threshold"][j])
        rows.append(dict(target_fpr=b,calibration_threshold=t,calibration_fpr=float(cal["fpr"][j]),
                         **at_threshold(y,p,t),oracle_recall=float(test["recall"][k])))
    result=dict(run=run,calibration_sources=len(c),evaluation_sources=len(e),default=at_threshold(y,p,.5),
                ap=test["ap"],ap_prior_025=test["ap_prior_025"],auc=test["auc"],budgets=rows)
    path=root/"operating_points.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def collect(out,status):
    rows=[]
    for job in status["jobs"]:
        path=out/"jobs"/job["run_id"]/"evaluation/operating_points.json"
        if path.is_file():
            result=json.loads(path.read_text(encoding="utf-8"))
            at5=next(v for v in result["budgets"] if v["target_fpr"]==.05)
            rows.append(dict(run=result["run"],district=job["district"],architecture=job["architecture"],
                             ap=result["ap"],standardized_ap=result["ap_prior_025"],auc=result["auc"],
                             held_tiles=result["evaluation_sources"],recall_050=result["default"]["recall"],
                             fpr_050=result["default"]["fpr"],iou_050=result["default"]["forest_iou"],
                             recall_05_calibrated=at5["recall"],fpr_05_realized=at5["fpr"],
                             recall_05_oracle=at5["oracle_recall"]))
    if rows:
        seed = rows[0]["run"].rsplit("-s",1)[-1]
        filename = "comparison.csv" if seed=="42" else f"comparison-s{seed}.csv"
        with (out/filename).open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

