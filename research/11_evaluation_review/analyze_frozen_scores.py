"""Recompute common-budget metrics and source sensitivity on frozen Track B maps."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PILOT = OUT.parent / "09_track_b/overnight-district-pilot"
FOLDERS = [PILOT/"sliding-window", PILOT/"architecture-extension/sliding-window"]
CAPS = (.01, .05, .10)


def rates(pos, neg, threshold, omitted=None, equal=False):
    tp = np.array([len(a)-np.searchsorted(a, threshold) for a in pos])
    fp = np.array([len(a)-np.searchsorted(a, threshold) for a in neg])
    p, n = np.array([len(a) for a in pos]), np.array([len(a) for a in neg])
    keep = np.arange(len(pos)) != (-1 if omitted is None else omitted)
    tp, fp, p, n = (a[keep] for a in (tp, fp, p, n))
    if equal:
        # Each included source has equal total mass. The two classes retain their
        # prevalence within that source. All rates share the same weights.
        w = 1 / (p+n)
        tp, fp, p, n = (np.dot(a,w) for a in (tp,fp,p,n))
    else:
        tp, fp, p, n = (a.sum() for a in (tp,fp,p,n))
    return dict(recall=tp/p, fpr=fp/n, precision=tp/(tp+fp) if tp+fp else np.nan)


def ceiling(pos, neg, candidates, weights, cap):
    # Order statistic on negative scores. Exclude the whole tied score group
    # that first breaches the cap, then include every higher-scoring pixel.
    lo, hi = 0, len(candidates)-1
    totals = np.array([len(a) for a in neg])
    budget = cap*np.dot(weights,totals)
    while lo < hi:
        mid = (lo+hi)//2
        nf = np.array([len(a)-np.searchsorted(a,candidates[mid]) for a in neg])
        if np.dot(weights,nf) > budget + 1e-10:
            lo = mid+1
        else:
            hi = mid
    point = candidates[lo]
    nf = [len(a)-np.searchsorted(a,point) for a in neg]
    if np.dot(weights,nf) > budget + 1e-10:
        return np.nextafter(point, np.inf)
    if lo:
        return np.nextafter(candidates[lo-1], np.inf)
    return float("-inf")


def check():
    pos = [np.array([.5,.9])]
    neg = [np.array([.1,.4,.4,.8])]
    for cap, expected in [(0, .5),(.25,1),(.5,1)]:
        t = ceiling(pos,neg,np.unique(neg[0]),np.ones(1),cap)
        actual=rates(pos,neg,t)
        assert actual["recall"] == expected and actual["fpr"] <= cap


def main():
    check()
    results, deletions, curves, plotted = [], [], [], []
    for folder in FOLDERS:
        for row in pd.read_csv(folder/"comparison.csv").itertuples():
            meta=json.loads((folder/f"{row.run}.json").read_text())
            with np.load(folder/f"{row.run}-test-maps.npz",allow_pickle=False) as a:
                y,p,ids=(a[k] for k in ("target","probability","source_ids"))
            pos=[np.sort(p[i][t==1].astype("f8")) for i,t in enumerate(y)]
            neg=[np.sort(p[i][t==0].astype("f8")) for i,t in enumerate(y)]
            keys=np.unique(np.concatenate(neg))
            ones=np.ones(len(ids))
            equal=1/np.array([len(a)+len(b) for a,b in zip(pos,neg)])
            for cap in CAPS:
                saved=next(b for b in meta["stitched_budgets"] if b["target_fpr"]==cap)
                for mode,w in [("pooled",ones),("equal_tile",equal)]:
                    t=ceiling(pos,neg,keys,w,cap)
                    c=rates(pos,neg,t,equal=mode=="equal_tile")
                    d=rates(pos,neg,saved["threshold"],equal=mode=="equal_tile")
                    assert c["fpr"]<=cap+1e-12
                    if mode=="pooled":
                        for result,target in [(c["recall"],saved["ceiling_recall"]),(d["recall"],saved["recall"]),(d["fpr"],saved["fpr"])]:
                            np.testing.assert_allclose(result,target,atol=1e-10)
                    info=dict(run=row.run,district=row.district,architecture=row.architecture,
                              seed=row.seed,cap=cap,weighting=mode,n_tiles=len(ids))
                    results.append(info | {f"ceiling_{k}":v for k,v in c.items()} |
                                   {f"transfer_{k}":v for k,v in d.items()})
                    if row.architecture=="UNet" and mode=="pooled":
                        for i,source in enumerate(ids):
                            w=ones.copy()
                            w[i]=0
                            ct=ceiling(pos,neg,keys,w,cap)
                            cc=rates(pos,neg,ct,omitted=i)
                            dd=rates(pos,neg,saved["threshold"],omitted=i)
                            deletions.append(info | dict(omitted=source,ceiling_recall=cc["recall"],
                                                         transfer_recall=dd["recall"],transfer_fpr=dd["fpr"]))
            if row.architecture=="UNet":
                for cap in np.linspace(0,.10,101):
                    t=ceiling(pos,neg,keys,ones,cap)
                    curves.append(dict(district=row.district,seed=row.seed,cap=cap,
                                       **rates(pos,neg,t)))
            print(row.run,flush=True)
    frame=pd.DataFrame(results)
    frame.to_csv(OUT/"operating_points.csv",index=False)
    pd.DataFrame(deletions).to_csv(OUT/"vanilla_leave_one_tile_out.csv",index=False)
    curves=pd.DataFrame(curves)
    curves.to_csv(OUT/"vanilla_low_fpr_curves.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4.7),sharex=True,sharey=True)
    for district,ax in zip(("karak","hangu","kohistan"),axes):
        for seed,c in curves[curves.district==district].groupby("seed"):
            ax.plot(c.fpr*100,c.recall*100,color="#0B776D",alpha=.62,lw=1.45)
            b=frame.query("district==@district and architecture=='UNet' and seed==@seed and cap==.05 and weighting=='pooled'").iloc[0]
            ax.scatter(b.transfer_fpr*100,b.transfer_recall*100,color="#A94729",marker="D",s=29,zorder=4)
            ax.scatter(b.ceiling_fpr*100,b.ceiling_recall*100,color="#0B776D",s=29,zorder=4)
        ax.axvline(5,color="#778991",ls="--",lw=1.1)
        ax.set(title=f"{district.title()}  |  {b.n_tiles} tiles",xlabel="Realized FPR (%)",xlim=(-.2,10.2),ylim=(0,80))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Forest recall (%)")
    fig.suptitle("Threshold transfer and attainable recall differ by district",fontsize=16,fontweight="bold",y=.96)
    fig.text(.5,.078,"Diamonds show cutoffs fit elsewhere. Circles show held-label ceilings under a 5% cap.",ha="center",fontsize=10)
    fig.text(.5,.041,"Three seed curves share held tiles. Curves and ceiling markers are retrospective diagnostics.",ha="center",fontsize=9,color="#49616C")
    fig.subplots_adjust(left=.075,right=.985,top=.81,bottom=.22,wspace=.13)
    fig.savefig(OUT/"low_fpr_comparison.png",dpi=220)
    fig.savefig(OUT/"low_fpr_comparison.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
