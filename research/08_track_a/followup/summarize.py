"""Produce the locked primary comparison and conditional source sensitivity."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COUNTS = ["tp","fp","fn","tn"]
KEYS = ["run","district","architecture","seed","draw","tiles","budget"]


def rates(frame):
    return frame.assign(recall=frame.tp/(frame.tp+frame.fn),
                        fpr=frame.fp/(frame.fp+frame.tn))


def influence(group):
    # Axis 0 contains matched checkpoint/draw settings and axis 1 contains sources.
    index = ["run", "draw"]
    piv = group.pivot(index=index,columns=["method","source"],values=COUNTS)
    arrays = []
    for method in ("pooled","safeguard"):
        arrays.append(np.stack([piv[k][method].to_numpy() for k in COUNTS],axis=-1))
    a,b = arrays
    assert a.shape==b.shape and np.array_equal(a[:,:,0]+a[:,:,2],b[:,:,0]+b[:,:,2])
    n = a.shape[1]
    def effect(counts):
        tp,fp,fn,tn = counts.transpose(2,0,1)
        return np.stack((tp/(tp+fn),fp/(fp+tn)),axis=-1).mean(axis=0)
    totals = lambda z: z.sum(axis=1)[:,None,:]
    loo = effect(totals(b)-b)-effect(totals(a)-a)
    rng=np.random.default_rng(4203)
    weights=rng.multinomial(n,np.full(n,1/n),size=1000)
    def resample(z):
        return effect(np.einsum("bs,msc->mbc",weights,z,optimize=True))
    ci=np.quantile(resample(b)-resample(a),[.025,.975],axis=0)
    return dict(tiles=n,recall_loo_low=loo[:,0].min(),recall_loo_high=loo[:,0].max(),
                fpr_loo_low=loo[:,1].min(),fpr_loo_high=loo[:,1].max(),
                recall_boot_low=ci[0,0],recall_boot_high=ci[1,0],
                fpr_boot_low=ci[0,1],fpr_boot_high=ci[1,1])


def report(directory):
    paths=sorted(directory.glob("*.csv.gz"))
    assert len(paths)==45
    totals, primary, macro = [], [], []
    for p in paths:
        a=pd.read_csv(p)
        keys=KEYS+["method"]
        assert not a.duplicated(keys+["source"]).any()
        c = rates(a.groupby(keys,as_index=False)[COUNTS].sum())
        ceiling = a.drop_duplicates(keys+["fold"]).groupby(keys).ceiling_tp.sum()
        c=c.join(ceiling,on=keys)
        c["ceiling_recall"]=c.ceiling_tp/(c.tp+c.fn)
        c["violation"]=c.fpr>c.budget
        c["excess"]=(c.fpr-c.budget).clip(lower=0)
        fallback = a.drop_duplicates(keys+["fold"]).groupby(keys).fallback.mean()
        c=c.join(fallback,on=keys)
        totals.append(c)
        macro.append(rates(a).groupby(keys,as_index=False).agg(
            macro_recall=("recall","mean"),macro_fpr=("fpr","mean"),
            forest_sources=("recall","count"),nonforest_sources=("fpr","count")))
        primary.append(a[(a.tiles==4)&(a.budget==.05)&a.method.isin(["pooled","safeguard"])])
    c=pd.concat(totals,ignore_index=True)
    assert len(c)==45*10*6*5
    c.to_csv(HERE/"operating_points.csv",index=False)
    pd.concat(macro).to_csv(HERE/"source_macro.csv",index=False)
    m=c.groupby(["district","architecture","tiles","budget","method"],as_index=False)[
        ["recall","fpr","violation","excess","ceiling_recall","fallback"]].mean()
    m.to_csv(HERE/"model_summary.csv",index=False)
    district=m.groupby(["district","tiles","budget","method"],as_index=False).mean(numeric_only=True)
    district.to_csv(HERE/"district_summary.csv",index=False)
    base=c[c.method=="pooled"].set_index(KEYS)
    pair=c[c.method=="safeguard"].set_index(KEYS).join(
        base[["recall","fpr","violation"]],rsuffix="_pooled")
    pair["recall_gain"]=pair.recall-pair.recall_pooled
    pair["fpr_change"]=pair.fpr-pair.fpr_pooled
    pair["joint_win"]=(pair.recall_gain>=.02)&(~pair.violation)&(pair.fpr_change<=0)
    pair["feasible_gain"]=(pair.recall_gain>=.02)&(~pair.violation)
    pair.to_csv(HERE/"paired_safeguard.csv")
    main=pair.reset_index().query("tiles==4 and budget==.05")
    sums=main.groupby("district")[["recall_gain","fpr_change","fpr","violation","violation_pooled",
                                  "joint_win","feasible_gain"]].mean()
    sums.to_csv(HERE/"primary_paired_summary.csv")
    budget = pair.reset_index().groupby(["district","tiles","budget"],as_index=False).agg(
        mean_recall_gain=("recall_gain","mean"),mean_fpr_change=("fpr_change","mean"),
        joint_wins=("joint_win","sum"),feasible_gains=("feasible_gain","sum"),settings=("run","size"))
    budget.to_csv(HERE/"budget_sensitivity.csv",index=False)
    ci=pd.DataFrame([dict(district=d,**influence(g)) for d,g in pd.concat(primary).groupby("district")])
    ci.to_csv(HERE/"source_sensitivity.csv",index=False)
    supported=(sums.recall_gain>=.02)&(sums.fpr<=.05)&(sums.fpr_change<=0)
    go=(sums.recall_gain.mean()>=.02 and sums.violation.mean()<=sums.violation_pooled.mean()
        and supported.sum()>=2)
    fig,axes=plt.subplots(1,3,figsize=(12,4.4),sharey=True,layout="constrained")
    for ax,(name,g) in zip(axes,district.query("tiles==4 and budget==.05").groupby("district")):
        for row in g.itertuples():
            ax.scatter(100*row.fpr,100*row.recall,label=row.method)
        ax.axvline(5,ls="--",color="0.45")
        ax.set(title=name.title(),xlabel="Realized FPR (%)")
    axes[0].set_ylabel("Forest recall (%)")
    axes[-1].legend(fontsize=8)
    fig.savefig(HERE/"recall_fpr.png",dpi=210)
    plt.close(fig)
    lines=["# Track A follow-up results","",
           ("The candidate met" if go else "The candidate did not meet")+" the approved overall decision rule. "
           "The fitted policies target the same calibration FPR but achieve different FPRs on evaluation. "
           "The recall differences below describe operating-point trade-offs. They do not establish an improvement at matched FPR.",
           "", "Primary setting uses four local tiles and a 5% FPR target. Means are descriptive across the 15 checkpoints and ten draws per district. Each draw pools its three held folds before computing rates.","",
           "| District | Pooled recall / FPR | Safeguard recall / FPR | Recall difference at observed FPRs | Joint wins |",
           "| --- | --- | --- | ---: | ---: |"]
    for d,g in main.groupby("district"):
        pm = lambda c: 100*g[c].mean()
        lines.append(f"| {d.title()} | {pm('recall_pooled'):.2f}% / {pm('fpr_pooled'):.2f}% | "
                     f"{pm('recall'):.2f}% / {pm('fpr'):.2f}% | {pm('recall_gain'):+.2f} pp | "
                     f"{g.joint_win.sum()}/{len(g)} |")
    lines += ["", f"Equal-district recall gain was {100*sums.recall_gain.mean():+.2f} pp. "
              f"The candidate exceeded the cap in {100*sums.violation.mean():.1f}% of settings, "
              f"compared with {100*sums.violation_pooled.mean():.1f}% for pooling. "
              f"{int(supported.sum())} of three districts met the district mean criterion.",
              "", "## Baseline performance",
              "", "| District | Method | Recall | Realized FPR | Cap violations |",
              "| --- | --- | ---: | ---: | ---: |"]
    for row in district.query("tiles==4 and budget==.05").itertuples():
        lines.append(f"| {row.district.title()} | {row.method} | {100*row.recall:.2f}% | "
                     f"{100*row.fpr:.2f}% | {100*row.violation:.1f}% |")
    lines += ["", "## Interpretation limits",
              "", "Identical local draws were shared across recipes and methods. The paired bootstrap samples held tiles with replacement within an existing district, sharing weights across checkpoints and draws and holding fitted cutoffs fixed. Its intervals and the tile-deletion ranges are conditional sensitivity estimates. The archive was previously inspected and acquisition footprints remain unverified.",
              "", "The ceiling is a fold-specific target-label diagnostic. Summed fold ceilings allow one cutoff per fold. Its difference from policy recall quantifies unused headroom only at feasible realized operating points. All raw results retain cap violations.",
              "", "[All operating points](operating_points.csv) · [District table](district_summary.csv) · [Architecture table](model_summary.csv) · [Source macro](source_macro.csv) · [Budget sensitivity](budget_sensitivity.csv) · [Paired sensitivity](source_sensitivity.csv) · [Operating points figure](recall_fpr.png)"]
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    registry = pd.DataFrame([dict(
        experiment_id="AFW-TRACK-A-FOLLOWUP-01", record_type="frozen_calibration",
        checkpoint_count=45, target_tiles=292, status="complete",
        result="joint criterion met" if go else "joint criterion unmet",
        documentation="research/08_track_a/followup/REPORT.md",
    )])
    registry.to_csv(HERE/"experiment_registry.csv",index=False)
    research = HERE.parents[1]
    central = research/"01_experiment_registry/followup_analysis_registry.csv"
    registry.to_csv(central,index=False)
    state = research/"research_state.md"
    marker = "## Track A follow-up outcome"
    original = state.read_text(encoding="utf-8-sig")
    if marker not in original:
        outcome = ("met" if go else "did not meet")
        section = (f"\n\n{marker}\n\n"
                   f"The 45-checkpoint frozen evaluation is complete. The safeguarded cutoff {outcome} "
                   f"the approved decision rule. Its equal-district recall change against pooling was "
                   f"{100*sums.recall_gain.mean():+.2f} pp. "
                   "[Report](08_track_a/followup/REPORT.md) · "
                   "[Registry](01_experiment_registry/followup_analysis_registry.csv)\n")
        tmp = state.with_suffix(".followup.tmp")
        tmp.write_text(original.rstrip()+section,encoding="utf8")
        tmp.replace(state)

