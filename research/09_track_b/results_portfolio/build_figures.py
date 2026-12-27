"""Build slide figures and derived tables from the completed Track A/B archives."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT / "research/08_track_a/tables"
B = HERE.parent / "overnight-district-pilot/sliding-window"
EXT = HERE.parent / "external-forty-gvft"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

INK, MUTED, TEAL, BLUE, ORANGE, GRID = (
    "#132b38", "#48616d", "#087f75", "#315d92", "#b64e24", "#dbe5e8"
)
DISTRICTS = ["karak", "hangu", "kohistan"]
COLORS = dict(zip(DISTRICTS, [BLUE, ORANGE, TEAL]))
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRID, "svg.fonttype": "none", "savefig.facecolor": "white",
})


def canvas(title, subtitle, footer, size=(12, 6.0)):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(.055, .945, title, fontsize=23, weight="bold", va="top")
    fig.text(.055, .865, subtitle, fontsize=11, color=MUTED, va="top")
    fig.text(.055, .038, footer, fontsize=9, color=MUTED, va="bottom")
    return fig


def save(fig, stem):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=230)
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def diagram():
    fig = canvas("Two reasons Forest recall can be low",
                 "Hold the allowable non-Forest false-positive rate fixed and compare two operating points.",
                 "A ceiling computed with evaluation labels is a diagnostic. Deployable cutoffs require separate calibration data.")
    ax = fig.add_axes([.055, .13, .89, .65], frameon=False)
    ax.set_axis_off()

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.011,rounding_size=.025",
                                    facecolor="#f1f6f7", edgecolor=color, linewidth=1.6))
        ax.text(x+.025,y+h-.065,title,weight="bold",fontsize=14,color=color,va="top")
        ax.text(x+.025,y+h-.15,body,fontsize=11,va="top",linespacing=1.5)

    box(.02,.60,.41,.31,"Transferred operating point",
        "Fit a threshold on other sources.\nMeasure target recall and realized FPR.",BLUE)
    box(.55,.60,.43,.31,"Retrospective recall ceiling",
        "Sweep frozen scores using target labels.\nFind maximum recall within the FPR cap.",TEAL)
    ax.annotate("", (.54,.75), (.44,.75), arrowprops=dict(arrowstyle="->",color=MUTED,lw=1.5))
    box(.02,.09,.41,.32,"Large gap and unused FPR budget",
        "A change in operating point could help.\nTest a cutoff estimated from separate local data.",BLUE)
    box(.55,.09,.43,.32,"Low ceiling at the same cap",
        "A threshold alone has limited room.\nTest whether different scores improve ranking.",TEAL)
    for x in (.225,.765):
        ax.annotate("", (x,.43), (x,.58), arrowprops=dict(arrowstyle="->",color=MUTED,lw=1.5))
    save(fig, "01_recoverability_diagram")


def track_a():
    rows = pd.read_csv(A / "complete_regions.csv").query(
        "cohort == 'latest' and policy == 'best_val_loss' and split == 'test' and region != 'all'"
    )
    assert len(rows) == 128
    region = rows.groupby("region")[["sources","ap","ap_prior_0.25","recall_at_0.05"]].mean()
    region = region.sort_values("recall_at_0.05")
    region.to_csv(HERE / "track_a_regional_means.csv")
    fig = canvas("Regional differences persist after prevalence control",
                 "AFW archive test · 16 regions · means across eight checkpoint recipes",
                 "Standardized AP uses a common 25% Forest prior. The 5% FPR ceiling uses evaluation labels.", (12,7.2))
    left, right = fig.subplots(1,2,sharey=True,gridspec_kw={"width_ratios":[1,1.1]})
    fig.subplots_adjust(left=.25,right=.96,bottom=.14,top=.78,wspace=.25)
    ix = np.arange(len(region))
    left.barh(ix,100*region["recall_at_0.05"], color=TEAL, height=.58)
    left.set(yticks=ix,yticklabels=[f"{s.replace('_',' ').title()} ({int(n)})" for s,n in
                                   zip(region.index,region.sources)],xlabel="Recall ceiling at 5% FPR (%)",xlim=(0,75))
    right.hlines(ix,100*region.ap,100*region["ap_prior_0.25"],color=GRID,linewidth=2)
    right.scatter(100*region.ap,ix,color=BLUE,label="Observed AP",s=33)
    right.scatter(100*region["ap_prior_0.25"],ix,color=ORANGE,marker="D",label="Standardized AP",s=29)
    right.set(xlabel="Forest average precision (%)",xlim=(0,100))
    right.legend(loc="upper center",bbox_to_anchor=(.53,-.11),ncol=2,fontsize=8,frameon=False)
    grid(left,"x"); grid(right,"x")
    save(fig,"02_regional_prevalence_and_ceiling")

    names = {"default":"Default 0.50","global_remote":"Remote pooled","global_equal":"Pooled, same labels",
             "local":"Local only","prior_corrected":"Prior correction","shrink_cdf_k4":"CDF shrinkage",
             "shrink_cdf_k8":"Stronger CDF shrinkage","shrink_logit_k2":"Weak logit shrinkage"}
    policies = pd.read_csv(A / "primary_policy_summary.csv").query("requested == 2").set_index("method")
    policies = policies.loc[list(names)]
    fig = canvas("Local fitting lifts recall by exceeding the FPR target",
                 "Track A · two requested local tiles · means over eight models and three label draws",
                 "The fitted target was 5% FPR. Each mean summarizes correlated settings on the same archive.")
    recall, fpr = fig.subplots(1,2,sharey=True)
    fig.subplots_adjust(left=.22,right=.96,bottom=.16,top=.77,wspace=.23)
    rows_y = np.arange(len(policies))
    for ax,key,xlabel,xmax in ((recall,"recall","Forest recall (%)",82),(fpr,"fpr","Realized FPR (%)",18)):
        vals = policies[key].to_numpy()*100
        ax.barh(rows_y,vals,color=[BLUE if m=="global_equal" else ORANGE if m=="local" else TEAL for m in policies.index])
        for y,v in zip(rows_y,vals):
            ax.text(v+xmax*.014,y,f"{v:.1f}",va="center",fontsize=9)
        ax.set(yticks=rows_y,yticklabels=list(names.values()),xlabel=xlabel,xlim=(0,xmax))
        grid(ax,"x")
    recall.invert_yaxis()
    fpr.axvline(5,ls="--",color=INK,lw=1.2)
    save(fig,"03_track_a_threshold_baselines")


def track_b():
    runs = pd.read_csv(B / "comparison.csv")
    assert len(runs) == 18 and runs.run.is_unique
    details = {run: json.loads((B / f"{run}.json").read_text()) for run in runs.run}
    points = pd.DataFrame([
        dict(run=row["run"],district=row["district"],architecture=row["architecture"],
             seed=row["seed"],tiles=row["test_tiles"],ap=row["stitched_ap"],
             ap_std=row["stitched_ap_prior_025"],**point)
        for row in details.values() for point in row["stitched_budgets"]
    ])
    points["ceiling_minus_transferred"] = points.ceiling_recall - points.recall
    points["within_cap"] = points.fpr <= points.target_fpr
    points.to_csv(HERE / "track_b_budget_points.csv",index=False)
    at5 = points[points.target_fpr == .05]
    means = at5.groupby("district")[["tiles","recall","fpr","ceiling_recall",
                                     "ceiling_minus_transferred","within_cap","ap","ap_std"]].mean()
    means.to_csv(HERE / "track_b_district_means.csv")
    fig = canvas("Karak leaves the most recoverable recall on the table",
                 "Track B · stitched stride 8 · six checkpoints per held-out district · 5% FPR target",
                 "Dots and diamonds show the six runs per district. Ceiling uses evaluation labels. One Hangu run exceeded the cap.")
    left,right = fig.subplots(1,2,gridspec_kw={"width_ratios":[1.45,1]})
    fig.subplots_adjust(left=.075,right=.975,bottom=.20,top=.77,wspace=.31)
    x = np.arange(3)
    for j,key,color,label,mark in ((-.17,"recall",BLUE,"Transferred","o"),(.17,"ceiling_recall",TEAL,"Recall ceiling","D")):
        vals = means.loc[DISTRICTS,key]*100
        left.bar(x+j,vals,width=.31,color=color,alpha=.85,label=label)
        for i,d in enumerate(DISTRICTS):
            y = at5.loc[at5.district==d,key]*100
            left.scatter(x[i]+j+np.linspace(-.065,.065,len(y)),y,color=INK,marker=mark,s=17,zorder=3)
            left.text(x[i]+j,max(y)+2,f"{vals.iloc[i]:.1f}",ha="center",fontsize=9)
    left.set(ylabel="Forest recall (%)",ylim=(0,65)); left.legend(frameon=False,loc="upper left")
    right.axhline(5,ls="--",color=INK,lw=1.2,label="5% target")
    for i,d in enumerate(DISTRICTS):
        y = at5.loc[at5.district==d,"fpr"]*100
        right.scatter(x[i]+np.linspace(-.10,.10,len(y)),y,color=COLORS[d],s=30)
        right.plot([x[i]-.2,x[i]+.2],[y.mean()]*2,color=INK,lw=2)
    right.set(ylabel="Realized false-positive rate (%)",ylim=(0,6.4)); right.legend(frameon=False,loc="upper left")
    for ax in [left,right]:
        ax.set(xticks=x,xticklabels=[f"{d.title()}\n{means.loc[d,'tiles']:.0f} tiles" for d in DISTRICTS])
        grid(ax)
    save(fig,"04_track_b_recoverability")

    fig = canvas("Karak's budget underuse persists across operating targets",
                 "Recall and false-positive rate across four calibration targets · six checkpoints per district",
                 "Lines connect tested targets. Caps and transferred cutoffs are evaluated on the same stitched test predictions.")
    axes = fig.subplots(2,3,sharex=True,sharey="row")
    fig.subplots_adjust(left=.09,right=.975,bottom=.19,top=.76,wspace=.18,hspace=.24)
    for i,d in enumerate(DISTRICTS):
        g = points[points.district==d].groupby("target_fpr")[["recall","ceiling_recall","fpr"]].mean()*100
        cap = g.index*100
        axes[0,i].plot(cap,g.recall,"o-",color=BLUE,label="Transferred")
        axes[0,i].plot(cap,g.ceiling_recall,"D--",color=TEAL,label="Ceiling")
        axes[0,i].set_title(d.title(),weight="bold")
        axes[1,i].plot(cap,g.fpr,"o-",color=BLUE,label="Realized FPR")
        axes[1,i].plot(cap,cap,"--",color=INK,label="Target FPR")
        axes[1,i].set(xticks=[1,5,10,20],xlabel="FPR target (%)")
        for ax in axes[:,i]:
            grid(ax)
    axes[0,0].set_ylabel("Forest recall (%)")
    axes[1,0].set_ylabel("False-positive rate (%)")
    for i in range(2):
        axes[i,2].legend(frameon=False,fontsize=8,loc="upper left")
    save(fig,"05_budget_sensitivity")

    fig = canvas("Overlapping inference changes the operating point modestly",
                 "Paired change from four non-overlapping quadrants to full-tile stride-8 stitching at cutoff 0.50",
                 "Each point is a checkpoint. Lines show district means. These are within-run protocol contrasts.")
    axes = fig.subplots(1,3,sharey=True)
    fig.subplots_adjust(left=.10,right=.97,bottom=.19,top=.75,wspace=.20)
    for ax,(metric,label) in zip(axes,[("accuracy","Accuracy"),("forest_iou","Forest IoU"),("recall","Forest recall")]):
        ax.axvline(0,ls="--",color=INK,lw=1)
        for i,d in enumerate(DISTRICTS):
            g = runs[runs.district==d]
            delta = (g[f"stitched_{metric}"]-g[f"quadrant_{metric}"])*100
            ax.scatter(delta,i+np.linspace(-.18,.18,len(g)),color=COLORS[d],s=22)
            ax.plot([delta.mean()]*2,[i-.29,i+.29],color=INK,lw=2)
        ax.set(title=label,xlabel="Change (percentage points)",yticks=x,
               yticklabels=[d.title() for d in DISTRICTS])
        grid(ax,"x")
    axes[0].invert_yaxis()
    save(fig,"06_window_geometry")
    return points


def external():
    e = pd.read_csv(EXT/"operating_points.csv").query("budget == 0.05")
    eq = e[e.weight=="equal"].set_index("zone")
    alt = e[e.weight!="equal"].set_index("zone").reindex(eq.index)
    assert len(eq)==len(alt)==9
    fig = canvas("External forest scores also show imperfect threshold transfer",
                 "ForTy/GVFT · 8,190 resolved sites · nine held geographic zones · 5% calibration target",
                 "Equal-weight intervals use held 10-degree cells and fixed cutoffs. Area weights are a sensitivity analysis.", (12,6.2))
    left,right = fig.subplots(1,2,sharey=True)
    fig.subplots_adjust(left=.13,right=.965,bottom=.19,top=.77,wspace=.25)
    ix = np.arange(len(eq))
    left.axvline(5,ls="--",color=INK,lw=1.2,label="5% target")
    for ax,key in ((left,"fpr"),(right,"recall")):
        v = eq[f"achieved_{key}"]*100
        lower = eq[f"{key}_ci_low"]*100
        upper = eq[f"{key}_ci_high"]*100
        ax.hlines(ix,lower,upper,color=BLUE,lw=1.3,alpha=.75)
        ax.scatter(v,ix,label="Equal-weight outcome",color=BLUE,zorder=3)
        grid(ax,"x")
    left.scatter(100*alt.achieved_fpr,ix+.20,label="Area-weight outcome",color=ORANGE,marker="D",s=24)
    right.scatter(100*eq.ceiling_recall,ix+.20,label="Equal-weight ceiling",color=TEAL,marker="D",s=24)
    left.set(yticks=ix,yticklabels=eq.index,xlabel="Realized false-positive rate (%)")
    right.set(xlabel="Forest recall (%)")
    left.invert_yaxis()
    for ax in (left,right):
        ax.legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2)
    save(fig,"07_external_threshold_transfer")


def qualitative(points):
    fig = canvas("The same score map can yield different kinds of errors",
                 "Vanilla UNet-MS seed 42 · one illustrative held tile per district · stitched 128 px windows, stride 8",
                 "Target-only cutoffs are selected at the district level. Individual tiles can exceed the district-wide 5% cap.", (12,7.0))
    axes = fig.subplots(2,4)
    fig.subplots_adjust(left=.13,right=.96,bottom=.17,top=.78,wspace=.04,hspace=.12)
    palette = ["#f0f3f2","#128171","#db9a31","#5575b8","#b3bbc0"]
    cmap = ListedColormap(palette)
    manifest = []
    for i,d in enumerate(("karak","hangu")):
        name = f"{d}-unet-ms-s42"
        row = points[(points.run==name)&(points.target_fpr==.05)].iloc[0]
        with np.load(B / f"{name}-test-maps.npz") as z:
            y,p,ids = z["target"],z["probability"],z["source_ids"]
        valid = y!=255
        rates = (y==1).sum(axis=(1,2))/np.maximum(1,valid.sum(axis=(1,2)))
        ids_pos = np.flatnonzero((rates>0)&(rates<1))
        sample = int(min(ids_pos,key=lambda j:(abs(rates[j]-np.median(rates[ids_pos])),str(ids[j]))))
        negative = p[y==0]
        k = int(np.floor(.05*len(negative)))
        excluded = np.partition(negative,len(negative)-k-1)[len(negative)-k-1]
        ceiling_cutoff = float(np.nextafter(excluded,np.float32(np.inf)))
        pred = p>=ceiling_cutoff
        assert (pred & (y==0)).sum()/len(negative) <= .05
        assert abs((pred & (y==1)).sum()/(y==1).sum()-row.ceiling_recall)<1e-8
        t,s,v = y[sample],p[sample],valid[sample]
        target = np.where(v,t,4)

        def errors(cutoff):
            q = s.astype(np.float64)>=cutoff
            return np.where(~v,4,np.where(t==1,np.where(q,1,2),np.where(q,3,0)))

        for j,im in enumerate((target,np.ma.masked_where(~v,s),errors(row.threshold),errors(ceiling_cutoff))):
            axes[i,j].imshow(im,cmap=cmap if j!=1 else "viridis",vmin=0,vmax=4 if j!=1 else 1,interpolation="nearest")
            axes[i,j].axis("off")
        axes[i,0].text(-.08,.5,d.title(),transform=axes[i,0].transAxes,rotation=90,
                       ha="center",va="center",weight="bold",fontsize=14)
        manifest.append(dict(run=name,source=str(ids[sample]),forest_fraction=float(rates[sample]),
                             transferred_threshold=float(row.threshold),ceiling_threshold=ceiling_cutoff))
    for ax,title in zip(axes[0],["Reference mask","Frozen Forest score","Transferred cutoff","Target-only ceiling cutoff"]):
        ax.set_title(title,fontsize=11,weight="bold")
    cbax = fig.add_axes([.36,.145,.17,.012])
    fig.colorbar(plt.cm.ScalarMappable(cmap="viridis",norm=plt.Normalize(0,1)),cax=cbax,
                 orientation="horizontal",ticks=[0,.5,1]).ax.tick_params(labelsize=8)
    fig.legend([Patch(color=c) for c in palette],["Non-Forest correct","Forest correct","Forest miss",
               "False Forest","Masked"],loc="lower center",bbox_to_anchor=(.5,.067),ncol=5,frameon=False,fontsize=9)
    (HERE/"qualitative_tile_selection.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    save(fig,"08_qualitative_error_maps")


if __name__ == "__main__":
    diagram()
    track_a()
    qualitative(track_b())
    external()
