"""Figure-led report of frozen-map and perturbation results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"output/pdf/AI-ForestWatch_Failure_Analysis_and_Explainability.pdf"
OUT.parent.mkdir(parents=True,exist_ok=True)
DISTRICTS=["karak","hangu","kohistan"]
ARCH=["UNet","UNetSE","UNetMFF","UNetMFFSE","CustomSegformer"]
SHORT=["Vanilla","SE","MFF","MFF+SE","SegFormer"]
INK="#18343D"
MUTED="#455F68"
TEAL="#087F72"
BLUE="#427CA3"
ORANGE="#AB502D"
PALE="#E9F3F2"
mpl=plt.matplotlib
mpl.rcParams.update({"font.size":10,"text.color":INK,"axes.labelcolor":MUTED,
                     "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
s=pd.read_csv(HERE/"stratum_results.csv")
pair=pd.read_csv(HERE/"paired_forest_errors.csv")
probe=pd.read_csv(HERE/"probe_results.csv")
selection=pd.read_csv(HERE/"probe_selection.csv")


def page(i,title,subtitle,foot):
    f=plt.figure(figsize=(11.7,8.3))
    f.text(.055,.947,"AI-FORESTWATCH  /  FAILURE ANALYSIS",color=TEAL,size=10,weight="bold")
    f.text(.055,.885,title,size=23,weight="bold")
    f.text(.055,.837,subtitle,size=11,color=MUTED)
    f.add_artist(plt.Line2D([.055,.945],[.072,.072],transform=f.transFigure,color="#CFDDDF"))
    f.text(.055,.035,foot,color=MUTED,size=8)
    f.text(.944,.035,f"{i:02d} / 08",ha="right",color=TEAL,weight="bold",size=9)
    return f


def tbl(f,rect,heads,rows,widths):
    ax=f.add_axes(rect);ax.axis("off")
    t=ax.table(cellText=rows,colLabels=heads,colWidths=widths,cellLoc="left",
               colLoc="left",bbox=[0,0,1,1])
    t.auto_set_font_size(False);t.set_fontsize(9.6)
    for (i,j),c in t.get_celld().items():
        c.PAD=.065
        c.set_edgecolor("white")
        c.set_facecolor(INK if i==0 else (PALE if i%2 else "#F3F7F7"))
        if i==0:c.set_text_props(weight="bold",color="white")


def text(f,y,body):
    f.text(.055,y,body,size=10,color=MUTED,linespacing=1.45,va="top")


def compare(f,values,labels,box,limit=.8):
    ax=f.add_axes(box)
    at=np.arange(3)
    for j,(v,l) in enumerate(zip(values,labels)):
        offset=(j-.5)*.29
        ax.bar(at+offset,v,width=.27,color=[BLUE,TEAL][j],label=l)
        for k,x in enumerate(v):
            ax.text(k+offset,x+.014,f"{x:.1%}",ha="center",size=9)
    ax.set(xticks=at,xticklabels=[d.title() for d in DISTRICTS],ylim=(0,limit),
           ylabel="Forest recall")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=2,frameon=False)


def scores(policy,group,metric="recall"):
    a=s[(s.policy==policy)&(s.group==group)]
    return a.groupby("district")[metric].mean().reindex(DISTRICTS).to_numpy()


def pct(x):
    return f"{x:.1%}"


def heat(ax,matrix,xlabels,ylabels,title,upper):
    image=ax.imshow(matrix,vmin=0,vmax=upper,cmap="YlGnBu",aspect="auto")
    ax.set(xticks=range(len(xlabels)),xticklabels=xlabels,yticks=range(len(ylabels)),
           yticklabels=ylabels)
    ax.tick_params(length=0)
    ax.set_title(title,loc="left",weight="bold",fontsize=12,pad=11)
    for (i,j),v in np.ndenumerate(matrix):
        ax.text(j,i,f"{v:.1%}",ha="center",va="center",fontsize=9,
                color="white" if v>.64*upper else INK)
    return image


def tile_group_rows(policy,groups):
    rows=[]
    for d in DISTRICTS:
        values=[]
        for key in groups:
            x=s[(s.district==d)&(s.group==key)&(s.policy==policy)]
            values.append(f"{x.positives.iloc[0]:,} / {x.negatives.iloc[0]:,}")
        rows.append([d.title(),*values])
    return rows


def effect_summary():
    rng=np.random.default_rng(42)
    rows=[]
    for (d,a),n in probe.groupby(["district","architecture"]):
        x=n.pivot(index="tile",columns="condition",values="mean_absolute")
        for first,second in [("target_all","distant_all"),("target_nir_swir","target_visible")]:
            delta=(x[first]-x[second]).to_numpy()
            lo,hi=np.quantile(rng.choice(delta,(4000,len(delta)),replace=True).mean(1),[.025,.975])
            rows.append(dict(district=d,architecture=a,contrast=f"{first} - {second}",
                             tiles=len(x),mean=delta.mean(),lo=lo,hi=hi))
    return pd.DataFrame(rows)


def compose():
    assert len(probe)==144 and len(selection)==18
    effect=effect_summary()
    effect.to_csv(HERE/"probe_paired_bootstrap.csv",index=False)
    with PdfPages(OUT,metadata={"Title":"AI-ForestWatch failure analysis and explainability"}) as pdf:
        f=page(1,"Where the forest models fail",
               "Frozen-score diagnostics across held filename districts and a controlled input perturbation probe.",
               "Sources  /  stratum_results.csv, paired_forest_errors.csv, probe_results.csv, PROTOCOL.md")
        for x,v,k in [(.055,"45","saved checkpoints"),(.36,"292","held tiles"),(.665,"36","tile × checkpoint probes")]:
            f.text(x,.70,v,size=35,color=TEAL,weight="bold");f.text(x,.657,k,color=MUTED,size=11)
        small=scores("district_cap","size_small");large=scores("district_cap","size_large")
        b=scores("group_cap","boundary_3");i=scores("group_cap","interior_3")
        tbl(f,[.055,.32,.89,.26],["District","Small / large patch recall","Boundary / interior recall"],
            [[d.title(),f"{pct(small[j])} / {pct(large[j])}",f"{pct(b[j])} / {pct(i[j])}"]
            for j,d in enumerate(DISTRICTS)],[.25,.37,.38])
        text(f,.269,"Patch size uses one district-wide 5% cap. Boundary and interior each have a separate 5% cap.\nMeans give the five recipes and three seeds equal weight within district.")
        text(f,.167,"Exploratory results on previously inspected tiles. The perturbation probe tests score sensitivity.\nForest species, acquisition dates, and geographic footprints remain unverified.")
        pdf.savefig(f);plt.close(f)

        f=page(2,"Small Forest patches have much lower recall",
               "Forest pixels in 8-connected reference patches. All strata share the original district threshold.",
               "Sources  /  stratum_results.csv, fixed_cutoff_bootstrap.csv")
        compare(f,[small,large],["Small (≤64 pixels)","Large (≥1,024 pixels)"],[.12,.382,.81,.35])
        btab=pd.read_csv(HERE/"fixed_cutoff_bootstrap.csv")
        rows=[]
        for d in DISTRICTS:
            q=s[(s.district==d)&(s.architecture=="UNet")&(s.seed==42)&(s.policy=="district_cap")]
            n=[int(q[q.group==k].positives.iloc[0]) for k in ["size_small","size_large"]]
            v=btab[(btab.district==d)&(btab.architecture=="UNet")&(btab.high=="size_large")].iloc[0]
            rows.append([d.title(),f"{n[0]:,}",f"{n[1]:,}",f"{100*v.lo:.1f} to {100*v.hi:.1f} pp"])
        tbl(f,[.055,.166,.89,.145],["District","Small Forest pixels","Large Forest pixels","Vanilla gap, tile bootstrap 95% range"],rows,[.19,.20,.20,.41])
        text(f,.132,"Patch area can be truncated by tile edges or unknown labels. The bootstrap keeps cutoffs fixed.\nPatch groups contain reference Forest pixels only. The FPR cap applies across the district.")
        pdf.savefig(f);plt.close(f)

        f=page(3,"Boundary misses persist under a common budget",
               "Each stratum gets its own retrospective 5% FPR cap. Mixed-label tiles only.",
               "Sources  /  stratum_results.csv, tile_counts.csv.gz")
        compare(f,[b,i],["Within 3 pixels of opposite label","Interior beyond 3 pixels"],[.12,.411,.81,.322])
        rows=tile_group_rows("group_cap",["boundary_3","interior_3"])
        for j,d in enumerate(DISTRICTS):
            rows[j].append(f"{pct(scores('group_cap','boundary_1')[j])} / {pct(scores('group_cap','interior_1')[j])}")
        tbl(f,[.055,.176,.89,.154],["District","Boundary Forest / Non-Forest","Interior Forest / Non-Forest","1-pixel band / interior recall"],rows,[.14,.30,.29,.27])
        text(f,.132,"The 1-pixel check shows the same direction. Label alignment and mixed pixels can contribute to edge errors.")
        pdf.savefig(f);plt.close(f)

        f=page(4,"Spectral contrast and Forest coverage vary in value",
               "Low and high thirds are computed within district. Each tile group gets its own held 5% FPR cap.",
               "Sources  /  tile_features.csv, stratum_results.csv")
        for x,title,key in [(.105,"Forest share among known pixels","prevalence"),
                            (.565,"Forest vs Non-Forest NDVI separation","ndvi_separation")]:
            a=f.add_axes([x,.393,.365,.315])
            heat(a,np.column_stack([scores("group_cap",key+"_low"),scores("group_cap",key+"_high")]),
                 ["Low third","High third"],[d.title() for d in DISTRICTS] if x<.2 else [""]*3,title,.6)
        tbl(f,[.055,.17,.89,.148],["District","Low NDVI separation, Forest / Non-Forest",
                                 "High NDVI separation, Forest / Non-Forest"],
            tile_group_rows("group_cap",["ndvi_separation_low","ndvi_separation_high"]),[.18,.41,.41])
        text(f,.131,"NDVI separation is an absolute within-tile median difference. Group differences are descriptive.\nA high-contrast group can also differ in patch size, reference quality or scene composition.")
        pdf.savefig(f);plt.close(f)

        f=page(5,"Different models miss many of the same pixels",
               "Vanilla paired with each alternative at the same seed and district-wide 5% cap. Reference Forest pixels only.",
               "Sources  /  paired_forest_errors.csv. Each model uses its own held-label cutoff.")
        columns=["both_tp","rescue","loss","both_miss"]
        g=pair.groupby(["district","architecture","seed"])[columns].sum()
        g=g.div(g.sum(axis=1),axis=0).groupby(level=[0,1]).mean()
        for j,(key,title) in enumerate([("both_miss","Both models miss"),("rescue","Alternative detects, Vanilla misses")]):
            ax=f.add_axes([.12+j*.455,.392,.356,.316])
            heat(ax,g[key].unstack().reindex(index=DISTRICTS,columns=ARCH[1:]).to_numpy(),SHORT[1:],
                 [d.title() for d in DISTRICTS] if not j else [""]*3,title,.65 if not j else .17)
        tbl(f,[.055,.176,.89,.157],["Example pair","Both detect","Alternative only","Vanilla only","Both miss"],
            [[d.title()+" / MFF+SE",*[pct(g.loc[(d,"UNetMFFSE"),k]) for k in columns]] for d in DISTRICTS],
            [.26,.18,.19,.18,.19])
        text(f,.128,"The alternative can recover some errors while introducing different misses. This overlap uses held labels.\nIt measures complementarity and does not estimate the FPR or recall of an ensemble.")
        pdf.savefig(f);plt.close(f)

        f=page(6,"Occlusion checks what changes the scores",
               "Six selected tiles per district, two seed-42 models. Target and distant patches have the same 48 × 48 size.",
               "Sources  /  probe_results.csv, probe_selection.csv, probe_paired_bootstrap.csv")
        conditions=["target_all","target_visible","target_nir_swir","distant_all"]
        labels=["Target, all bands","Target, visible","Target, NIR/SWIR","Distant, all bands"]
        means=probe.groupby(["district","condition"]).mean_absolute.mean().unstack().reindex(index=DISTRICTS,columns=conditions)
        ax=f.add_axes([.12,.399,.80,.324])
        for j,c in enumerate(conditions):
            ax.bar(np.arange(3)+(j-1.5)*.185,means[c]*100,width=.17,label=labels[j],
                   color=[INK,BLUE,TEAL,"#A5AAAE"][j])
        ax.set(ylabel="Mean absolute score change (pp)",xticks=range(3),
               xticklabels=[d.title() for d in DISTRICTS])
        ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=4,frameon=False,fontsize=9)
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
        arr=effect[effect.contrast=="target_all - distant_all"]
        rows=[[d.title(),f"6 / {selection[selection.district==d].eligible.iloc[0]}"]+[
            f"{100*x['mean']:+.1f} pp [{100*x.lo:+.1f}, {100*x.hi:+.1f}]"
            for a in ("UNet","UNetMFFSE") for _,x in arr[(arr.district==d)&(arr.architecture==a)].iterrows()]
            for d in DISTRICTS]
        tbl(f,[.055,.175,.89,.149],["District","Sampled / eligible",
            "Vanilla local minus distant [95% range]","MFF+SE local minus distant [95% range]"],
            rows,[.13,.16,.35,.36])
        text(f,.135,"Median replacement removes within-patch variation and can be out of distribution. Derived indices were rebuilt.\nIntervals resample tiles within this selected sample. The distant control tests spatial specificity.")
        pdf.savefig(f);plt.close(f)

        f=page(7,"Perturbations can raise or lower Forest scores",
               "Effects on reference Forest inside the target patch. Values average six tiles and two checkpoints per district.",
               "Sources  /  probe_results.csv. Flips use each unperturbed district-wide cutoff.")
        signed=probe.groupby(["district","condition"]).signed.mean().unstack().reindex(index=DISTRICTS,columns=conditions)
        ax=f.add_axes([.12,.415,.80,.29])
        for j,c in enumerate(conditions):
            ax.bar(np.arange(3)+(j-1.5)*.185,signed[c]*100,width=.17,label=labels[j],
                   color=[INK,BLUE,TEAL,"#A5AAAE"][j])
        ax.axhline(0,color=MUTED,lw=.8)
        ax.set(ylabel="Signed score change (pp)",xticks=range(3),
               xticklabels=[d.title() for d in DISTRICTS])
        ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=4,frameon=False,fontsize=9)
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
        q=probe[probe.condition=="target_all"].groupby("district")[["lost_positive","gained_positive"]].mean()
        tbl(f,[.055,.178,.89,.158],["District","All-band target: mean score change","Detected → missed","Missed → detected"],
            [[d.title(),f"{100*signed.loc[d,'target_all']:+.2f} pp",pct(q.loc[d,"lost_positive"]),
              pct(q.loc[d,"gained_positive"])] for d in DISTRICTS],[.19,.38,.21,.22])
        text(f,.132,"Flips are percentages of all reference Forest pixels in the patch. The distant control is mostly\nNon-Forest, so location and land cover both differ. Band sensitivity is not a causal ranking.")
        pdf.savefig(f);plt.close(f)
        f=page(8,"Matched maps show where the score changes",
               "One selected tile per district. Vanilla UNet. Orange outlines mark the target and the distant control.",
               "Sources  /  example_*_UNet.npz. RGB is for visual inspection and uses per-tile contrast stretching.")
        for row,d in enumerate(DISTRICTS):
            with np.load(HERE/f"example_{d}_UNet.npz") as z:
                rgb=z["rgb"]; lo,hi=np.percentile(rgb,[2,98],axis=(0,1))
                rgb=np.clip((rgb-lo)/np.maximum(hi-lo,1e-8),0,1)
                origin=z["original"]; valid=z["target"]!=255
                maps=[rgb,np.where(valid,origin,np.nan),
                      np.where(valid,z["target_all"]-origin,np.nan),
                      np.where(valid,z["distant_all"]-origin,np.nan)]
                r,c,rr,cc=z["position"]
            for col,(m,title) in enumerate(zip(maps,["RGB","Original Forest score","Target score change","Distant score change"])):
                a=f.add_axes([.099+col*.212,.126+(2-row)*.215,.185,.19])
                a.imshow(m,cmap="viridis" if col==1 else "RdBu",
                         vmin=-.4 if col>=2 else 0,vmax=.4 if col>=2 else 1)
                for x,y in ([(c,r),(cc,rr)] if col==0 else [(cc,rr)] if col==3 else [(c,r)]):
                    a.add_patch(Rectangle((x,y),48,48,fill=False,edgecolor="#FA9C51",linewidth=1.3))
                a.set_axis_off()
                if row==0:a.set_title(title,fontsize=10,weight="bold")
            f.text(.055,.218+(2-row)*.215,d.title(),size=10,rotation=90,va="center")
        f.text(.12,.09,"Probability 0 to 1. Signed change −0.4 (red) to +0.4 (blue). Unknown pixels are blank in score maps.",size=9,color=MUTED)
        pdf.savefig(f);plt.close(f)
    print(OUT)


if __name__=="__main__":
    compose()



