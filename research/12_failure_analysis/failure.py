"""Audit archived stitched scores on common support and fixed or stratum FPR caps."""
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, label

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = HERE.parent / "09_track_b/overnight-district-pilot"
FOLDERS = [PILOT/"sliding-window", PILOT/"architecture-extension/sliding-window"]
DATA = ROOT / "Data/AI_ForestWatch/Forest-Dataset/pickle_data"


def load_raw(name):
    return pickle.loads((DATA/name).read_bytes(), encoding="latin1")


def threshold(p,y,area):
    neg=p[(y==0)&area]
    if not len(neg):
        return np.inf
    i=len(neg)-len(neg)//20-1
    return float(np.nextafter(np.float64(np.partition(neg,i)[i]),np.inf))


def groups(y, ids):
    pos,neg=y==1,y==0
    boundary=np.zeros_like(y,dtype=np.float32)
    boundary.fill(np.inf)
    small,large=np.zeros_like(pos),np.zeros_like(pos)
    prevalence, separation = [], []
    for i,name in enumerate(ids):
        tile,mask=load_raw(name)
        np.testing.assert_array_equal(np.where(mask==0,255,mask-1), y[i])
        if pos[i].any() and neg[i].any():
            boundary[i][pos[i]]=distance_transform_edt(~neg[i])[pos[i]]
            boundary[i][neg[i]]=distance_transform_edt(~pos[i])[neg[i]]
        labels,_=label(pos[i],np.ones((3,3)))
        size=np.bincount(labels.ravel())[labels]
        small[i]=pos[i]&(size<=64)
        large[i]=pos[i]&(size>=1024)
        red,nir=tile[...,3],tile[...,4]
        ok=np.isfinite(tile).all(-1)&np.any(tile!=0,axis=-1)&(abs(red+nir)>1e-7)
        fp,bg=ok&pos[i],ok&neg[i]
        ndvi=(nir-red)/(nir+red+1e-7)
        prevalence.append(pos[i].sum()/((y[i]!=255).sum()))
        separation.append(abs(np.median(ndvi[fp])-np.median(ndvi[bg]))
                          if min(fp.sum(),bg.sum())>=64 else np.nan)
    eligible=np.isfinite(separation)
    masks={"district":y!=255, "size_small":small,"size_large":large}
    for width in (1,3):
        masks[f"boundary_{width}"]=(y!=255)&(boundary<=width)
        masks[f"interior_{width}"]=(y!=255)&(boundary>width)&np.isfinite(boundary)
    # Distance for every known pixel is finite on mixed tiles.
    for metric, array in [("prevalence",prevalence),("ndvi_separation",separation)]:
        array=np.asarray(array)
        subset=np.flatnonzero(eligible)
        sorted_idx=subset[np.argsort(array[subset],kind="stable")]
        for part, indices in zip(("low","mid","high"),np.array_split(sorted_idx,3)):
            if part=="mid":
                continue
            masks[f"{metric}_{part}"]=(y!=255)&np.isin(np.arange(len(ids)),indices)[:,None,None]
    return masks,pd.DataFrame(dict(tile=ids,prevalence=prevalence,ndvi_separation=separation))


def tile_counts(y,p,area,t):
    pred=p.astype("f8")>=t
    p0=(y==0)&area
    p1=(y==1)&area
    return np.stack([p1.sum((1,2)),p0.sum((1,2)),(pred&p1).sum((1,2)),(pred&p0).sum((1,2))],axis=1)


def main():
    # A tied score group must be kept together and excluded when over budget.
    n=np.r_[np.ones(2),np.zeros(18)]
    assert (n>=threshold(n,np.zeros(20),np.ones(20,dtype=bool))).sum()==0
    roster=pd.concat([pd.read_csv(f/"comparison.csv").assign(folder=str(f)) for f in FOLDERS])
    assert len(roster)==45 and roster.run.is_unique
    rows, paired, features=[],[],[]
    for district,runs in roster.groupby("district"):
        first=runs.iloc[0]
        with np.load(Path(first.folder)/f"{first.run}-test-maps.npz") as z:
            y,ids=z["target"],z["source_ids"]
        masks,info=groups(y,ids)
        features.append(info.assign(district=district))
        predictions={}
        for run in runs.itertuples():
            with np.load(Path(run.folder)/f"{run.run}-test-maps.npz") as z:
                np.testing.assert_array_equal(z["target"],y)
                np.testing.assert_array_equal(z["source_ids"],ids)
                p=z["probability"]
            assert np.isfinite(p[y!=255]).all()
            t=threshold(p,y,masks["district"])
            total=tile_counts(y,p,masks["district"],t).sum(axis=0)
            np.testing.assert_allclose(total[2]/total[0],run.stitched_recall_ceiling_5pct,atol=1e-9)
            assert total[3]/total[1]<=.05
            predictions[run.seed,run.architecture]=p.astype("f8")>=t
            for key, area in masks.items():
                for policy in ("district_cap","group_cap"):
                    if policy=="group_cap" and (key.startswith("size") or key=="district"):
                        continue
                    ct=tile_counts(y,p,area, t if policy=="district_cap" else threshold(p,y,area))
                    if policy=="group_cap":
                        assert ct[:,3].sum()<=.05*ct[:,1].sum()
                    rows.append(pd.DataFrame(ct,columns=["positives","negatives","tp","fp"]).assign(
                        tile=ids,district=district,run=run.run,architecture=run.architecture,
                        seed=run.seed,group=key,policy=policy))
            print(run.run,flush=True)
        for seed in sorted(runs.seed.unique()):
            base=predictions[seed,"UNet"]
            for arch in sorted(set(runs.architecture)-{"UNet"}):
                other=predictions[seed,arch]
                counts=[((y==1)&z).sum((1,2)) for z in
                        (base&other,~base&other,base&~other,~base&~other)]
                paired.append(pd.DataFrame(dict(both_tp=counts[0],rescue=counts[1],
                                                   loss=counts[2],both_miss=counts[3],
                                                   district=district,architecture=arch,seed=seed,tile=ids)))
    df=pd.concat(rows,ignore_index=True)
    df.to_csv(HERE/"tile_counts.csv.gz",index=False,compression="gzip")
    pd.concat(features).to_csv(HERE/"tile_features.csv",index=False)
    pd.concat(paired).to_csv(HERE/"paired_forest_errors.csv",index=False)
    grouping=["district","architecture","seed","group","policy"]
    out=df.groupby(grouping)[["positives","negatives","tp","fp"]].sum().reset_index()
    out["recall"]=out.tp/out.positives
    out["fpr"]=out.fp/out.negatives
    out["precision"]=out.tp/(out.tp+out.fp)
    out.to_csv(HERE/"stratum_results.csv",index=False)
    rng=np.random.default_rng(42)
    effects=[]
    comparisons=[("size_large","size_small"),("interior_1","boundary_1"),("interior_3","boundary_3"),
                 ("prevalence_high","prevalence_low"),("ndvi_separation_high","ndvi_separation_low")]
    for (district,arch),d in df[df.policy=="district_cap"].groupby(["district","architecture"]):
        tiles=sorted(d.tile.unique())
        n=len(tiles)
        w=rng.multinomial(n,np.full(n,1/n),2000)
        for high,low in comparisons:
            vals=[]
            for category in (high,low):
                m=d[d.group==category].pivot(index="tile",columns="seed",values=["tp","positives"]).reindex(tiles)
                vals.append(np.nanmean((w@m.tp.to_numpy())/np.maximum(w@m.positives.to_numpy(),1),axis=1))
            delta=vals[0]-vals[1]
            lo,hi=np.quantile(delta,[.025,.975])
            effects.append(dict(district=district,architecture=arch,high=high,low=low,
                                lo=lo,hi=hi))
    pd.DataFrame(effects).to_csv(HERE/"fixed_cutoff_bootstrap.csv",index=False)


if __name__=="__main__":
    main()
