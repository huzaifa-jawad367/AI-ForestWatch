import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
source = ROOT / "gvft.csv"
assert hashlib.md5(source.read_bytes()).hexdigest() == "30445735da90201df7d178f867fe40d9"
all_sites = pd.read_csv(source)
assert len(all_sites) == 9100 and all_sites.sampleid.is_unique
d = all_sites[~all_sites.unsure & ~all_sites.unresolved].copy()
assert len(d) == 8190
cols = [f"s{i}_v1_2020" for i in range(1, 7)]
assert np.allclose(d[cols].sum(axis=1), 1)
assert d[["ann1","ann2"]].isin(range(1,7)).all().all()
d["forest"] = d.ann1.le(4)
d = d[d.forest == d.ann2.le(4)].copy()
d["score"] = np.rint(250*d[cols[:4]].sum(axis=1)).astype(int)
assert d.score.between(0,250).all()
d["equal"] = 1.
d["area_weight"] = d.strata.map(dict(enumerate([2123.7,1797.9,204.7,118.,145.8,7644.6,1339.2],1)))/1300
d["long_band"] = pd.cut(d.lon,[-181,-60,60,181],labels=False)
d["lat_band"] = pd.cut(d.lat,[-91,-15,25,91],labels=False)
d["cell"] = (d.lat//10).astype(int).astype(str)+"/"+(d.lon//10).astype(int).astype(str)

def counts(frame, weights, t):
    y=frame.forest.to_numpy()
    w=frame[weights].to_numpy()
    p=frame.score.to_numpy()>=t
    return np.array([sum(w[y&p]),sum(w[y]),sum(w[~y&p]),sum(w[~y])])

def frontier(frame,weights):
    y=frame.forest.to_numpy()
    s=frame.score.to_numpy()
    w=frame[weights].to_numpy()
    a=np.bincount(s[y],weights=w[y],minlength=251)[::-1].cumsum()
    b=np.bincount(s[~y],weights=w[~y],minlength=251)[::-1].cumsum()
    return np.r_[0,a/a[-1]],np.r_[0,b/b[-1]],np.arange(251,-1,-1)

rng=np.random.default_rng(42)
rows=[]
coverage=[]
for (i,j),e in d.groupby(["long_band","lat_band"]):
    x1,x2=[-181,-60,60,181][i:i+2]
    y1,y2=[-91,-15,25,91][j:j+2]
    c=d[~(d.lon.between(x1-1,x2+1)&d.lat.between(y1-1,y2+1))]
    # Treat the antimeridian as wrapping between the two outer longitude bands.
    if i in (0,2):
        wrap = c.lon.ge(179) if i==0 else c.lon.le(-179)
        c=c[~(wrap&c.lat.between(y1-1,y2+1))]
    forest=int(e.forest.sum())
    nonforest=len(e)-forest
    zone=f"L{i+1}-B{j+1}"
    coverage.append(dict(zone=zone,lon_min=x1,lon_max=x2,lat_min=y1,lat_max=y2,
                         forest=forest,nonforest=nonforest,calibration_n=len(c),
                         eval_cells=e.cell.nunique(),eligible=min(forest,nonforest)>=30))
    if min(forest,nonforest)<30:
        continue
    assert not set(e.sampleid)&set(c.sampleid)
    for mode in ("equal","area_weight"):
        cr,cf,ct=frontier(c,mode)
        er,ef,_=frontier(e,mode)
        tp,n1,fp,n0=counts(e,mode,125)
        groups=list(e.groupby("cell"))
        for b in (.01,.05,.10,.20):
            cut=ct[np.searchsorted(cf,b+1e-12,side="right")-1]
            k=np.searchsorted(ef,b+1e-12,side="right")-1
            a=np.array([counts(s,mode,cut) for _,s in groups])
            v=a.sum(axis=0)
            z=a[rng.integers(0,len(a),(1200,len(a)))].sum(axis=1)
            recall=z[z[:,1]>0,0]/z[z[:,1]>0,1]
            fpr=z[z[:,3]>0,2]/z[z[:,3]>0,3]
            rows.append(dict(zone=zone,weight=mode,budget=b,threshold=cut/250,
                             default_recall=tp/n1,default_fpr=fp/n0,achieved_recall=v[0]/v[1],
                             achieved_fpr=v[2]/v[3],ceiling_recall=er[k],precision=v[0]/(v[0]+v[2]) if v[0]+v[2] else np.nan,
                             recall_ci_low=np.quantile(recall,.025),recall_ci_high=np.quantile(recall,.975),
                             fpr_ci_low=np.quantile(fpr,.025),fpr_ci_high=np.quantile(fpr,.975)))
pd.DataFrame(coverage).to_csv(ROOT/"coverage.csv",index=False)
p=pd.DataFrame(rows)
p.to_csv(ROOT/"operating_points.csv",index=False)
counts_info=dict(total=len(all_sites),resolved=len(all_sites[~all_sites.unsure & ~all_sites.unresolved]),retained=len(d),
                 eligible_zones=sum(x["eligible"] for x in coverage))
(ROOT/"verification.json").write_text(json.dumps(counts_info,indent=2),encoding="utf-8")
print(counts_info)
print(p[p.budget.eq(.05)][["weight","zone","achieved_recall","achieved_fpr","ceiling_recall"]].round(4).to_string(index=False))
