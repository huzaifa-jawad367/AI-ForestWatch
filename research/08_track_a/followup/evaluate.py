"""Evaluate source-disjoint local calibration on all frozen Track B maps."""
import json
import time

import numpy as np
import pandas as pd

from cache_remote import HERE, CACHE, roster, read

MODES = ((2,.05),(4,.01),(4,.05),(4,.10),(4,.20),(8,.05))
METHODS = ("remote", "pooled", "local", "shrinkage", "safeguard")
EMPTY = np.nextafter(np.float32(1), np.float32(2))


def count(samples, threshold):
    return sum(len(a) - np.searchsorted(a, threshold) for a in samples)


def cutoff(sources, weights, cap):
    """Find the first representable float32 cutoff that meets the budget."""
    lo, hi = 0, int(EMPTY.view(np.uint32))
    if len(sources) == 1:
        a = sources[0]
        k = int(np.floor(cap*len(a)))
        return np.nextafter(a[len(a)-k-1], np.float32(np.inf))
    while lo < hi:
        mid = (lo+hi)//2
        threshold = np.uint32(mid).view(np.float32)
        above = sum(w*(len(a)-np.searchsorted(a, threshold)) for a,w in zip(sources,weights))
        if above <= cap + 1e-13:
            hi = mid
        else:
            lo = mid+1
    return np.uint32(lo).view(np.float32)


def splits(ids, target):
    total = (target!=255).sum((1,2))
    assert (total>0).all()
    prevalence = (target==1).sum((1,2))/total
    rng = np.random.default_rng(4201)
    order = np.argsort(prevalence, kind="stable")
    folds = np.empty(len(ids), dtype=int)
    for base in range(0,len(ids),3):
        block = order[base:base+3]
        folds[block] = rng.permutation(3)[:len(block)]
    rng = np.random.default_rng(4202)
    return [
        {"fold":i,"evaluation":list(ids[folds==i]),
         "draws":[list(rng.choice(ids[folds!=i],8,replace=False)) for _ in range(10)]}
        for i in range(3)
    ]


def one(folder, row):
    run, district = row["run"], row["district"]
    archived = read(folder/"sliding-window"/f"{run}.json")
    with np.load(folder/"sliding-window"/f"{run}-test-maps.npz",allow_pickle=False) as data:
        ids, y, p = [data[k] for k in ("source_ids","target","probability")]
    with np.load(CACHE/f"{run}.npz",allow_pickle=False) as data:
        remote_y, remote_p = data["target"], data["probability"]
        assert str(data["checkpoint_sha256"]) == archived["checkpoint_sha256"]
        assert not set(ids)&set(data["source_ids"])
    remote = np.sort(remote_p[remote_y==0])
    del remote_p, remote_y
    neg = {name:np.sort(s[t==0]) for name,t,s in zip(ids,y,p)}
    pos = {name:np.sort(s[t==1]) for name,t,s in zip(ids,y,p)}
    manifest = splits(ids,y)
    frozen = HERE/"manifests"/f"{district}.json"
    if frozen.exists():
        assert manifest==read(frozen)
    else:
        frozen.write_text(json.dumps(manifest,indent=2),encoding="utf8")
    fixed = {x["target_fpr"]:x["threshold"] for x in archived["stitched_budgets"]}
    output = []
    for block in manifest:
        held = block["evaluation"]
        hn = [neg[name] for name in held]
        hp = [pos[name] for name in held]
        assert sum(map(len,hn)) and sum(map(len,hp))
        negative = np.sort(np.concatenate(hn))
        ceilings = {b:count(hp,cutoff([negative],[1],b)) for b in fixed}
        for draw, local_ids in enumerate(block["draws"]):
            assert not set(local_ids)&set(held)
            for k,b in MODES:
                local = [neg[name] for name in local_ids[:k] if len(neg[name])]
                ln = sum(map(len,local))
                rn = len(remote)
                pools = [remote,*local]
                pooled = cutoff(pools,[1/(ln+rn)]*len(pools),b)
                fallback = len(local)<3
                if ln:
                    loc = cutoff(local,[1/ln]*len(local),b)
                    alpha = k/(k+4)
                    shrink = cutoff(pools,[(1-alpha)/rn]+[alpha/ln]*len(local),b)
                else:
                    loc = shrink = np.float32(fixed[b])
                guarded = pooled
                if not fallback:
                    guard_cuts = [loc]
                    for i, omitted in enumerate(local):
                        others = local[:i]+local[i+1:]
                        guard_cuts.append(cutoff(others,[1/(ln-len(omitted))]*len(others),b))
                    guarded = max(guard_cuts)
                for method,t in zip(METHODS,(fixed[b],pooled,loc,shrink,guarded)):
                    for name, sn, sp in zip(held,hn,hp):
                        fp,tp = (len(a)-np.searchsorted(a,np.float32(t)) for a in (sn,sp))
                        output.append((run,district,row["architecture"],int(row["seed"]),
                                       block["fold"],draw,k,b,method,name,float(t),tp,fp,
                                       len(sp)-tp,len(sn)-fp,ceilings[b],fallback if method=="safeguard" else False))
    columns = "run district architecture seed fold draw tiles budget method source threshold tp fp fn tn ceiling_tp fallback".split()
    return pd.DataFrame(output,columns=columns)


def verify():
    x=np.array([0,.25,.5,.5,.8],dtype=np.float32)
    t=cutoff([x],[1],.4)
    assert count([x],t)==1
    assert cutoff([x],[1],0)>x.max()
    z=np.array([0,.5,1],dtype=np.float32)
    t=cutoff([x,z],[1/8,1/8],.25)
    assert count([x,z],t)==2
    assert count([x,z],np.nextafter(t,np.float32(-np.inf)))>2


def main():
    verify()
    dst = HERE/"per_run"
    dst.mkdir(exist_ok=True)
    (HERE/"manifests").mkdir(exist_ok=True)
    jobs=list(roster())
    while True:
        waiting = []
        for folder,row in jobs:
            name = row["run"]
            final = dst/f"{name}.csv.gz"
            if final.exists():
                continue
            if not (CACHE/f"{name}.npz").exists():
                waiting.append(name)
                continue
            started=time.perf_counter()
            tmp = dst/f"{name}.tmp.csv.gz"
            one(folder,row).to_csv(tmp,index=False,compression="gzip")
            tmp.replace(final)
            print(f"DONE {name} {time.perf_counter()-started:.1f} seconds",flush=True)
        if not waiting:
            break
        time.sleep(15)
    from summarize import report
    report(dst)


if __name__=="__main__":
    main()
