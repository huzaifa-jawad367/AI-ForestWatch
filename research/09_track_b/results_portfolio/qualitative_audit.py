"""Compare all Track B checkpoints on aligned stitched score maps."""

import hashlib
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PILOT = HERE.parent / "overnight-district-pilot"
DIRS = [PILOT / "sliding-window", PILOT / "architecture-extension/sliding-window"]
ARCH = dict(UNet="Vanilla UNet", UNetSE="UNet + SE", UNetMFF="UNet + MFF",
            UNetMFFSE="UNet + MFF + SE", CustomSegformer="SegFormer B3")
DISTRICTS = ("karak", "hangu", "kohistan")
PALETTE = ["#e4e9e8", "#118577", "#df9a36", "#535cad", "#42454a"]


def divide(n, d):
    return np.divide(n, d, out=np.full(np.shape(d), np.nan, dtype=float), where=d>0)


def load(row):
    folder = Path(row.folder)
    with np.load(folder / f"{row.run}-test-maps.npz", allow_pickle=False) as archive:
        y, p, ids = (archive[key] for key in ("target", "probability", "source_ids"))
    assert y.shape == p.shape and len(ids) == len(set(ids))
    assert np.isin(y, [0, 1, 255]).all() and np.isfinite(p[y != 255]).all()
    return y, p, ids


def strata(y):
    valid = y != 255
    pos, neg = y == 1, y == 0
    mixed = pos.any((1, 2)) & neg.any((1, 2))
    near = np.zeros_like(valid)
    for i in np.flatnonzero(mixed):
        for label, other in ((pos, neg), (neg, pos)):
            near[i] |= label[i] & (distance_transform_edt(~other[i]) <= 3)
    broad = valid & ~near & mixed[:, None, None]
    return {"all": valid, "boundary": near, "interior": broad}


def counts(y, pred, keep):
    pos, neg = (y == 1) & keep, (y == 0) & keep
    return dict(tp=(pred & pos).sum((1, 2)), fn=(~pred & pos).sum((1, 2)),
                fp=(pred & neg).sum((1, 2)), tn=(~pred & neg).sum((1, 2)))


def render(district, examples, y, ids, preds, imagery):
    fig, axes = plt.subplots(2, 7, figsize=(15.5, 5.4))
    fig.subplots_adjust(left=.025, right=.99, top=.82, bottom=.14, wspace=.065, hspace=.22)
    fig.text(.025,.955,f"{district.title()} · matched error maps across five architectures",
             fontsize=20, weight="bold", color="#17333c")
    fig.text(.025,.895,"Seed 42 · stitched stride 8 · cutoff 0.50 · identical support in all five columns",
             fontsize=12, color="#47626d")
    cmap = ListedColormap(PALETTE)
    for i, (idx, kind) in enumerate(examples):
        mask = y[idx]
        axes[i, 0].imshow(imagery[idx])
        axes[i, 0].set_title(f"{kind}\n{ids[idx]}", fontsize=9)
        axes[i, 1].imshow(np.where(mask==255,4,mask), cmap=cmap, vmin=0, vmax=4)
        axes[i, 1].set_title(f"Reference\nForest {100*(mask==1).sum()/(mask!=255).sum():.1f}%",fontsize=9)
        for j, (arch, pred) in enumerate(preds.items(), start=2):
            pred = pred[idx]
            tp = (pred & (mask == 1)).sum()
            fp = (pred & (mask == 0)).sum()
            fn = (~pred & (mask == 1)).sum()
            overlay = np.where(mask==255,4,np.where(mask==1,np.where(pred,1,2),np.where(pred,3,0)))
            axes[i, j].imshow(overlay,cmap=cmap,vmin=0,vmax=4,interpolation="nearest")
            axes[i, j].set_title(f"{ARCH[arch]}\nIoU {100*tp/(tp+fp+fn):.1f}%",fontsize=10)
        for ax in axes[i]:
            ax.set_axis_off()
    fig.legend([Patch(color=c) for c in PALETTE],
               ["Correct non-Forest", "Correct Forest", "Missed Forest", "False Forest", "Ignored"],
               loc="lower center", bbox_to_anchor=(.5,.03), ncol=5, frameon=False)
    for suffix in ("png","pdf"):
        fig.savefig(HERE / "figures" / f"09_matched_{district}.{suffix}",dpi=210)
    plt.close(fig)


def main():
    runs = pd.concat([pd.read_csv(f/"comparison.csv").assign(folder=str(f)) for f in DIRS])
    assert len(runs)==45 and runs.run.is_unique
    assert runs.groupby(["district","architecture"]).seed.apply(set).eq({42,123,2024}).all()
    tiles, summaries, choices, examples_metrics, budgets = [], [], [], [], []
    for district in DISTRICTS:
        group = runs[runs.district == district]
        y, _, ids = load(next(group.itertuples()))
        mask_groups = strata(y)
        prevalence = divide((y==1).sum((1,2)), (y!=255).sum((1,2)))
        mixed = mask_groups["interior"].any((1,2)) | mask_groups["boundary"].any((1,2))
        preds, ious = {}, {}
        for row in group.itertuples():
            target, score, source_ids = load(row)
            np.testing.assert_array_equal(source_ids, ids)
            np.testing.assert_array_equal(target, y)
            info = json.loads((Path(row.folder)/f"{row.run}.json").read_text())
            budgets.extend(dict(run=row.run, district=district, architecture=row.architecture,
                                seed=row.seed, **k) for k in info["stitched_budgets"])
            at5 = next(k for k in info["stitched_budgets"] if k["target_fpr"] == .05)
            for policy, threshold in (("default", .5), ("transferred_5pct", at5["threshold"])):
                pred = score.astype(np.float64) >= threshold
                for feature, keep in mask_groups.items():
                    c = counts(y,pred,keep)
                    unit = pd.DataFrame(c).assign(run=row.run, district=district, architecture=row.architecture,
                                                  seed=row.seed, policy=policy, stratum=feature,
                                                  source_id=ids, forest_prevalence=prevalence)
                    tiles.append(unit)
                    total = {key:int(values.sum()) for key,values in c.items()}
                    n = total
                    summaries.append(dict(run=row.run,district=district,architecture=row.architecture,
                                        seed=row.seed,policy=policy,stratum=feature,**n,
                                        recall=n["tp"]/(n["tp"]+n["fn"]),
                                        fpr=n["fp"]/(n["tn"]+n["fp"]),
                                        iou=n["tp"]/(n["tp"]+n["fp"]+n["fn"])))
                    if feature=="all":
                        expected = info["stitched"] if policy=="default" else at5
                        assert all(n[k]==expected[k] for k in n), (row.run,policy,n,expected)
                        if row.seed==42 and policy=="default":
                            ious[row.architecture] = divide(c["tp"],c["tp"]+c["fn"]+c["fp"])
                            preds[row.architecture] = pred
        preds = {name:preds[name] for name in ARCH}
        eligible = np.flatnonzero(mixed)
        median = np.median(prevalence[eligible])
        typical = min(eligible,key=lambda i:(abs(prevalence[i]-median),ids[i]))
        iou = np.stack([ious[key] for key in ARCH])
        spread = np.ptp(iou,axis=0)
        # Avoid visually dramatic artifacts driven by a handful of Forest pixels.
        candidates = [i for i in eligible if (y[i]==1).sum()>=256 and i!=typical]
        contrasting = min(candidates,key=lambda i:(-spread[i],ids[i]))
        examples = [(typical,"Median-prevalence tile"), (contrasting,"High-disagreement tile")]
        manifest = json.loads((PILOT/"folds"/district/"manifest.json").read_text())
        imagery = {}
        for i,kind in examples:
            f = ROOT / manifest["data_dir"] / str(ids[i])
            payload = f.read_bytes()
            assert hashlib.sha256(payload).hexdigest()==manifest["files"][str(ids[i])]["sha256"]
            image, raw_mask = pickle.loads(payload,encoding="latin1")
            np.testing.assert_array_equal(raw_mask[y[i]!=255],y[i][y[i]!=255]+1)
            rgb = image[:,:,[3,2,1]].astype(float)
            lo, hi = np.nanpercentile(np.where((y[i]!=255)[:,:,None],rgb,np.nan),[2,98],axis=(0,1))
            imagery[i] = np.nan_to_num(np.clip((rgb-lo)/np.maximum(hi-lo,1e-8),0,1))
            choices.append(dict(district=district,source=str(ids[i]),selection=kind,
                                prevalence=float(prevalence[i]),iou_spread=float(spread[i])))
            for arch in ARCH:
                c = counts(y[i:i+1],preds[arch][i:i+1],y[i:i+1]!=255)
                examples_metrics.append(dict(district=district, source=str(ids[i]), selection=kind,
                                             architecture=arch, iou=float(ious[arch][i]),
                                             **{key:int(v[0]) for key,v in c.items()}))
        render(district,examples,y,ids,preds,imagery)
    pd.concat(tiles).to_csv(HERE/"qualitative_tile_counts.csv.gz",index=False,compression="gzip")
    pd.DataFrame(summaries).to_csv(HERE/"qualitative_strata_by_run.csv",index=False)
    pd.DataFrame(examples_metrics).to_csv(HERE/"qualitative_example_counts.csv",index=False)
    pd.DataFrame(budgets).to_csv(HERE/"complete_track_b_budget_points.csv",index=False)
    (HERE/"qualitative_selection_all_models.json").write_text(json.dumps(choices,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
