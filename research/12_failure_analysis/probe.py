"""Frozen score perturbation, using the original inference geometry and masks."""
from hashlib import file_digest
import json
import sys

import numpy as np
import pandas as pd

import torch

from failure import HERE, ROOT, PILOT, load_raw, threshold

sys.path[:0] = [str(ROOT), str(PILOT)]
from data_loader.sliding_window_dataset import get_indices
from model.models.unet import UNet
from utils.training_protocol import load_checkpoint, load_normalization

PATCH = 48
ORIGINS = [(r,c) for r in range(0,129,8) for c in range(0,129,8)]
HITS = np.zeros((256,256),np.float32)
for row,col in ORIGINS:
    HITS[row:row+128,col:col+128] += 1
assert HITS.min()==1 and HITS.max()==256
BANDS={"target_all":tuple(range(11)), "target_visible":(1,2,3),
       "target_nir_swir":(4,5,6),"distant_all":tuple(range(11))}
DEVICE="cuda" if torch.cuda.is_available() else "cpu"


def eligible_patches(y, x):
    def sums(mask):
        a=np.pad(mask,((1,0),(1,0))).cumsum(0).cumsum(1)
        return a[PATCH:,PATCH:]-a[:-PATCH,PATCH:]-a[PATCH:,:-PATCH]+a[:-PATCH,:-PATCH]
    good=np.isfinite(x).all(-1)&np.any(x!=0,axis=-1)
    f=sums((y==1)&good)
    n=sums((y==0)&good)
    grid=np.zeros_like(f,dtype=bool)
    grid[::16,::16]=True
    target=np.argwhere((f>=.5*PATCH**2)&grid)
    order=np.argsort(-f[target[:,0],target[:,1]],kind="stable")
    for r,c in target[order]:
        choices=np.argwhere((n>=.8*PATCH**2)&grid)
        # Keep the two changed patches disjoint with a spatial buffer.
        choices=choices[(abs(choices[:,0]-r)>=PATCH+16)|(abs(choices[:,1]-c)>=PATCH+16)]
        if len(choices):
            rr,cc=choices[np.argmin((choices[:,0]-r)**2+(choices[:,1]-c)**2)]
            return tuple(map(int,(r,c,rr,cc)))


def altered(x, position, bands):
    out=x.copy()
    r,c=position
    area=out[r:r+PATCH,c:c+PATCH]
    for band in bands:
        area[...,band]=np.median(area[...,band])
    return out


def prepared(x, norm, clip):
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        z=(get_indices(np.nan_to_num(x)).astype(np.float32)-norm[0])/norm[1]
    return np.clip(np.nan_to_num(z,nan=0,posinf=clip,neginf=-clip),-clip,clip)


def predict(model, original, modified=None, position=None, baseline=None):
    score=np.zeros((256,256),np.float32)
    if baseline is None:
        windows_to_run=list(range(len(ORIGINS)))
        values_by_window=np.empty((len(ORIGINS),128,128),np.float32)
    else:
        windows_to_run=[k for k,(r,c) in enumerate(ORIGINS)
                        if r<position[0]+PATCH and position[0]<r+128 and
                        c<position[1]+PATCH and position[1]<c+128]
        values_by_window=baseline.copy()
    source=original if modified is None else modified
    with torch.inference_mode():
        for start in range(0,len(windows_to_run),32):
            batch=windows_to_run[start:start+32]
            windows=np.stack([source[r:r+128,c:c+128].transpose(2,0,1)
                               for r,c in (ORIGINS[k] for k in batch)])
            values=model(torch.from_numpy(windows).to(DEVICE))[1][:,1].cpu().numpy()
            assert np.isfinite(values).all()
            values_by_window[batch]=values
    for (r,c),v in zip(ORIGINS,values_by_window):
        score[r:r+128,c:c+128]+=v
    return score/HITS, values_by_window

def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert DEVICE=="cuda", "Frozen probe expects a CUDA device"
    rng=np.random.default_rng(42)
    rows, selection=[], []
    for district in ("karak","hangu","kohistan"):
        base= PILOT/"sliding-window"/f"{district}-unet-ms-s42-test-maps.npz"
        with np.load(base) as z:
            ids,truth=z["source_ids"],z["target"]
        candidates=[]
        for i in rng.permutation(len(ids)):
            x,_=load_raw(ids[i])
            bounds=eligible_patches(truth[i],x)
            if bounds is not None:
                candidates.append((i,bounds))
        sample=candidates[:6]
        selection.extend(dict(district=district,source=ids[i],eligible=len(candidates),total=len(ids),
                              row=rc[0],column=rc[1],control_row=rc[2],control_column=rc[3])
                         for i,rc in sample)
        assert len(sample)==6
        for arch in ("UNet","UNetMFFSE"):
            root=PILOT if arch=="UNet" else PILOT/"architecture-extension"
            run=f"{district}-{arch.lower()}-ms-s42"
            job=root/"jobs"/run
            cfg=json.loads((job/"config.json").read_text())
            meta=json.loads((root/"sliding-window"/f"{run}.json").read_text())
            ckpt=job/"artifacts/models"/cfg["name"]/arch/run/"checkpoints/best_val_loss.pth"
            with ckpt.open("rb") as f:
                assert file_digest(f,"sha256").hexdigest()==meta["checkpoint_sha256"]
            model=UNet(**cfg["arch"]["args"],use_mff=arch=="UNetMFFSE",use_se=arch=="UNetMFFSE")
            model.load_state_dict(load_checkpoint(ckpt,map_location="cpu")["state_dict"],strict=True)
            model=model.to(DEVICE).eval()
            with np.load(root/"sliding-window"/f"{run}-test-maps.npz") as z:
                np.testing.assert_array_equal(z["source_ids"],ids)
                np.testing.assert_array_equal(z["target"],truth)
                baseline=z["probability"]
            args=cfg["train_data_loader"]["args"]
            assert args["bands"]==list(range(1,19))
            norm=load_normalization(args["normalization_path"],args["normalization_sha256"],
                                    args["split_manifest_sha256"],args["bands"])
            clip=args["input_clip"]
            t=threshold(baseline,truth,truth!=255)
            for j,(i,(r,c,rr,cc)) in enumerate(sample):
                x,mask=load_raw(ids[i])
                y=truth[i]
                np.testing.assert_array_equal(np.where(mask==0,255,mask-1),y)
                original=prepared(x,norm,clip)
                unmodified,cached=predict(model,original)
                np.testing.assert_allclose(unmodified[y!=255],baseline[i][y!=255],atol=2e-5,rtol=1e-5)
                np.testing.assert_allclose(predict(model,original,original,(r,c),cached)[0],unmodified,atol=2e-6,rtol=1e-6)
                keep=np.zeros_like(y,dtype=bool)
                keep[r:r+PATCH,c:c+PATCH]=True
                keep &= y==1
                maps=dict(original=unmodified)
                for condition,bands in BANDS.items():
                    coords=(rr,cc) if condition=="distant_all" else (r,c)
                    changed=prepared(altered(x,coords,bands),norm,clip)
                    vals,_=predict(model,original,changed,coords,cached)
                    maps[condition]=vals
                    delta=vals[keep]-unmodified[keep]
                    before=unmodified.astype("f8")[keep]>=t
                    after=vals.astype("f8")[keep]>=t
                    rows.append(dict(district=district,architecture=arch,tile=ids[i],
                                     condition=condition,forested_pixels=int(keep.sum()),
                                     mean_absolute=float(np.abs(delta).mean()),signed=float(delta.mean()),
                                     lost_positive=float((before&~after).mean()),
                                     gained_positive=float((~before&after).mean()),
                                     max_replay_error=float(np.abs(unmodified[y!=255]-baseline[i][y!=255]).max())))
                if j==0:
                    np.savez_compressed(HERE/f"example_{district}_{arch}.npz",
                                        target=y, rgb=x[...,[3,2,1]], position=(r,c,rr,cc),
                                        **maps)
                pd.DataFrame(rows).to_csv(HERE/"probe_results.csv",index=False)
                print(district,arch,ids[i],flush=True)
            del model
            torch.cuda.empty_cache()
    pd.DataFrame(selection).to_csv(HERE/"probe_selection.csv",index=False)


if __name__=="__main__":
    main()


