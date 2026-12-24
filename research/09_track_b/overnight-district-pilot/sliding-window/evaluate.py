"""Evaluate all 18 Track B checkpoints with overlapping 128 px windows."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_queue as q
from metrics import at_threshold, curve
from utils import encode_segmentation_target
from utils.training_protocol import load_normalization, sha256_file

OUT = Path(__file__).resolve().parent
ORIGINS = [(r,c) for r in range(0,129,8) for c in range(0,129,8)]
ROSTER = [(q.run_id(d,a).rsplit("-s",1)[0]+f"-s{s}",d,a,s)
          for s in (42,123,2024) for d,a in q.JOBS]


def write(name,value):
    q.write(OUT/name,value)


def from_counts(counts):
    tn,fp,fn,tp=map(int,counts)
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/(tn+fp+fn+tp),
                forest_iou=tp/(tp+fn+fp),recall=tp/(tp+fn),fpr=fp/(fp+tn),
                precision=tp/(tp+fp) if tp+fp else None)


def predict(model, device, d, args, names, y, norm, legacy):
    paths=[str(Path(args["data_dir"])/name) for name in names]
    coords=[(p,r,c) for p in paths for r,c in ORIGINS]
    ds=d.BaseTrainDataset(paths,None,128,128,args["bands"],2,True,mode="test",
                           transforms=d.ToTensor(),frozen_samples=coords,
                           normalization=norm,input_clip=args["input_clip"])
    loader=DataLoader(ds,batch_size=32,shuffle=False,num_workers=0)
    score=np.zeros(y.shape,dtype=np.float32)
    hits=np.zeros((256,256),dtype=np.uint16)
    for row,col in ORIGINS:
        hits[row:row+128,col:col+128]+=1
    assert hits.min()==1 and hits.max()==256
    counts=np.zeros((len(names),4),dtype=np.int64)
    crops=0
    with torch.inference_mode():
        for x,raw in loader:
            _,p=model(x.to(device,dtype=torch.float32))
            assert torch.isfinite(p).all()
            p=p[:,1].cpu().numpy()
            truth,_=encode_segmentation_target(raw,mask_unknown_labels=True,unknown_label=0,
                                                 ignore_index=-100,num_classes=2)
            truth=truth.masked_fill(truth==-100,255).numpy()
            for j,prob in enumerate(p):
                i,k=divmod(crops+j,len(ORIGINS))
                r,c=ORIGINS[k]
                target=y[i,r:r+128,c:c+128]
                np.testing.assert_array_equal(target,truth[j])
                score[i,r:r+128,c:c+128]+=prob
                if legacy and r<128 and c<128:
                    known=target!=255
                    counts[i]+=np.bincount(2*target[known]+(prob[known]>=.5),minlength=4)
            crops+=len(p)
    assert crops==len(coords)
    return score/hits.astype(np.float32),counts


def run(run_id,district,arch,seed):
    directory=q.OUT/"jobs"/run_id
    original=directory/"evaluation"
    c=q.read(directory/"config.json")
    checkpoint=directory/"artifacts/models"/c["name"]/arch/run_id/"checkpoints/best_val_loss.pth"
    base=q.read(original/"test.json")
    ck=sha256_file(checkpoint)
    assert ck==base["checkpoint_sha256"]
    _,d=q.modules()
    d.config=lambda _:c
    model,_=d.load_model(dict(run_id=run_id,architecture=arch,seed=seed),checkpoint)
    args=c["train_data_loader"]["args"]
    norm=load_normalization(args["normalization_path"],args["normalization_sha256"],args["split_manifest_sha256"],args["bands"])
    plan=q.read(q.fold(district)/"plan.json")
    manifest=q.read(q.fold(district)/"manifest.json")
    maps={}
    for split, expected in (("test",manifest["splits"]["test"]["file_ids"]),("calibration",list(plan["calibration"]))):
        path=original/"maps"/f"{run_id}_{split}_best_val_loss.npz"
        with np.load(path,allow_pickle=False) as data:
            names=data["source_ids"].tolist()
            y=data["target"]
            original_scores=data["probability"]
        assert names==expected
        for name in names:
            digest=plan["calibration"][name] if split=="calibration" else manifest["files"][name]["sha256"]
            assert sha256_file(Path(args["data_dir"])/name)==digest
        p,counts=predict(model,d.DEVICE,d,args,names,y,norm,split=="test")
        maps[split]=(y,p,counts,original_scores,names)
        print(f"{run_id}: {split} {len(names)*289} windows",flush=True)
    yt,pt,ct,baseline,nt=maps["test"]
    yc,pc,_,_,nc=maps["calibration"]
    assert not set(nt)&set(nc)
    default=at_threshold(yt,baseline,.5)
    assert [default[k] for k in ("tn","fp","fn","tp")]==[base[k] for k in ("tn","fp","fn","tp")]
    cal=curve(yc,pc)
    test=curve(yt,pt)
    budgets=[]
    for b in (.01,.05,.10,.20):
        ci=np.searchsorted(cal["fpr"],b,side="right")-1
        ti=np.searchsorted(test["fpr"],b,side="right")-1
        t=float(cal["threshold"][ci])
        budgets.append(dict(target_fpr=b,threshold=t,calibration_fpr=float(cal["fpr"][ci]),
                            ceiling_recall=float(test["recall"][ti]),**at_threshold(yt,pt,t)))
    np.savez_compressed(OUT/f"{run_id}-test-maps.npz",source_ids=nt,target=yt,probability=pt,
                        legacy_counts=ct)
    return dict(run=run_id,district=district,architecture=arch,seed=seed,
                checkpoint_sha256=ck,test_tiles=len(nt),calibration_tiles=len(nc),
                quadrant=default,stitched=at_threshold(yt,pt,.5),legacy=from_counts(ct.sum(axis=0)),
                stitched_ap=test["ap"],stitched_ap_prior_025=test["ap_prior_025"],
                stitched_auc=test["auc"],stitched_budgets=budgets)


def aggregate():
    results=[]
    for run_id,*_ in ROSTER:
        p=OUT/f"{run_id}.json"
        if not p.is_file():
            continue
        row=q.read(p)
        out={k:row[k] for k in ("run","district","architecture","seed","test_tiles","checkpoint_sha256","stitched_ap")}
        for protocol in ("quadrant","stitched","legacy"):
            out.update({f"{protocol}_{m}":row[protocol][m] for m in ("accuracy","forest_iou","recall","fpr","precision")})
        at5=row["stitched_budgets"][1]
        out.update(stitched_recall_at_5pct_calibrated=at5["recall"],
                   stitched_realized_fpr=at5["fpr"],stitched_recall_ceiling_5pct=at5["ceiling_recall"])
        results.append(out)
    if results:
        tmp=OUT/"comparison.tmp"
        with tmp.open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        tmp.replace(OUT/"comparison.csv")


def ready():
    while True:
        states=[q.read(q.OUT/n) if (q.OUT/n).is_file() else {}
                for n in ("status.json","status-s123.json","status-s2024.json")]
        if all(s.get("stage")=="finished" for s in states):
            return
        write("status.json",dict(stage="waiting for training to release the GPU",remaining=18))
        time.sleep(30)


if __name__=="__main__":
    if "--check" in sys.argv:
        assert len(ROSTER)==18 and len(ORIGINS)==289
        sample=q.read(q.OUT/"jobs/karak-unet-ms-s42/evaluation/test.json")
        for key,value in from_counts([sample[k] for k in ("tn","fp","fn","tp")]).items():
            if key in sample: assert np.isclose(sample[key],value)
        print("Roster, window count, and metric calculations verified.")
        sys.exit(0)
    ready()
    failures={}
    for index,job in enumerate(ROSTER,1):
        name=job[0]
        if (OUT/f"{name}.json").is_file():
            continue
        if not (q.OUT/"jobs"/name/"evaluation/operating_points.json").is_file():
            failures[name]="Missing completed baseline evaluation"
            continue
        write("status.json",dict(stage="evaluating",active=name,index=index,total=18,failures=failures))
        try:
            started=time.perf_counter()
            result=run(*job)
            write(f"{name}.json",result|{"runtime_seconds":time.perf_counter()-started})
            aggregate()
        except Exception as exc:
            failures[name]=str(exc)
            traceback.print_exc()
        torch.cuda.empty_cache()
    aggregate()
    write("status.json",dict(stage="finished",completed=sum((OUT/f"{x[0]}.json").is_file() for x in ROSTER),total=18,failures=failures))

