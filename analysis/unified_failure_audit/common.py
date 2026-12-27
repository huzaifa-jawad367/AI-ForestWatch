from pathlib import Path
import csv, hashlib, json, sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree'
sys.path[:0]=[str(EXP/'architecture-improvement'),str(EXP/'diagnostics'),str(EXP/'rgb-segformer'),str(EXP),str(EXP.parent),str(EXP.parent/'experiment-A-early-step'),str(ROOT)]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def array_hash(x):
    x=np.ascontiguousarray(x)
    return hashlib.sha256(str(x.dtype).encode()+str(x.shape).encode()+x.tobytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')
def table(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not data:return
    fields=list(dict.fromkeys(k for r in data for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
def csvread(path):
    return list(csv.DictReader(Path(path).open(encoding='utf-8-sig',newline=''))) if Path(path).exists() else []
def region(name):return name.split('_2015_')[0]
def status(out,stage,**kwargs):
    from datetime import datetime,timezone
    write(out/'status.json',dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**kwargs))


def load_arrays(path):
    import pickle
    image,mask=pickle.loads(Path(path).read_bytes(),encoding='latin1')
    mask=np.asarray(mask).squeeze()
    assert image.shape[:2]==(256,256) and mask.shape==(256,256),(path,image.shape,mask.shape)
    assert set(np.unique(mask)).issubset({0,1,2}),(path,np.unique(mask))
    y=np.full(mask.shape,255,np.uint8);y[mask==1]=0;y[mask==2]=1
    return image,y
