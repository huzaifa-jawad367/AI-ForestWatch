"""Evaluate every audit checkpoint on the original small test population."""
from .common import *
from .inference import predictions
from .metrics import confusion, scores
import torch


def run(out):
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    members=[r for r in csvread(out/'small_large_membership.csv') if r['small_split']=='test']
    names=sorted(r['source_id'] for r in members)
    assert len(names)==len(set(names))==37
    write(out/'small_test_population.json',dict(source_ids=names,membership=members,
        sampling='four nonoverlapping 128x128 quadrants per 256x256 source',threshold=.5))
    path=out/'small_test_all_checkpoints.csv'
    rows=csvread(path)
    for record in read(out/'models.json'):
        if any(r['model_id']==record['model_id'] and r['checkpoint_sha256']==record['checkpoint_sha256'] for r in rows):continue
        assert digest(record['checkpoint_path'])==record['checkpoint_sha256']
        counts=[]
        for name,y,p in predictions(record,names):
            counts.append(confusion(y,p>=.5))
        rows.append(dict(model_id=record['model_id'],seed=record['seed'],modality=record['modality'],
            checkpoint_sha256=record['checkpoint_sha256'],source_tiles=37,crops=148,
            **scores(np.array(counts).sum(0))))
        table(path,rows)
        print(f"Completed {len(rows)}/27: {record['model_id']}",flush=True)
    from .report import run as report
    report(read(out/'config_resolved.yaml'),out)


if __name__=='__main__':
    run(ROOT/'analysis/unified_failure_audit/20261018T204448Z')
