"""Original stride-8 crop-pooled evaluation on the 37 small-test sources."""
from .common import *
from .inference import build, source_loader
from .metrics import confusion, scores
import torch, gc, time


def run(out):
    from utils import encode_segmentation_target
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    population=read(out/'small_test_population.json');names=population['source_ids']
    assert len(names)==37
    path=out/'small_test_stride8_all_checkpoints.csv';rows=csvread(path)
    write(out/'small_test_stride8_protocol.json',dict(source_ids=names,source_count=37,
        crop_size=128,stride=8,coordinate_range='range(0,128,8) on both axes; last start 120',
        crops_per_source=256,total_crops=9472,threshold=.5,
        aggregation='pooled crop-pixel confusion; overlapping pixels counted repeatedly; no stitching',
        reference='Ablations/Sampling-Strategy/protocol-lr-weighting-p10/protocol_evaluation.py'))
    for record in read(out/'models.json'):
        if any(r['model_id']==record['model_id'] and r['checkpoint_sha256']==record['checkpoint_sha256'] for r in rows):continue
        started=time.monotonic()
        assert digest(record['checkpoint_path'])==record['checkpoint_sha256']
        loader=source_loader(record,names)
        paths=list(dict.fromkeys(p for p,_,_ in loader.dataset.all_images))
        assert len(paths)==37
        loader.dataset.all_images=[(p,r,c) for p in paths for r in range(0,128,8) for c in range(0,128,8)]
        loader.dataset.total_images=len(loader.dataset.all_images)
        assert len(loader.dataset)==9472
        model=build(record);counts=np.zeros(4,dtype=np.int64)
        with torch.inference_mode():
            for x,raw in loader:
                logits,prob=model(x.cuda().float())
                assert torch.isfinite(prob).all()
                y,_=encode_segmentation_target(raw,mask_unknown_labels=True)
                y=y.masked_fill(y==-100,255).numpy().astype(np.uint8)
                counts+=confusion(y,prob[:,1].cpu().numpy()>=.5)
        rows.append(dict(model_id=record['model_id'],modality=record['modality'],seed=record['seed'],
            checkpoint_sha256=record['checkpoint_sha256'],source_tiles=37,crops=9472,
            runtime_seconds=time.monotonic()-started,**scores(counts)))
        table(path,rows)
        print(f"Completed {len(rows)}/27: {record['model_id']}",flush=True)
        del model,loader;gc.collect();torch.cuda.empty_cache()
    assert len(rows)==27 and len({r['model_id'] for r in rows})==27
    assert len({int(r['valid_pixels']) for r in rows})==1
    from .report import run as report
    report(read(out/'config_resolved.yaml'),out)


if __name__=='__main__':run(ROOT/'analysis/unified_failure_audit/20261018T204448Z')
