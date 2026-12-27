"""Validation-only sensitivity to selected skip branches, no weight updates."""
from .common import *
from .inference import build, source_loader
from .metrics import confusion,scores
import torch,gc


def run(out,decoder=False):
    from utils import encode_segmentation_target
    names=sorted(r['source_id'] for r in csvread(out/'source_inventory.csv') if r['split']=='val')
    rows=[]
    for record in read(out/'models.json'):
        eligible=['vanilla-unet-ms-s42','unet-se-ms-s42','unet-mff-se-ms-s42'] if decoder else ['unet-mff-se-ms-s42','unet-mff-se-ms-s123','unet-mff-se-ms-s2024']
        if record['model_id'] not in eligible:continue
        assert digest(record['checkpoint_path'])==record['checkpoint_sha256']
        model=build(record);loader=source_loader(record,names)
        baseline=[]
        for branch in (['baseline','decoder_4','decoder_3'] if decoder else ['baseline','mff4','mff1']):
            if branch=='mff1' and record['seed']!=42:continue
            hook=getattr(model,branch).register_forward_hook(lambda m,a,o:torch.zeros_like(o)) if branch!='baseline' else None
            counts=np.zeros(4,dtype=np.int64);disagreements=changes=valid_total=0;maxdelta=0.
            with torch.inference_mode():
                for i,(x,raw) in enumerate(loader):
                    _,p=model(x.cuda().float());p=p[:,1].cpu().numpy()
                    y,_=encode_segmentation_target(raw,mask_unknown_labels=True)
                    y=y.masked_fill(y==-100,255).numpy().astype(np.uint8)
                    v=y!=255;counts+=confusion(y,p>=.5)
                    if branch=='baseline':baseline.append(p.copy())
                    else:
                        d=np.abs(p-baseline[i]);maxdelta=max(maxdelta,float(d[v].max()))
                        changes+=int(((d>1e-6)&v).sum());disagreements+=int((((p>=.5)!=(baseline[i]>=.5))&v).sum())
                    valid_total+=int(v.sum())
            if hook:hook.remove()
            rows.append(dict(model_id=record['model_id'],zeroed_branch=branch,
                changed_predictions=disagreements,changed_probabilities_gt_1e6=changes,max_abs_probability_delta=maxdelta,
                **scores(counts)))
            table(out/('pipeline_decoder_sensitivity.csv' if decoder else 'pipeline_branch_sensitivity.csv'),rows)
        del model,loader;gc.collect();torch.cuda.empty_cache()
    print('Validation branch-sensitivity diagnostics complete.',flush=True)


if __name__=='__main__':run(ROOT/'analysis/unified_failure_audit/20261018T204448Z',decoder='--decoder' in sys.argv)
