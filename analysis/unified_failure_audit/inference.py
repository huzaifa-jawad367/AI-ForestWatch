from .common import *
from .metrics import *
import gc,time


def build(record):
    import torch
    import run_experiment_B as b
    from model import model as architectures
    from utils.training_protocol import load_checkpoint
    b.architecture_factories()
    if record['historical']:
        model=architectures.UNet(input_channels=18,num_classes=2,topology='ENC_4_DEC_4',dropout_p=.6)
        state=torch.load(record['checkpoint_path'],map_location='cpu',weights_only=True)
    else:
        cfg=record['config'];args=dict(cfg['arch']['args'])
        if cfg['arch']['type']=='ResearchUNet':
            from models import build_model
            model=build_model(**args)
        elif cfg['arch']['type']=='CustomSegformer':
            from model.models.segformer import CustomSegformer
            pinned=read(EXP/'rgb-segformer/pretrained.json');args['base_model']=pinned['snapshot_path']
            model=CustomSegformer(**args)
        else:model=getattr(architectures,cfg['arch']['type'])(**args)
        state=load_checkpoint(record['checkpoint_path'],map_location='cpu')['state_dict']
    model.load_state_dict(state,strict=True)
    return model.cuda().eval()


def source_loader(record,names):
    from base import BaseTrainDataset
    from torchvision.transforms import ToTensor
    from torch.utils.data import DataLoader
    from utils.training_protocol import load_normalization
    args=record['config']['train_data_loader']['args'] if not record['historical'] else None
    paths=[str(ROOT/'Data/AI_ForestWatch/Forest-Dataset/pickle_data'/n) for n in names]
    norm=load_normalization(args['normalization_path'],args['normalization_sha256'],args['split_manifest_sha256'],args['bands']) if args else None
    dataset=BaseTrainDataset(paths,None,128,128,args['bands'] if args else list(range(1,19)),2,True,mode='test',transforms=ToTensor(),frozen_samples=[(p,r,c) for p in paths for r,c in [(0,0),(0,128),(128,0),(128,128)]],normalization=norm,input_clip=10.)
    return DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0)


def predictions(record,names):
    import torch
    from utils import encode_segmentation_target
    model=build(record);loader=source_loader(record,names)
    targets=[];probabilities=[]
    with torch.inference_mode():
        for x,raw in loader:
            logits,prob=model(x.cuda().float())
            assert torch.isfinite(logits).all() and torch.isfinite(prob).all()
            assert torch.allclose(prob,logits.softmax(1),atol=1e-6)
            assert torch.allclose(prob.sum(1),torch.ones_like(prob[:,0]),atol=1e-6)
            assert prob.min()>=0 and prob.max()<=1
            y,_=encode_segmentation_target(raw,mask_unknown_labels=True)
            y=y.masked_fill(y==-100,255).numpy().astype(np.uint8)
            targets.extend(y);probabilities.extend(prob[:,1].cpu().numpy().astype(np.float32))
    del model,loader;gc.collect();torch.cuda.empty_cache()
    for i,name in enumerate(names):
        yield name,reconstruct(targets[i*4:i*4+4]),reconstruct(probabilities[i*4:i*4+4])


def preflight(cfg,out):
    import torch
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    records=read(out/'models.json');source=next(s for s in csvread(out/'source_inventory.csv') if s['split']=='val')
    checks=[]
    for record in records:
        assert digest(record['checkpoint_path'])==record['checkpoint_sha256']
        name,y,p=next(predictions(record,[source['source_id']]))
        _,expected=load_arrays(source['path']);np.testing.assert_array_equal(y,expected)
        assert array_hash(y)==source['mask_sha256']
        checks.append(dict(model_id=record['model_id'],source_id=name,mask_sha256=array_hash(y),probability_sha256=array_hash(p),shape=list(p.shape),dtype=str(p.dtype),strict_model_load=True,unknown_excluded=True))
        write(out/'preflight.json',dict(status='running',models=checks))
        status(out,'model_preflight',model=record['model_id'],completed=len(checks),total=len(records))
    write(out/'preflight.json',dict(status='passed',gate='A',models=checks))
    with (out/'INVENTORY.md').open('a',encoding='utf-8') as f:f.write('\nGate A passed: every included model strictly loads, produces finite normalized probabilities, and reconstructs the same source labels and pixel coordinates. See preflight.json.\n')


def references(record):
    if record['historical']:return None
    for path in [EXP/'diagnostics/checkpoint_policy_validation.csv',Path(record['config_path']).parent/'metrics.csv',Path(record['config_path']).parent/'eval_mode_results.csv']:
        for r in csvread(path):
            if r.get('split')=='val' and r.get('policy')=='best_val_loss' and r.get('checkpoint_sha256')==record['checkpoint_sha256']:return r
    config=record['config'];root=Path(record['config_path']).parent
    path=root/'artifacts/models'/config['name']/config['arch']['type']/record['model_id']/'validation_metrics.csv'
    for r in csvread(path):
        if int(r['global_step'])==int(record['step']):
            r['miou']=r['mean_iou'];return r
    return None


def infer(cfg,out):
    import torch
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert read(out/'preflight.json')['status']=='passed'
    inventory=csvread(out/'source_inventory.csv');sources={s['source_id']:s for s in inventory}
    names=[s['source_id'] for s in inventory if s['split']=='val'];reproduction=[];global_rows=[];tile_rows=[];cache_manifest=[]
    for source_id in names:
        assert digest(sources[source_id]['path'])==sources[source_id]['sha256'],'Source changed after inventory: '+source_id
    prior_manifest=read(out/'cache_manifest.json') if (out/'cache_manifest.json').exists() else []
    prior={(r['model_id'],r['source_id']):r for r in prior_manifest}
    for record in read(out/'models.json'):
        name=record['model_id'];directory=out/'cache'/name;directory.mkdir(parents=True,exist_ok=True)
        assert digest(record['checkpoint_path'])==record['checkpoint_sha256'],'Checkpoint changed after inventory'
        provenance=directory/'provenance.json'
        expected=dict(checkpoint_sha256=record['checkpoint_sha256'],config_sha256=record.get('config_sha256','historical raw'),source_manifest_sha256=digest(EXP/'split_manifest.json'))
        if provenance.exists():assert read(provenance)==expected,'Cache preprocessing/checkpoint provenance changed'
        for n in names:
            path=directory/(n+'.npz')
            if path.exists() and not provenance.exists():
                reference=prior.get((name,n))
                assert reference and reference['checkpoint_sha256']==record['checkpoint_sha256'] and reference['sha256']==digest(path),'Unverified partial cache; inspect rather than reuse'
        write(provenance,expected)
        missing=[n for n in names if not (directory/(n+'.npz')).exists()]
        if missing:
            for source_id,y,p in predictions(record,missing):
                assert array_hash(y)==sources[source_id]['mask_sha256']
                np.savez_compressed(directory/(source_id+'.npz'),p_forest=p,pred_0p5=p>=.5,target=y,valid=y!=255)
        counts=[]
        for source_id in names:
            path=directory/(source_id+'.npz')
            with np.load(path) as a:
                y,p=a['target'],a['p_forest'];assert array_hash(y)==sources[source_id]['mask_sha256']
                assert p.dtype==np.float32 and p.shape==(256,256) and np.isfinite(p).all()
                c=confusion(y,p>=.5);counts.append(c)
            tile_rows.append(dict(model_id=name,source_id=source_id,region=region(source_id),split='val',historical=record['historical'],membership='unknown' if record['historical'] else 'known_val',**scores(c)))
            cache_manifest.append(dict(model_id=name,source_id=source_id,path=str(path.relative_to(out)),sha256=digest(path),mask_sha256=sources[source_id]['mask_sha256'],checkpoint_sha256=record['checkpoint_sha256'],dtype='float32',axes='row,column',forest_channel=1,threshold=.5))
        aggregate=scores(np.array(counts).sum(0));global_rows.append(dict(model_id=name,architecture=record['architecture'],modality=record['modality'],seed=record['seed'],historical=record['historical'],source_tiles=len(names),**aggregate))
        reference=references(record)
        for metric in ('accuracy','precision_forest','recall_forest','f1_forest','iou_forest','miou'):
            delta=aggregate[metric]-float(reference[metric]) if reference else None
            reproduction.append(dict(model_id=name,metric=metric,recomputed=aggregate[metric],reference=float(reference[metric]) if reference else '',delta=delta,tolerance=1e-5,status='passed' if reference and abs(delta)<=1e-5 else 'no_same_split_reference' if reference is None else 'BLOCKED_discrepancy'))
        table(out/'metrics_reproduction.csv',reproduction);table(out/'global_metrics.csv',global_rows);table(out/'per_tile_metrics.csv',tile_rows);write(out/'cache_manifest.json',cache_manifest)
        if any(r['status']=='BLOCKED_discrepancy' and r['model_id']==name for r in reproduction):raise RuntimeError('Gate B discrepancy: '+name)
        status(out,'validation_inference',completed_models=len(global_rows),model=name,total_models=len(read(out/'models.json')))
    regional=[]
    for name in {r['model_id'] for r in tile_rows}:
        for reg in {r['region'] for r in tile_rows}:
            group=[r for r in tile_rows if r['model_id']==name and r['region']==reg]
            regional.append(dict(model_id=name,region=reg,source_tiles=len(group),aggregation='micro pooled pixels',**scores(np.array([[r[k] for k in ('tn','fp','fn','tp')] for r in group]).sum(0)),macro_forest_iou=float(np.nanmean([r['iou_forest'] for r in group]))))
    table(out/'per_region_metrics.csv',regional)
    write(out/'gate_B.json',dict(status='passed',note='All available same-checkpoint validation references reproduced. Missing historical validation reference flagged; historical preprocessing is descriptive.',models=len(global_rows)))
