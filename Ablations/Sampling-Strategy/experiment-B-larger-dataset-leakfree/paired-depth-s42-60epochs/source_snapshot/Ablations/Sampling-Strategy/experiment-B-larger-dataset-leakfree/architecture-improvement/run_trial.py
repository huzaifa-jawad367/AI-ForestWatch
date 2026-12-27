"""One isolated, resumable, fixed-budget training trial and validation evaluation."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time

from common import *
from models import build_model, EfficientMFFBlock
import run_experiment_B as base_experiment
from run_followup import FollowupTrainer
from parse_config import ConfigParser
from sampling import make_loader
import train
from torch.utils.data import Dataset


class QuarterTurns(Dataset):
    def __init__(self, original):self.original=original
    def __len__(self):return len(self.original)
    def __getitem__(self,index):
        x,y=self.original[index]
        k=int(np.random.randint(0,4))
        return torch.rot90(x,k,(-2,-1)).contiguous(),torch.rot90(y,k,(-2,-1)).contiguous()


class ReflectanceJitter:
    """Perturb raw reflectance before derived indices and normalization, per crop."""
    def __init__(self, array):self.array=array;self.shape=array.shape
    def __getitem__(self,key):
        raw=self.array[key][:,:,:11].astype(np.float32,copy=True)
        gain=float(np.random.uniform(.9,1.1))
        band_gains=np.random.uniform(.98,1.02,size=9).astype(np.float32)
        raw[:,:,:9]=np.clip(raw[:,:,:9]*(gain*band_gains),0,1)
        # BaseTrainDataset recomputes its seven indices from these eleven bands.
        # Thermal bands 10/11, mask, and nodata zeros are unchanged.
        return raw


class NullWriter:
    def close(self):pass
    def flush(self):pass
    def add_scalar(self,*a,**kw):pass


class ResearchTrainer(FollowupTrainer):
    def __init__(self,*a,**kw):
        # The parent epoch trainer creates a writer before restoring global steps.
        # Defer writer creation to avoid purging step histories at an epoch index.
        import trainer.trainer as tm
        import early_step_trainer as em
        from torch.utils.tensorboard import SummaryWriter
        saved_tm,saved_em=tm.SummaryWriter,em.SummaryWriter
        tm.SummaryWriter=lambda *a,**k:NullWriter()
        em.SummaryWriter=lambda *a,**k:NullWriter()
        try:super().__init__(*a,**kw)
        finally:tm.SummaryWriter,em.SummaryWriter=saved_tm,saved_em
        self.tb_writer=SummaryWriter(str(self.output_dir/'tensorboard_logs'),purge_step=self.global_step+1 if self.config.resume else None)


def config_for(spec,seed,run_root):
    cfg=base_experiment.make_config('UNetMFFSE',seed,f"{spec['name']}-s{seed}",27900,list(range(465,27901,465)))
    cfg['arch']={'type':'ResearchUNet','args':spec['architecture']}
    cfg['trainer']['save_dir']=str(run_root/'artifacts')
    cfg['sampling_ablation']['history_path']=str(run_root/'sampling_epochs.jsonl')
    cfg['experiment_A']['experiment_id']='B-architecture-improvement'
    cfg['experiment_B'].update(experiment_id='B-architecture-improvement',architecture=spec['name'])
    cfg['architecture_improvement']=dict(spec=spec,seed=seed,test_used_for_selection=False)
    if not spec['architecture']['use_mff'] and not spec['architecture']['use_se']:
        initial=EXP/'jobs'/f'vanilla-unet-ms-s{seed}'/'artifacts/models/ExperimentB_ForestDataset1162_UNet_MS_v3/UNet'/f'vanilla-unet-ms-s{seed}'/'initialization.json'
        if initial.exists():
            cfg['experiment_A']['expected_initial_state_sha256']=read_json(initial)['state_sha256']
    base_experiment.pin_config_hash(cfg)
    return cfg


def memory_smoke(spec,root):
    fix_seed(42)
    model=build_model(**spec['architecture']).cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    torch.cuda.reset_peak_memory_stats()
    x=torch.randn(32,18,128,128,device='cuda')
    logits,prob=model(x)
    loss=logits.square().mean();loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True);optimizer.step()
    errors=[]
    # Check the mathematically equivalent order of projection/interpolation.
    for block in model.modules():
        if isinstance(block,EfficientMFFBlock):
            block.eval()
            features=[torch.randn(2,c,16//(2**i),16//(2**i),device='cuda') for i,c in enumerate([64,128,256,512])]
            with torch.inference_mode():
                new=block(features,(8,8))
                old_features=[torch.nn.functional.interpolate(p(f),size=(8,8),mode='bilinear',align_corners=False) for p,f in zip(block.proj_convs,features)]
                old=block.relu(block.bn1(block.conv1x1(torch.cat(old_features,dim=1))))
                old=block.relu(block.bn2(block.conv3x3(old)))
                errors.append(float((new-old).abs().max()))
    if errors and max(errors)>1e-4:raise RuntimeError(f'MFF interpolation equivalence failed: {errors}')
    atomic_json(root/'memory_smoke.json',dict(batch_size=32,input_shape=[32,18,128,128],fp32=True,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,output_shape=list(logits.shape),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        interpolation_projection_max_abs_error=max(errors) if errors else None,status='passed'))
    del model,optimizer,x,logits,prob,loss;gc.collect();torch.cuda.empty_cache()


def evaluate_trial(root,cfg,spec,seed,model_path):
    import run_diagnostics as d
    d.HERE=root/'evaluation';d.HERE.mkdir(exist_ok=True)
    original_reader=d.config
    run_id=root.name
    d.config=lambda job:cfg if job['run_id']==run_id else original_reader(job)
    job=dict(run_id=run_id,architecture='ResearchUNet',seed=seed)
    evaluated=[]
    for split in ('train','val'):
        loader=d.loader(split)
        evaluated.append(d.evaluate(job,model_path/'checkpoints/best_val_loss.pth',loader,split,'best_val_loss',save_maps=(split=='val')))
        del loader;gc.collect()
    write_rows(root/'eval_mode_results.csv',evaluated)
    summary=read_json(model_path/'training_summary.json')
    selected=summary['best_checkpoints']['best_val_loss']
    baseline=next(r for r in rows(EXP/'diagnostics/checkpoint_policy_validation.csv') if r['architecture']=='UNet' and int(r['seed'])==seed and r['policy']=='best_val_loss')
    val=evaluated[1]
    row=dict(trial=spec['name'],seed=seed,augmentation=spec.get('augmentation','A1'),best_epoch=selected['budget_epoch'],
        stopped_epoch=summary['budget_epoch'],optimizer_steps=summary['total_optimizer_steps'],
        val_loss=val['loss'],precision_forest=val['precision_forest'],recall_forest=val['recall_forest'],
        f1_forest=val['f1_forest'],iou_forest=val['iou_forest'],mean_iou=val['miou'],
        precision_nonforest=val['precision_nonforest'],recall_nonforest=val['recall_nonforest'],
        f1_nonforest=val['f1_nonforest'],iou_nonforest=val['iou_nonforest'],accuracy=val['accuracy'],
        train_loss=evaluated[0]['loss'],train_f1=evaluated[0]['f1_forest'],train_iou=evaluated[0]['iou_forest'],
        gap_f1=evaluated[0]['f1_forest']-val['f1_forest'],runtime_minutes=summary['runtime_seconds']/60,
        iou_delta=val['iou_forest']-float(baseline['iou_forest']),
        loss_delta=val['loss']-float(baseline['loss']),miou_delta=val['miou']-float(baseline['miou']),
        recall_delta=val['recall_forest']-float(baseline['recall_forest']),
        baseline_reference='original Vanilla same seed; augmented paired controls additionally required' if spec.get('augmentation','A1')!='A1' else 'original Vanilla same seed, frozen protocol',
        checkpoint_path=str(model_path/'checkpoints/best_val_loss.pth'),checkpoint_sha256=selected['sha256'],
        minimum_loss_checkpoint_rule=True,test_evaluated=False)
    atomic_json(root/'result.json',row)
    history=rows(model_path/'validation_metrics.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    baseline_dir=EXP/'jobs'/f'vanilla-unet-ms-s{seed}'/'artifacts/models/ExperimentB_ForestDataset1162_UNet_MS_v3/UNet'/f'vanilla-unet-ms-s{seed}'
    for label,data in [(spec['name'],history),('Vanilla baseline',rows(baseline_dir/'validation_metrics.csv'))]:
        for ax,key in zip(axes,('val_loss','iou_forest','recall_forest')):
            ax.plot([float(r['budget_epoch']) for r in data],[float(r[key]) for r in data],label=label)
            ax.set_xlabel('Random-16 epoch');ax.set_ylabel(key);ax.grid(alpha=.2);ax.legend(loc='best',fontsize=8)
    fig.tight_layout();fig.savefig(root/'curves.png',dpi=150);plt.close(fig)
    return row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--spec',required=True);ap.add_argument('--seed',type=int,required=True);a=ap.parse_args()
    spec=read_json(a.spec);seed=a.seed
    root=HERE/'runs'/f"{spec['name']}-s{seed}";root.mkdir(parents=True,exist_ok=True)
    if (root/'result.json').exists():
        print('Completed trial already present:',root,flush=True);return
    cfg=config_for(spec,seed,root)
    atomic_json(root/'config.json',cfg);atomic_json(root/'spec.json',spec)
    from model import model as arch_module
    arch_module.ResearchUNet=build_model
    if not (root/'memory_smoke.json').exists():memory_smoke(spec,root)
    checkpoint=root/'artifacts/models'/cfg['name']/'ResearchUNet'/root.name/'model_last.pth'
    resume=str(checkpoint) if checkpoint.exists() else None
    original_loader=base_experiment._ORIGINAL_LOADER
    def trial_loader(*args,mode='train',**kwargs):
        source=original_loader(*args,mode=mode,**kwargs)
        if mode!='train':return source
        if spec.get('augmentation')=='spectral':
            for key,(image,mask) in list(source.dataset.cache.items()):
                source.dataset.cache[key]=(ReflectanceJitter(image),mask)
        loaded=make_loader(source,'random-16',seed,root/'sampling_epochs.jsonl')
        return loaded
    # DataLoader disallows reassigning dataset after construction; D4 wrapper is
    # attached to the coordinate source through its class rather than loader reassignment.
    def safe_trial_loader(*args,mode='train',**kwargs):
        if spec.get('augmentation')!='D4':return trial_loader(*args,mode=mode,**kwargs)
        source=original_loader(*args,mode=mode,**kwargs)
        if mode!='train':return source
        loaded=make_loader(source,'random-16',seed,root/'sampling_epochs.jsonl')
        coordinate_dataset=loaded.dataset
        original_getitem=coordinate_dataset.__class__.__getitem__
        class RotatedCoordinateDataset(coordinate_dataset.__class__):
            def __getitem__(self,index):
                x,y=original_getitem(self,index);k=int(np.random.randint(0,4))
                return torch.rot90(x,k,(-2,-1)).contiguous(),torch.rot90(y,k,(-2,-1)).contiguous()
        coordinate_dataset.__class__=RotatedCoordinateDataset
        return loaded
    base_experiment.module_data.Landsat8TrainDataLoader=safe_trial_loader
    train.Trainer=ResearchTrainer
    parser=ConfigParser(cfg,resume=resume,run_id=root.name)
    atomic_json(root/'status.json',dict(status='running',resume_checkpoint=resume,seed=seed,trial=spec['name']))
    train.main(parser)
    base_experiment.module_data.Landsat8TrainDataLoader=original_loader
    gc.collect();torch.cuda.empty_cache()
    result=evaluate_trial(root,cfg,spec,seed,Path(parser.models_dir))
    atomic_json(root/'status.json',dict(status='completed',result=result))
    print('TRIAL COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('TRIAL FAILED',type(exc).__name__,str(exc),flush=True)
        raise
