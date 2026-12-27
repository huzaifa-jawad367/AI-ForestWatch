"""Time-bounded sequential SegFormer-B3 tuning on the frozen validation split."""
from __future__ import annotations
import argparse,copy,csv,gc,hashlib,json,math,os,random,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parents[2]
sys.path[:0]=[str(EXP/'paired-depth-s42-60epochs'),str(ROOT)]
import run_pair as p
import numpy as np
import torch
from model.models.segformer import CustomSegformer
from model.loss import FocalLoss2d
from utils import WarmupPolynomialLR
from torch.utils.data import DataLoader

W1=[10.,16.015226643744583]
SCREEN=20
HORIZON=27900
OLD=EXP/'rgb-segformer'

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);p.atomic_json(path,value)
def csvwrite(path,data):
    if not data:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));writer.writeheader();writer.writerows(data)
    os.replace(temp,path)
def base_spec():return dict(modality='RGB',encoder_lr=6e-5,head_mult=1.,weight_decay=.01,no_decay_norm_bias=False,warmup=.05,
    gamma=2.,forest_weight=W1[1],input_norm='dataset',augmentation='A1',grad_clip=.5,ms_input_init='random')
def build(spec):
    p.fix_seed()
    pinned=p.read(OLD/'pretrained.json')
    return CustomSegformer(3 if spec['modality']=='RGB' else 18,2,base_model=pinned['snapshot_path'],encoder_pretrained=True)
def canonical(spec):
    path=HERE/f"initial_{spec['modality']}.pth"
    if not path.exists():
        model=build(spec)
        if spec['modality']=='MS':
            rgb=torch.load(HERE/'initial_RGB.pth',map_location='cpu',weights_only=True)
            state=model.state_dict();state.update({n:t for n,t in rgb.items() if n in state and state[n].shape==t.shape});model.load_state_dict(state)
        torch.save(model.state_dict(),path);del model;gc.collect()
    return path
def initialized(spec):
    model=build(spec);path=canonical(spec);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    if spec['modality']=='MS' and spec['ms_input_init']=='rgb_preserve':
        rgb=torch.load(HERE/'initial_RGB.pth',map_location='cpu',weights_only=True)
        # Transformers versions expose stages differently. Resolve the actual
        # input projection and its state key from the loaded model.
        projections=[(name,module) for name,module in model.named_modules()
            if name.startswith('encoder.') and isinstance(module,torch.nn.Conv2d)
            and module.in_channels==18 and module.kernel_size==(7,7)]
        assert len(projections)==1, projections
        name,conv=projections[0]
        with torch.no_grad():
            conv.weight.zero_()
            key=name+'.weight'
            assert rgb[key].shape==(conv.out_channels,3,7,7)
            for i,j in enumerate([3,2,1]):conv.weight[:,j]=rgb[key][:,i]
    return model
def config(spec,job,smoke=False):
    cfg=copy.deepcopy(p.read(OLD/'jobs/segformerb3-rgb-s42/config.json'))
    cfg['name']='SegFormerB3_Optimization'
    cfg['arch']['args']['input_channels']=3 if spec['modality']=='RGB' else 18
    cfg['train_data_loader']['args']['bands']=[4,3,2] if spec['modality']=='RGB' else list(range(1,19))
    cfg['trainer'].update(epochs=60,early_stop=0,grad_clip_max_norm=spec['grad_clip'],save_dir=str(HERE/('smokes' if smoke else 'jobs')/job))
    cfg['optimizer']['args'].update(lr=spec['encoder_lr'],weight_decay=spec['weight_decay'])
    cfg['lr_scheduler']['args']['warmup_ratio']=spec['warmup']
    cfg['experiment_A'].update(run_id=job,max_optimizer_steps=2 if smoke else HORIZON,
        validation_steps=[1,2] if smoke else list(range(465,HORIZON+1,465)))
    cfg['experiment_B'].update(run_id=job,early_stopping_patience=None)
    cfg['segformer_tuning']=dict(spec=spec,seed=42,scheduler_horizon=HORIZON,screen_epochs=SCREEN,
        checkpoint_selection='minimum common validation W1 focal loss, gamma=2',promotion='Forest IoU at that checkpoint; then mIoU; then lower common focal loss',test_used=False)
    p.b.pin_config_hash(cfg)
    # Validate the pinned data/precision/label protocol against its unchanged
    # reference optimizer template. The isolated tuner permits the documented
    # optimizer/loss/norm/clip ablations; core protocol validators are not edited.
    reference=copy.deepcopy(cfg);old=p.read(OLD/'jobs/segformerb3-rgb-s42/config.json')
    for key in ['optimizer','lr_scheduler']:reference[key]=old[key]
    reference['trainer']['grad_clip_max_norm']=.5
    p.validate_training_config(reference)
    assert spec['encoder_lr']>0 and 0<spec['head_mult']<=10 and spec['input_norm'] in ['dataset','imagenet']
    assert spec['modality']=='RGB' or spec['input_norm']=='dataset'
    return cfg
class Augmented(p.PairedDataset):
    def __init__(self,original,d4):super().__init__(original);self.d4=d4
    def __getitem__(self,coordinate):
        x,y=super().__getitem__(coordinate)
        if self.d4:
            k=int(np.random.default_rng(coordinate[3]^811).integers(4))
            x=torch.rot90(x,k,(-2,-1)).contiguous();y=torch.rot90(y,k,(-2,-1)).contiguous()
        return x,y
def loader(cfg,spec,job,mode='train',smoke=False):
    original=p.b._ORIGINAL_LOADER(**cfg['train_data_loader']['args'],mode=mode)
    if spec['input_norm']=='imagenet':
        original.dataset.normalization=(np.array([.485,.456,.406],dtype=np.float32),np.array([.229,.224,.225],dtype=np.float32))
    if mode!='train':return original
    history=HERE/('smokes' if smoke else 'jobs')/job/'sampling_epochs.jsonl';history.parent.mkdir(parents=True,exist_ok=True)
    sampler=p.PairedSampler(original.dataset,'random-16',42,929*256,history)
    result=DataLoader(Augmented(original.dataset,spec['augmentation']=='D4'),batch_size=32,sampler=sampler,num_workers=0,pin_memory=original.pin_memory)
    result.crop_sampler=sampler;result.exposure_tracker=sampler
    return result
def optimizer(model,spec):
    norm_ids={id(t) for m in model.modules() if isinstance(m,(torch.nn.LayerNorm,torch.nn.BatchNorm2d)) for t in m.parameters(recurse=False)}
    groups={}
    for name,tensor in model.named_parameters():
        no_decay=spec['no_decay_norm_bias'] and (name.endswith('.bias') or id(tensor) in norm_ids)
        lr=spec['encoder_lr']*(spec['head_mult'] if name.startswith('decoder.') else 1)
        wd=0. if no_decay else spec['weight_decay']
        groups.setdefault((lr,wd),[]).append(tensor)
    result=torch.optim.AdamW([dict(params=t,lr=lr,weight_decay=wd) for (lr,wd),t in groups.items()],betas=(.9,.999))
    assert sum(len(g['params']) for g in result.param_groups)==len(list(model.parameters()))
    return result
class HeldWarmup(WarmupPolynomialLR):
    def step(self,*a,**kw):
        if not getattr(self,'validation_hold',False):return super().step(*a,**kw)
class Trainer(p.ResearchTrainer):
    def __init__(self,*a,target=20,**kw):
        super().__init__(*a,**kw)
        self.spec=self.config['segformer_tuning']['spec'];self.job=self.config['experiment_A']['run_id']
        self.root=HERE/('smokes' if self.max_updates==2 else 'jobs')/self.job
        self.patience=float('inf');self.max_updates=2 if self.max_updates==2 else target*465
        reference=HERE/('smokes' if self.max_updates==2 else 'jobs')/'rgb-reference'/'batch_stream.csv'
        self.reference={int(r['global_step']):r['batch_sha256'] for r in p.rows(reference)} if self.job!='rgb-reference' else {}
        if self.job!='rgb-reference':assert len(self.reference)>=self.max_updates,'Reference input stream must precede candidate'
        self.objective=FocalLoss2d(gamma=self.spec['gamma'],weight=torch.tensor([10.,self.spec['forest_weight']],device=self.device),ignore_index=-100)
        self.criterion=self.objective
        self._truncate_csv(self.root/'batch_stream.csv','global_step',self.global_step)
    def _record_batch(self,window,loss,weight_den,plain_sum,valid_count,raw,target,norm,wait,step_seconds):
        super()._record_batch(window,loss,weight_den,plain_sum,valid_count,raw,target,norm,wait,step_seconds)
        valid=target!=-100;weights=self.weights[target.masked_fill(~valid,0)]
        window['common_w1_sum']=window.get('common_w1_sum',0.)+float((raw*weights*valid).sum())
        # Match epoch aggregation to the training objective's own denominator.
        objective_den=float(valid_count) if self.spec['forest_weight']==10 else float(weight_den)/10.
        window['objective_sum']=window.get('objective_sum',0.)+float(loss)*objective_den
        window['objective_den']=window.get('objective_den',0.)+objective_den
        records=self.data_loader.dataset.records;assert len(records)==32
        row=dict(global_step=self.global_step,batch_sha256=p.h(records));self.data_loader.dataset.records=[]
        if self.reference:assert self.reference[self.global_step]==row['batch_sha256'],'Crop/order/augmentation-seed mismatch'
        p.append_csv(self.root/'batch_stream.csv',row,list(row))
        self.lr_scheduler.step()
    def _window_metrics(self,window):
        result=super()._window_metrics(window)
        result['train_common_w1_focal_loss']=window.get('common_w1_sum',0.)/max(window['weight_den'],1e-30)
        result['train_loss']=window.get('objective_sum',0.)/max(window.get('objective_den',0.),1e-30)
        return result
    def _finish_validation(self,*a,**kw):
        self.lr_scheduler.validation_hold=True
        try:result=super()._finish_validation(*a,**kw)
        finally:self.lr_scheduler.validation_hold=False
        return result
    def _write_final_summary(self):
        super()._write_final_summary();path=self.output_dir/'training_summary.json';summary=p.read(path)
        summary.update(status='completed' if self.global_step==HORIZON else 'screened',early_stopping=False,
            actual_stage_epochs=self.global_step/465,scheduler_horizon=HORIZON,tuning_spec=self.spec,test_used=False)
        write(path,summary)
def run_trial(job,target=20,smoke=False):
    root=HERE/('smokes' if smoke else 'jobs')/job;root.mkdir(parents=True,exist_ok=True)
    spec=p.read(HERE/'specs'/f'{job}.json');cfg=config(spec,job,smoke)
    if (root/'config.json').exists():assert p.read(root/'config.json')==cfg,'Immutable trial config changed'
    else:write(root/'config.json',cfg)
    directory=root/'models'/cfg['name']/'CustomSegformer'/job
    checkpoint=directory/'model_last.pth'
    summary=directory/'training_summary.json'
    if summary.exists() and int(p.read(summary)['total_optimizer_steps'])>=(2 if smoke else target*465):return
    model=initialized(spec).cuda()
    parser=p.ConfigParser(cfg,resume=str(checkpoint) if checkpoint.exists() else None,run_id=job)
    train=loader(cfg,spec,job,smoke=smoke);val=loader(cfg,spec,job,'val',smoke)
    opt=optimizer(model,spec);scheduler=HeldWarmup(opt,total_steps=HORIZON,warmup_ratio=spec['warmup'],power=1.)
    trainer=Trainer(model,p.focal_loss2d,[],opt,config=parser,device=torch.device('cuda'),data_loader=train,valid_data_loader=val,test_data_loader=None,lr_scheduler=scheduler,target=target)
    trainer.train();assert trainer.global_step==(2 if smoke else target*465)
    assert scheduler.last_epoch==trainer.global_step and scheduler.total_steps==HORIZON
    write(root/'status.json',dict(status='completed' if target==60 else 'screened',steps=trainer.global_step,target_epoch=target))
    del trainer,model,train,val,opt,scheduler;gc.collect();torch.cuda.empty_cache()
    report()
def history(job):
    files=list((HERE/'jobs'/job).glob('models/*/CustomSegformer/*/validation_metrics.csv'))
    return p.rows(files[0]) if files else []
def result(job,limit=None):
    hist=history(job)
    if limit is not None:hist=[r for r in hist if float(r['budget_epoch'])<=limit]
    if not hist:return None
    best=min(hist,key=lambda r:float(r['val_loss']));spec=p.read(HERE/'specs'/f'{job}.json')
    return dict(job=job,modality=spec['modality'],epochs=float(hist[-1]['budget_epoch']),best_epoch=float(best['budget_epoch']),
        common_val_loss=float(best['val_loss']),forest_precision=float(best['precision_forest']),forest_recall=float(best['recall_forest']),
        forest_f1=float(best['f1_forest']),forest_iou=float(best['iou_forest']),miou=float(best['mean_iou']))
def rank(jobs):
    return sorted([result(j,SCREEN) for j in jobs if result(j,SCREEN)],key=lambda r:(r['forest_iou'],r['miou'],-r['common_val_loss']),reverse=True)
def inventory():
    data=[]
    for path in (OLD/'jobs').glob('segformer*/config.json'):
        cfg=p.read(path);summaries=list(path.parent.glob('artifacts/models/*/CustomSegformer/*/training_summary.json'))
        if not summaries:continue
        summary=p.read(summaries[0]);metrics=next((r for r in p.rows(path.parent/'metrics.csv') if r['split']=='val'),None)
        if not metrics:continue
        data.append(dict(job=path.parent.name,seed=cfg['seed'],channels=cfg['arch']['args']['input_channels'],
            completed_epochs=summary['budget_epoch'],selected_epoch=metrics['epoch'],forest_iou=metrics['iou_forest'],miou=metrics['miou'],
            forest_recall=metrics['recall_forest'],val_loss=metrics['loss'],lr=cfg['optimizer']['args']['lr'],weight_decay=cfg['optimizer']['args']['weight_decay'],
            patience=cfg['trainer']['early_stop'],split_sha256=cfg['train_data_loader']['args']['split_manifest_sha256'],config=str(path.relative_to(ROOT)),
            checkpoint=summary['best_checkpoints']['best_val_loss']['path'],checkpoint_sha256=summary['best_checkpoints']['best_val_loss']['sha256']))
    csvwrite(HERE/'historical_inventory.csv',data)
    # Older saved runs use another source split/evaluation protocol and stay
    # outside the larger-split optimization ranking.
    import re
    older=[]
    saved=ROOT/'saved/experiments_3seeds/models'
    for path in saved.glob('*Segformer*/CustomSegformer/*/config.json'):
        cfg=p.read(path);directory=path.parent
        log=(directory/'training_log.txt').read_text(encoding='utf-8',errors='replace') if (directory/'training_log.txt').exists() else ''
        markers=list(re.finditer(r'^Epoch (\d+) Summary\s*$',log,re.M));history=[]
        for i,m in enumerate(markers):
            chunk=log[m.end():markers[i+1].start() if i+1<len(markers) else len(log)]
            values=dict(re.findall(r'^\s+(val_loss|val_iou_forest|val_recall_forest|val_mean_iou)\s*:\s*([\deE.+-]+)',chunk,re.M))
            if 'val_loss' in values:history.append(dict(epoch=int(m.group(1)),**{k:float(v) for k,v in values.items()}))
        checkpoint=directory/'model_best.pth'
        older.append(dict(run=directory.name,config=str(path.relative_to(ROOT)),channels=cfg['arch']['args']['input_channels'],
            split=cfg['train_data_loader']['args'].get('split_manifest','legacy/unpinned'),checkpoint_present=checkpoint.exists(),
            logged_epochs=max((r['epoch'] for r in history),default=0),selected=min(history,key=lambda r:r['val_loss']) if history else None))
    write(HERE/'older_saved_inventory.json',older)
    return data
def report():
    HERE.mkdir(exist_ok=True);old=inventory();data=[result(f.stem) for f in (HERE/'specs').glob('*.json')];data=[r for r in data if r]
    csvwrite(HERE/'comparison.csv',data)
    lines=['# SegFormer B3 — sequential optimization, 10-hour window','',
        'Goal: improve validation Forest IoU/F1 and mIoU using the frozen larger split. RGB is primary; MS transfer is a controlled secondary comparison. Seed 42. No test evaluation or test-based trial selection.','',
        '## Previous completed SegFormer runs','',
        '| Run | Channels | Seed | Completed epochs | Selected epoch | Val loss | Forest recall | Forest IoU | mIoU |','| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in old:lines.append(f"| {r['job']} | {r['channels']} | {r['seed']} | {r['completed_epochs']} | {r['selected_epoch']} | {float(r['val_loss']):.5f} | {float(r['forest_recall']):.5f} | {float(r['forest_iou']):.5f} | {float(r['miou']):.5f} |")
    lines+=['','These three share the larger 929/116/117 source split, Random-16/A1, 128 crops, batch 32, W1 focal gamma 2, fitted train normalization, clip 0.5, AdamW LR 6e-5/WD 0.01, 5% warmup over a 27,900-step poly schedule and patience 10. RGB seeds and modality/input projection differ; the MS first projection was random. All have a pretrained MiT-B3 encoder and a fresh segmentation decoder. No decoder LR multiplier or normalization/bias decay exclusion was used. They are not full 60-epoch runs. Historical test results are intentionally omitted from this search report.','',
        'Against UNet, the optimizer, schedule, native dropout, encoder pretraining and decoder differ; these are architecture-specific recipes, not an identical training recipe. Older small-data runs, if present, are a separate population and are not substituted for these larger-split results. Smoke tests and queued jobs are not completed experiments. [Historical provenance](historical_inventory.csv).','',
        '## New controlled search','',
        '[Experiment plan and rationale](PLAN.md). Same split/labels, 128 crops, 32 samples, FP32, paired Random-16 coordinates and independent A1 seeds. Shared RGB initial weights are identical across trials; MS copies all compatible RGB tensors. No early stopping. Screens run 20 epochs (9,300 updates), with the original 60-epoch/27,900-step scheduler horizon retained. Promoted trials resume their own last checkpoint to epoch 60 without resetting optimizer, sampler or schedule.','',
        'Every trial saves minimum **common W1 validation focal loss** and Forest-IoU/mIoU checkpoints. The common W1 criterion stays fixed even when optimizing CE or equal weights, so raw different objectives are not compared. Trial ranking uses Forest IoU at the minimum-common-loss checkpoint, then mIoU, then lower common loss. Screening and 60-epoch results remain labelled separately.','',
        '| Trial | Modality | Epochs | Selected epoch | Common val focal | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |','| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    prior=['## Older saved SegFormer artifacts — different protocol','',
        '| Run | Channels | Trained checkpoint | Logged epochs | Selected val-loss epoch | Forest IoU there |','| --- | --- | --- | --- | --- | --- |']
    for r in p.read(HERE/'older_saved_inventory.json'):
        selected=r['selected'] or {}
        prior.append(f"| {r['run']} | {r['channels']} | {r['checkpoint_present']} | {r['logged_epochs']} | {selected.get('epoch','—')} | {selected.get('val_iou_forest','—')} |")
    prior+=['','The trained `segformer_rgb_s42` uses the small frozen split, dense stride-8 crop sampling/evaluation and a 141,600-step scheduler with 7,080 warmup steps. Its config has no recorded W1 override. Its scores are not directly comparable with the larger complete-tile validation set. The two legacy MS folders contain startup logs/configs with no trained checkpoint or validated epoch. [Older artifact provenance](older_saved_inventory.json).','']
    index=lines.index('## New controlled search');lines[index:index]=prior
    for r in sorted(data,key=lambda r:r['job']):lines.append('| '+' | '.join(str(r[k]) if k in ['job','modality'] else f'{r[k]:.5f}' for k in ['job','modality','epochs','best_epoch','common_val_loss','forest_precision','forest_recall','forest_f1','forest_iou','miou'])+' |')
    lines+=['','## Test comparison','',
        '[Test accuracy and per-class test metrics](test-comparison/RESULTS.md). Fixed validation-selected checkpoints; no test-based selection.','',
        '## Interpretation limits','',
        'This is adaptive single-seed validation tuning, not a confirmatory architecture comparison. Each one-factor refinement names its parent spec. Later rounds build on the selected parent; effects cannot all be attributed to a single globally fixed reference. A promising recipe needs replication and an untouched future holdout before a generalization claim. The existing test set is not used in this search.','',
        '[Queue/decision log](decisions.jsonl) · [Live status](suite_status.json) · [Comparison CSV](comparison.csv).','']
    (HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    if data:
        import matplotlib
        matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for r in data:
            hist=history(r['job'])
            for ax,key in zip(axes,['val_loss','iou_forest','mean_iou']):ax.plot([float(v['budget_epoch']) for v in hist],[float(v[key]) for v in hist],label=r['job'])
        for ax,key in zip(axes,['common validation W1 focal','Forest IoU','mIoU']):ax.set_xlabel('epoch');ax.set_ylabel(key);ax.grid(alpha=.2)
        axes[-1].legend(fontsize=5);fig.tight_layout();fig.savefig(HERE/'curves.png',dpi=150);plt.close(fig)
def specfile(job,spec,parent=None):
    path=HERE/'specs'/f'{job}.json'
    if path.exists():assert p.read(path)==spec
    else:write(path,spec)
    with (HERE/'decisions.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time_unix=time.time(),job=job,parent=parent,spec=spec))+'\n')
def preflight():
    HERE.mkdir(exist_ok=True);canonical(base_spec());canonical(dict(base_spec(),modality='MS'))
    specfile('rgb-reference',base_spec())
    run_trial('rgb-reference',smoke=True)
    grouped=dict(base_spec(),no_decay_norm_bias=True,head_mult=10.)
    specfile('rgb-grouped-smoke',grouped);run_trial('rgb-grouped-smoke',smoke=True)
    # Parameter-group arithmetic and equal-valued batch-coordinate checks.
    model=initialized(grouped);opt=optimizer(model,grouped)
    assert np.allclose(sorted(set(g['lr'] for g in opt.param_groups)),[6e-5,6e-4])
    assert set(g['weight_decay'] for g in opt.param_groups)=={0.,.01}
    del model,opt;gc.collect()
    write(HERE/'preflight.json',dict(status='passed',batch32_fp32=True,decoder_lr_multiplier=10,normalization_bias_decay_excluded=True,
        scheduler_horizon=HORIZON,scheduler_advanced_once_per_update=True,test_used=False))
    report()
def suite(hours):
    assert p.read(HERE/'preflight.json')['status']=='passed'
    started=time.time();deadline=started+hours*3600
    completed=[]
    def status(stage,**kw):write(HERE/'suite_status.json',dict(stage=stage,started_unix=started,deadline_unix=deadline,heartbeat_unix=time.time(),**kw))
    def execute(job,target=20):
        with (HERE/'suite-console.txt').open('a',encoding='utf-8') as stdout,(HERE/'suite-error.txt').open('a',encoding='utf-8') as stderr:
            proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'trial','--job',job,'--epochs',str(target)],cwd=ROOT,stdout=stdout,stderr=stderr)
            while proc.poll() is None:status('training',active_job=job,target_epochs=target,child_pid=proc.pid);time.sleep(20)
        if proc.returncode:raise RuntimeError(f'Trial {job} failed; see suite-error.txt; stopped instead of propagating an invalid ranking')
        if job not in completed:completed.append(job)
        report()
    def seconds_per_epoch(modality='RGB'):
        estimates=[]
        for job in completed:
            if p.read(HERE/'specs'/f'{job}.json')['modality']==modality:
                hist=history(job)
                if hist:estimates.append(float(hist[-1]['elapsed_seconds'])/float(hist[-1]['budget_epoch']))
        return max(estimates) if estimates else (100 if modality=='RGB' else 135)
    def available(modality='RGB'):
        # Reserve continuation of the RGB reference and the eventual winner.
        reserve=40*(seconds_per_epoch()+max(seconds_per_epoch(),seconds_per_epoch('MS')))*1.15+300
        return deadline-time.time()>20*seconds_per_epoch(modality)*1.1+reserve
    def reusable(job):
        rows=history(job)
        return bool(rows) and float(rows[-1]['budget_epoch'])>=SCREEN
    stages=[('rgb-reference',base_spec(),None),
        ('rgb-no-decay-norm',dict(base_spec(),no_decay_norm_bias=True),'rgb-reference'),
        ('rgb-head10',dict(base_spec(),no_decay_norm_bias=True,head_mult=10.),'rgb-no-decay-norm'),
        ('rgb-lr2e5',dict(base_spec(),no_decay_norm_bias=True,head_mult=10.,encoder_lr=2e-5),'rgb-head10'),
        ('rgb-lr1e4',dict(base_spec(),no_decay_norm_bias=True,head_mult=10.,encoder_lr=1e-4),'rgb-head10')]
    for job,spec,parent in stages:
        if job!='rgb-reference' and not reusable(job) and not available():break
        specfile(job,spec,parent);execute(job)
    leader=rank(completed)[0]['job'];chosen=p.read(HERE/'specs'/f'{leader}.json')
    for job,spec,parent in [('rgb-head3',dict(chosen,head_mult=3.),leader),
        ('ms-reference',dict(base_spec(),modality='MS'),None),
        ('ms-transfer',dict(chosen,modality='MS',input_norm='dataset'),leader),
        ('ms-rgb-preserve',dict(chosen,modality='MS',input_norm='dataset',ms_input_init='rgb_preserve'),'ms-transfer')]:
        if reusable(job) or available(spec['modality']):specfile(job,spec,parent);execute(job)
    rgb_leader=rank([j for j in completed if p.read(HERE/'specs'/f'{j}.json')['modality']=='RGB'])[0]['job']
    chosen=p.read(HERE/'specs'/f'{rgb_leader}.json')
    refinements=[('imagenet',dict(chosen,input_norm='imagenet')),('ce',dict(chosen,gamma=0.)),
        ('wd1e3',dict(chosen,weight_decay=.001)),('clip1',dict(chosen,grad_clip=1.)),
        ('d4',dict(chosen,augmentation='D4')),('equal-weights',dict(chosen,forest_weight=10.)),('warmup1pct',dict(chosen,warmup=.01))]
    for suffix,spec in refinements:
        if reusable('refine-'+suffix) or available():specfile('refine-'+suffix,spec,rgb_leader);execute('refine-'+suffix)
    ranked=rank([j for j in completed if j!='rgb-reference'])
    promotions=['rgb-reference']+([ranked[0]['job']] if ranked else [])
    write(HERE/'promotions.json',dict(jobs=promotions,screen_rankings=rank(completed),test_used=False))
    for job in promotions:
        # Do not silently truncate a promoted 60-epoch run at a wall-clock boundary.
        execute(job,60)
    status('completed',screened_jobs=completed,promoted_jobs=promotions,test_used=False,wall_seconds=time.time()-started)
    report()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['preflight','suite','trial','report']);ap.add_argument('--job');ap.add_argument('--epochs',type=int,default=20);ap.add_argument('--hours',type=float,default=10);a=ap.parse_args()
    try:
        if a.action=='preflight':preflight()
        elif a.action=='trial':run_trial(a.job,a.epochs)
        elif a.action=='report':report()
        else:suite(a.hours)
    except Exception as exc:
        error=dict(error=repr(exc),time_unix=time.time(),action=a.action)
        write(HERE/'last_error.json',error)
        if a.action=='suite':write(HERE/'suite_status.json',dict(stage='failed',**error))
        raise
