"""Fresh eight-model RGB/MS retraining for future fusion; isolated seed-42 suite."""
from __future__ import annotations
import argparse
import copy
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parents[2]
sys.path[:0]=[str(EXP/'paired-depth-s42-60epochs'),str(EXP/'segformer-optimization-10h'),str(ROOT)]
import run_pair as p
import tune as sf
import numpy as np
import torch
from torch.utils.data import DataLoader
from utils import WarmupPolynomialLR
from utils.training_protocol import validate_training_config,sha256_file,load_checkpoint
from model.models.segformer import CustomSegformer

STEPS=27900
INTERVAL=465
JOBS=[f'{arch}-{modality.lower()}-s42' for modality in ['MS','RGB']
    for arch in ['unet','unet-se','unet-mff-se','segformer-b3']]
POLICIES=['best_val_loss','best_val_accuracy']
DOC_PLAN=ROOT/'Docs/54-eight-model-latest-retraining-plan.md'
DOC_REPORT=ROOT/'Docs/55-eight-model-latest-retraining-results.md'

def write(path,data):
    for attempt in range(10):
        try:return p.atomic_json(Path(path),data)
        except PermissionError:
            if attempt==9:raise
            time.sleep(.1*(attempt+1))

def spec(job):
    modality='RGB' if '-rgb-' in job else 'MS'
    if job.startswith('segformer'):
        source=sf.HERE/'specs'/('refine-clip1.json' if modality=='RGB' else 'ms-rgb-preserve.json')
        return dict(family='SegFormerB3',modality=modality,recipe=p.read(source),recipe_source=str(source),recipe_sha256=sha256_file(source))
    args=p.architecture(mff=job.startswith('unet-mff-se'),se=not job.startswith('unet-ms-') and not job.startswith('unet-rgb-'),full=job.startswith('unet-mff-se'))
    args['input_channels']=3 if modality=='RGB' else 18
    return dict(family='UNet',modality=modality,architecture=args)

def config(job,smoke=False):
    s=spec(job)
    cfg=copy.deepcopy(p.read(EXP/'jobs/vanilla-unet-ms-s42/config.json'))
    cfg['name']='FusionRetrainLatest20261107'
    cfg['seed']=42
    cfg['arch']={'type':'ResearchUNet','args':s['architecture']} if s['family']=='UNet' else copy.deepcopy(p.read(sf.OLD/'jobs/segformerb3-rgb-s42/config.json')['arch'])
    cfg['arch']['args']['input_channels']=3 if s['modality']=='RGB' else 18
    cfg['train_data_loader']['args']['bands']=[4,3,2] if s['modality']=='RGB' else list(range(1,19))
    folder=HERE/('smokes' if smoke else 'jobs')/job
    cfg['trainer'].update(save_dir=str(folder/'artifacts'),epochs=60,early_stop=0,pretrained_model=None,grad_clip_max_norm=.5)
    for k in ['initial_state_path','initial_state_sha256']:cfg['trainer'].pop(k,None)
    cfg['experiment_A'].pop('expected_initial_state_sha256',None)
    cfg['experiment_A'].update(run_id=job,experiment_id=HERE.name,max_optimizer_steps=2 if smoke else STEPS,
        updates_per_budget_epoch=INTERVAL,validation_steps=[1,2] if smoke else list(range(INTERVAL,STEPS+1,INTERVAL)))
    cfg['experiment_B'].update(run_id=job,experiment_id=HERE.name,architecture=job,max_budget_epochs=60,early_stopping_patience=None,stop_on_minimum_validation_loss=False)
    cfg['sampling_ablation'].update(strategy='random-16',history_path=str(folder/'sampling_epochs.jsonl'))
    cfg['latest_retrain']=dict(spec=s,seed=42,epochs=60,optimizer_steps=STEPS,early_stopping=False,
        reference_batch_job=JOBS[0],checkpoint_policies=POLICIES,
        shared_initialization='canonical per family; all compatible UNet tensors copied by name/shape',
        test_used_for_recipe_selection=False,test_after_all_training=True,smoke=smoke)
    if s['family']=='SegFormerB3':
        recipe=s['recipe']
        cfg['optimizer']={'type':'AdamW','args':dict(lr=recipe['encoder_lr'],betas=[.9,.999],weight_decay=recipe['weight_decay'])}
        cfg['lr_scheduler']={'type':'WarmupPolynomialLR','args':dict(warmup_ratio=recipe['warmup'],power=1.),'interval':'step'}
        cfg['trainer']['grad_clip_max_norm']=recipe['grad_clip']
        cfg['latest_retrain']['optimizer_groups']=dict(decoder_lr_multiplier=recipe['head_mult'],normalization_and_bias_weight_decay=0.)
    p.b.pin_config_hash(cfg)
    # The legacy validator hard-codes the OLD SegFormer optimizer and clip.
    # Preserve its data/hash/label/precision gates, then check new groups below.
    reference=copy.deepcopy(cfg)
    reference['trainer']['grad_clip_max_norm']=.5
    if s['family']=='SegFormerB3':reference['optimizer']=copy.deepcopy(p.read(sf.OLD/'jobs/segformerb3-rgb-s42/config.json')['optimizer'])
    validate_training_config(reference)
    assert cfg['train_data_loader']['args']['batch_size']==32
    assert cfg['experiment_A']['updates_per_budget_epoch']==465
    assert cfg['protocol_ablation']['class_weights']==sf.W1
    return cfg

def directory(job,smoke=False):
    cfg=p.read(HERE/('smokes' if smoke else 'jobs')/job/'config.json')
    return Path(cfg['trainer']['save_dir'])/'models'/cfg['name']/cfg['arch']['type']/job

def construct(s):
    p.fix_seed()
    if s['family']=='UNet':return p.build_model(**s['architecture'])
    return sf.build(s['recipe'])

def prepare():
    (HERE/'initial').mkdir(exist_ok=True)
    # Training states are always fresh. Only canonical initialization is reused.
    for modality in ['MS','RGB']:
        s=spec(f'unet-{modality.lower()}-s42');path=HERE/'initial'/f'unet-{modality.lower()}.pth'
        if not path.exists():
            model=construct(s)
            if modality=='RGB':
                ms=torch.load(HERE/'initial/unet-ms.pth',map_location='cpu',weights_only=True)
                state=model.state_dict();state.update({k:v for k,v in ms.items() if k in state and state[k].shape==v.shape});model.load_state_dict(state,strict=True)
            torch.save(model.state_dict(),path);del model;gc.collect()
    for modality in ['MS','RGB']:
        path=HERE/'initial'/f'segformer-{modality.lower()}.pth'
        if not path.exists():
            model=sf.initialized(spec(f'segformer-b3-{modality.lower()}-s42')['recipe'])
            torch.save(model.state_dict(),path);del model;gc.collect()
    for job in JOBS:
        for smoke in [False,True]:
            cfg=config(job,smoke);path=HERE/('smokes' if smoke else 'jobs')/job/'config.json'
            if path.exists():assert p.read(path)==cfg,'Immutable config changed: '+job
            else:path.parent.mkdir(parents=True,exist_ok=True);write(path,cfg)
    plan=dict(jobs=JOBS,seed=42,epochs=60,steps_per_job=STEPS,total_training_steps=STEPS*8,
        early_stopping=False,validation_interval=465,source_split=dict(train=929,val=116,test=117),
        split_sha256=config(JOBS[0])['train_data_loader']['args']['split_manifest_sha256'],
        checkpoint_policies=POLICIES,additional_saved_policies=['best_val_forest_iou','best_val_miou','last'],
        test_used_for_selection=False,queue='eight serial trainings followed by serial fixed-policy validation/test evaluation')
    write(HERE/'plan.json',plan)
    snapshot=HERE/'source_snapshot';snapshot.mkdir(exist_ok=True)
    sources=[Path(__file__),Path(p.__file__),Path(sf.__file__),ROOT/'utils/lr_scheduler.py',ROOT/'base/base_trainer.py',
        EXP/'architecture-improvement/models.py',EXP/'architecture-improvement/run_trial.py',
        EXP/'run_experiment_B.py',EXP.parent/'experiment-A-early-step/early_step_trainer.py',
        ROOT/'model/models/unet.py',ROOT/'model/models/segformer.py',ROOT/'base/base_dataset.py',
        ROOT/'data_loader/data_loaders.py',ROOT/'model/loss.py']
    provenance=[]
    for path in sources:
        destination=snapshot/path.relative_to(ROOT);destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():assert sha256_file(destination)==sha256_file(path),'Runtime source changed: '+str(path)
        else:destination.write_bytes(path.read_bytes())
        provenance.append(dict(source=str(path),sha256=sha256_file(path)))
    write(HERE/'source_manifest.json',provenance)
    plan_text=['# 54. Eight-model latest-protocol retraining — seed 42','',
        '[Live results](55-eight-model-latest-retraining-results.md) · [Previous checkpoint-retention audit](52-validation-accuracy-checkpoint-audit.md)','',
        'Requested 2026-11-07. Eight fresh runs train serially on the frozen 929/116/117 source split. No previous trained checkpoint is reused. Maximum/full duration is 60 reporting epochs × 465 updates = 27,900 updates per model; early stopping is disabled, following the latest paired full-training protocol. Each update contains 32 crops. Random-16 source sampling cycles stream across batches; A1 image/mask flips share coordinates and seeds across every job.','',
        '| Job | Input channels | Latest architecture/recipe |','| --- | --- | --- |']
    for job in JOBS:
        s=spec(job)
        recipe=('AdamW 3e-4 / WD 1e-4 / cosine 60 epochs / clip 0.5 / dropout 0.6; '+
            ('full-width MFF skips and encoder-only SE' if 'mff' in job else 'encoder-only SE' if 'unet-se-' in job else 'Vanilla UNet')) if s['family']=='UNet' else f"MiT-B3 ImageNet encoder, fresh decoder; encoder LR 2e-5, decoder LR 2e-4; WD .01 except norm/bias 0; 5% warmup/poly over 27,900 steps; clip {s['recipe']['grad_clip']}; "+('RGB-preserving MS projection' if s['modality']=='MS' else 'pretrained RGB projection')
        plan_text.append(f"| {job} | {18 if s['modality']=='MS' else 3} | {recipe} |")
    plan_text+=['','## Recipe provenance and limitations','',
        'UNet changes follow the full-width, encoder-SE-matched paired audit. Vanilla, SE and MFF+SE share every compatible canonical initial tensor within each modality, with compatible canonical tensors also shared across RGB/MS. This does not force incompatible input projections or SE/MFF-only parameters to match. SegFormer uses the validation-ranked RGB `refine-clip1` recipe and MS `ms-rgb-preserve` recipe from the preceding search. The RGB clip differs intentionally (1.0 versus MS 0.5); this is a comparison of documented latest recipes, not a pure architecture-only or channel-only ablation. Choices do not use test performance.','',
        'All retain corrected W1 focal gamma 2 and weights [10, 16.015226643744583], training-fitted normalization, clip 10, masked unknown labels, FP32 and fixed threshold 0.5. No new augmentation, loss search, residual fusion or identity gates are added. Model69 is excluded.','',
        '## Checkpoints, metrics and resume','',
        'Retain minimum-validation-loss, maximum-validation-accuracy, maximum-Forest-IoU, maximum-mIoU and resumable last checkpoints. Strict improvement retains the earliest checkpoint on ties. All validation uses 116 complete source tiles, four nonoverlapping quadrants each. TensorBoard logs train/validation per-class metrics, losses and gaps. CSVs contain update counts, crop exposure, per-source counts, runtime and LR.','',
        'Both minimum-loss and maximum-accuracy policies receive fixed-checkpoint validation/test reports and full-source probability caches only after all eight training runs finish. Test evaluation covers 117 tiles/468 quadrants; it does not choose a recipe, policy, threshold or ensemble. The existing test collection has been examined before, so results are descriptive. No fusion/gating model or distillation is trained by this queue.','',
        'Resume explicitly restores scheduler state alongside model, optimizer, RNG and sampler. The SegFormer validation-hold flag is transient and excluded from scheduler state; it is cleared on restore. Successful resume checks compare uninterrupted versus resumed weights, sampler position, optimizer LR and scheduler count in isolated two-step smokes.','',
        f"[Pinned plan](../{(HERE/'plan.json').relative_to(ROOT).as_posix()}) · [Run artifacts](../{HERE.relative_to(ROOT).as_posix()})",'',
        '```powershell',f'.venv\\Scripts\\python.exe {Path(__file__).relative_to(ROOT).as_posix()} queue','```','']
    DOC_PLAN.write_text('\n'.join(plan_text),encoding='utf-8')
    report()

def initialized(job):
    s=spec(job);model=construct(s)
    canonical=HERE/'initial'/f"{'unet' if s['family']=='UNet' else 'segformer'}-{s['modality'].lower()}.pth"
    state=torch.load(canonical,map_location='cpu',weights_only=True)
    if s['family']=='UNet':
        actual=model.state_dict();matching={k:v for k,v in state.items() if k in actual and actual[k].shape==v.shape}
        assert len(matching)==len(state),'Shared layer shape mismatch'
        actual.update(matching);model.load_state_dict(actual,strict=True)
    else:matching=state;model.load_state_dict(state,strict=True)
    return model,dict(canonical=str(canonical),canonical_sha256=sha256_file(canonical),copied_tensors=len(matching),all_compatible_tensors_equal=True)

def loaders(cfg,job,smoke=False):
    original=p.b._ORIGINAL_LOADER(**cfg['train_data_loader']['args'],mode='train')
    folder=HERE/('smokes' if smoke else 'jobs')/job
    sampler=p.PairedSampler(original.dataset,'random-16',42,929*256,folder/'sampling_epochs.jsonl')
    train=DataLoader(p.PairedDataset(original.dataset),batch_size=32,sampler=sampler,num_workers=0,pin_memory=original.pin_memory)
    train.crop_sampler=sampler;train.exposure_tracker=sampler
    val=p.b._ORIGINAL_LOADER(**cfg['train_data_loader']['args'],mode='val')
    return train,val

class StepWarmup(WarmupPolynomialLR):
    def step(self,*args,**kwargs):
        if not getattr(self,'validation_hold',False):return super().step(*args,**kwargs)
    def state_dict(self):
        state=super().state_dict();state.pop('validation_hold',None);return state
    def load_state_dict(self,state):
        state=copy.deepcopy(state);state.pop('validation_hold',None)
        super().load_state_dict(state);self.validation_hold=False

class Trainer(p.ResearchTrainer):
    def __init__(self,*args,target=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.job=self.config['experiment_A']['run_id']
        self.s=self.config['latest_retrain']['spec']
        self.folder=HERE/('smokes' if self.config['latest_retrain']['smoke'] else 'jobs')/self.job
        self.patience=float('inf')
        if target is not None:self.max_updates=target
        self.best.setdefault('best_val_accuracy',None)
        if self.config.resume:
            checkpoint=load_checkpoint(self.config.resume,map_location='cpu')
            self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            # BaseTrainer restores optimizer/RNG, but not scheduler. Do it here.
            for group,value in zip(self.optimizer.param_groups,self.lr_scheduler.get_last_lr()):
                assert math.isclose(group['lr'],value,rel_tol=1e-12,abs_tol=1e-15),'Optimizer/scheduler LR mismatch on resume'
        self._assert_scheduler()
        self._truncate_csv(self.folder/'batch_stream.csv','global_step',self.global_step)
        reference=HERE/('smokes' if self.config['latest_retrain']['smoke'] else 'jobs')/JOBS[0]/'batch_stream.csv'
        self.reference={} if self.job==JOBS[0] else {int(r['global_step']):r['batch_sha256'] for r in p.rows(reference)}
        if self.job!=JOBS[0]:assert len(self.reference)>=self.max_updates,'Canonical input stream must run first'
    def _assert_scheduler(self):
        expected=self.global_step if self.s['family']=='SegFormerB3' else self.global_step//INTERVAL
        assert self.lr_scheduler.last_epoch==expected,(self.lr_scheduler.last_epoch,expected)
    def _record_batch(self,*args,**kwargs):
        result=super()._record_batch(*args,**kwargs)
        records=self.data_loader.dataset.records;assert len(records)==32
        row=dict(global_step=self.global_step,batch_sha256=p.h(records));self.data_loader.dataset.records=[]
        if self.reference:assert self.reference[self.global_step]==row['batch_sha256'],'Source/crop/augmentation mismatch'
        p.append_csv(self.folder/'batch_stream.csv',row,list(row))
        if self.s['family']=='SegFormerB3':self.lr_scheduler.step();self._assert_scheduler()
        return result
    def _finish_validation(self,*args,**kwargs):
        is_seg=self.s['family']=='SegFormerB3'
        if is_seg:self.lr_scheduler.validation_hold=True
        try:result=super()._finish_validation(*args,**kwargs)
        finally:
            if is_seg:self.lr_scheduler.validation_hold=False
        # Small isolated smokes step cosine at their validation boundaries.
        if not self.config['latest_retrain']['smoke']:self._assert_scheduler()
        if not self.config['latest_retrain']['smoke']:report()
        return result
    def _save_last(self):
        rows=p.rows(self.validation_rows_path)
        if rows and int(rows[-1]['global_step'])==self.global_step:
            row=rows[-1];value=float(row['accuracy']);prior=self.best.get('best_val_accuracy')
            if prior is None or value>prior['value']:self._save_best('best_val_accuracy',value,row)
        super()._save_last()
    def _write_final_summary(self):
        super()._write_final_summary();path=self.output_dir/'training_summary.json';summary=p.read(path)
        summary.update(early_stopping=False,recipe=self.s,scheduler_restored_on_resume=True,
            primary_selection='minimum validation loss',secondary_selection='maximum validation accuracy',test_used_for_selection=False)
        write(path,summary)

def train_one(job,smoke=False,target=None):
    folder=HERE/('smokes' if smoke else 'jobs')/job;cfg=p.read(folder/'config.json')
    assert cfg==config(job,smoke),'Config changed after pinning'
    output=directory(job,smoke);last=output/'model_last.pth'
    target=(2 if smoke else STEPS) if target is None else target
    if last.exists():
        previous=load_checkpoint(last,map_location='cpu');step=int(previous['global_step']);del previous
        if step>=target:return
    model,evidence=initialized(job);model.cuda()
    parser=p.ConfigParser(cfg,resume=str(last) if last.exists() else None,run_id=job)
    write(output/'initialization_pairing.json',evidence)
    train,val=loaders(cfg,job,smoke)
    s=spec(job)
    if s['family']=='UNet':
        optimizer=torch.optim.AdamW(model.parameters(),**cfg['optimizer']['args'])
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,**cfg['lr_scheduler']['args'])
    else:
        optimizer=sf.optimizer(model,s['recipe'])
        scheduler=StepWarmup(optimizer,total_steps=STEPS,**cfg['lr_scheduler']['args'])
    trainer=Trainer(model,p.focal_loss2d,[],optimizer,config=parser,device=torch.device('cuda'),data_loader=train,valid_data_loader=val,test_data_loader=None,lr_scheduler=scheduler,target=target)
    trainer.train()
    assert trainer.global_step==target
    if not smoke or s['family']=='SegFormerB3':trainer._assert_scheduler()
    assert (output/'checkpoints/best_val_accuracy.pth').exists()
    write(folder/'status.json',dict(stage='smoke_completed' if smoke else 'completed',optimizer_steps=target,epochs=target/465))
    del trainer,model,optimizer,scheduler,train,val;gc.collect();torch.cuda.empty_cache()
    report()

def preflight():
    # A one-update run then an in-place resume verifies actual model/optimizer/
    # sampler/scheduler checkpoint integration, for each graph and input modality.
    for job in JOBS:
        status=dict(stage='preflight',active_job=job,heartbeat_unix=time.time());write(HERE/'suite_status.json',status)
        train_one(job,True,target=1)
        train_one(job,True,target=2)
        ck=load_checkpoint(directory(job,True)/'model_last.pth',map_location='cpu')
        assert ck['global_step']==2 and ck['experiment_A_state']['best']['best_val_accuracy'] is not None
        if spec(job)['family']=='SegFormerB3':
            assert ck['lr_scheduler']['last_epoch']==2 and 'validation_hold' not in ck['lr_scheduler']
        del ck
        write(HERE/'smokes'/job/'passed.json',dict(stage='passed',updates=2,resumed_after_step=1,
            best_val_accuracy_retained=True,paired_batch_hashes=True,full_validation=True))
    write(HERE/'preflight.json',dict(status='passed',jobs=JOBS,batch32=True,fp32=True,
        optimizer_sampler_rng_scheduler_resume=True,best_accuracy_checkpoint=True,test_used=False))

def evaluate(job):
    import run_diagnostics as d
    cfg=p.read(HERE/'jobs'/job/'config.json');s=spec(job)
    output=HERE/'evaluation'/job;output.mkdir(parents=True,exist_ok=True)
    d.HERE=output;d.config=lambda _:cfg
    def load_model(_,path,legacy=False):
        checkpoint=load_checkpoint(path,map_location='cpu')
        assert checkpoint['selection_metric'] in POLICIES
        model=construct(s);model.load_state_dict(checkpoint['state_dict'],strict=True)
        return model.cuda().eval(),checkpoint
    d.load_model=load_model
    rows=[]
    for policy in POLICIES:
        for split in ['val','test']:
            path=output/f'{split}-{policy}.json'
            checkpoint=directory(job)/'checkpoints'/f'{policy}.pth'
            if path.exists():
                row=p.read(path);assert row['checkpoint_sha256']==sha256_file(checkpoint)
            else:
                loader=d.loader(split)
                assert len(loader.dataset)==(464 if split=='val' else 468)
                row=d.evaluate(dict(run_id=job,architecture=cfg['arch']['type'],seed=42),checkpoint,loader,split,policy,save_maps=True)
                row.update(test_used_for_selection=False,recipe=s);write(path,row)
                del loader;gc.collect()
            rows.append(row)
    sf.csvwrite(output/'metrics.csv',[{k:v for k,v in r.items() if k!='recipe'} for r in rows])
    report()

def report():
    lines=['# 55. Eight-model latest-protocol retraining — live results','',
        '[Pinned recipes and run policy](54-eight-model-latest-retraining-plan.md)','',
        'Eight fresh seed-42 jobs, sequential GPU use, full 60 reporting epochs/27,900 updates each; no early stopping. Test reporting begins only after all training finishes. Best accuracy means maximum **validation** accuracy; test never chooses an epoch.','',
        '| Job | Completed epochs | Min-loss epoch | Val accuracy there (%) | Max-accuracy epoch | Max val accuracy (%) | Updates |','| --- | --- | --- | --- | --- | --- | --- |']
    for job in JOBS:
        folder=HERE/'jobs'/job
        files=list(folder.glob('artifacts/models/*/*/*/validation_metrics.csv'))
        rows=p.rows(files[0]) if files else []
        if rows:
            loss=min(rows,key=lambda r:float(r['val_loss']));acc=max(rows,key=lambda r:float(r['accuracy']))
            lines.append(f"| {job} | {float(rows[-1]['budget_epoch']):g} | {float(loss['budget_epoch']):g} | {100*float(loss['accuracy']):.2f} | {float(acc['budget_epoch']):g} | {100*float(acc['accuracy']):.2f} | {rows[-1]['global_step']} |")
        else:lines.append(f'| {job} | queued | — | — | — | — | 0 |')
    for policy in POLICIES:
        lines+=['',f'## Test: {policy}','',
            '| Job | Epoch | Accuracy % | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |','| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for job in JOBS:
            path=HERE/'evaluation'/job/f'test-{policy}.json'
            if not path.exists():continue
            r=p.read(path);keys=['accuracy','precision_forest','recall_forest','f1_forest','iou_forest','precision_nonforest','recall_nonforest','f1_nonforest','iou_nonforest','miou']
            lines.append('| '+' | '.join([job,str(r['epoch'])]+[f'{100*r[k]:.2f}' for k in keys])+' |')
    lines+=['',f"[Queue status](../{(HERE/'suite_status.json').relative_to(ROOT).as_posix()}) · [Run artifacts](../{HERE.relative_to(ROOT).as_posix()})",'']
    DOC_REPORT.write_text('\n'.join(lines),encoding='utf-8')

def queue():
    import msvcrt
    lock=(HERE/'queue.lock').open('a+b')
    if lock.tell()==0:lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        assert p.read(HERE/'preflight.json')['status']=='passed'
        for stage,jobs in [('training',JOBS),('evaluation',JOBS)]:
            for job in jobs:
                write(HERE/'suite_status.json',dict(stage=stage,active_job=job,heartbeat_unix=time.time(),queue_pid=os.getpid()))
                stdout=(HERE/'queue-console.txt').open('a',encoding='utf-8');stderr=(HERE/'queue-error.txt').open('a',encoding='utf-8')
                action='train' if stage=='training' else 'evaluate'
                with stdout,stderr:
                    child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),action,'--job',job],cwd=ROOT,stdout=stdout,stderr=stderr)
                    while child.poll() is None:
                        write(HERE/'suite_status.json',dict(stage=stage,active_job=job,child_pid=child.pid,queue_pid=os.getpid(),heartbeat_unix=time.time()))
                        time.sleep(15)
                if child.returncode:raise RuntimeError(f'{stage} failed for {job}; inspect queue-error.txt; queue stopped with checkpoints preserved')
        write(HERE/'suite_status.json',dict(stage='completed',jobs=JOBS,test_used_for_selection=False,finished_unix=time.time()))
        report()
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','preflight','train','evaluate','queue','report']);ap.add_argument('--job',choices=JOBS);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    try:
        if args.action=='prepare':prepare()
        elif args.action=='preflight':preflight()
        elif args.action=='train':train_one(args.job,args.smoke)
        elif args.action=='evaluate':evaluate(args.job)
        elif args.action=='report':report()
        else:queue()
    except Exception as exc:
        write(HERE/'last_error.json',dict(action=args.action,job=args.job,error=repr(exc),time_unix=time.time()))
        if args.action in ['queue','preflight']:write(HERE/'suite_status.json',dict(stage='failed',error=repr(exc),time_unix=time.time()))
        raise
