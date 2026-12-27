"""Paired seed-42, full-budget depth diagnostics. No test-set evaluation."""
from __future__ import annotations
import argparse,copy,csv,gc,hashlib,json,math,os,random,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
ROOT=EXP.parents[2]
sys.path[:0]=[str(ROOT),str(EXP/'architecture-improvement'),str(EXP/'diagnostics'),str(EXP),str(EXP.parent/'experiment-A-early-step'),str(EXP.parent)]
import run_experiment_B as b
from run_trial import ResearchTrainer
from models import build_model,architecture
from sampling import EpochCropSampler
from early_step_trainer import atomic_json,append_csv
from parse_config import ConfigParser
from utils.training_protocol import validate_training_config,load_checkpoint,sha256_file
from utils import encode_segmentation_target
from model.loss import focal_loss2d
from analysis.unified_failure_audit.inference import source_loader
from analysis.unified_failure_audit.metrics import confusion,scores

EPOCHS=[0,1,2,4,8,12,20,30,40,50,60]
JOBS=['vanilla-s42','full-mff-encse-s42']
MAX_STEPS=27900

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline=''))) if Path(p).exists() else []
def h(value):return hashlib.sha256(json.dumps(value,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def fix_seed():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

class PairedSampler(EpochCropSampler):
    def _next_epoch(self):
        self.sampling_epoch+=1
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.sampling_epoch]))
        self.plan=[]
        for path in self.paths:
            origins=self.origins[path]
            chosen=rng.choice(len(origins),16,replace=False)
            self.plan.extend((path,int(origins[i,0]),int(origins[i,1])) for i in chosen)
        seed=int(np.random.SeedSequence([self.seed,self.sampling_epoch,913]).generate_state(1)[0])
        self.order=torch.randperm(len(self.plan),generator=torch.Generator().manual_seed(seed)).tolist()
        self.cursor=0
        with self.history.open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(sampling_epoch=self.sampling_epoch,crops=len(self.plan),coordinates_sha256=h(self.plan),order_sha256=h(self.order)))+'\n')
    def __iter__(self):
        while True:
            if self.cursor==len(self.order):self._next_epoch()
            coordinate=self.plan[self.order[self.cursor]]
            self.cursor+=1;self.exposures[coordinate[0]]+=1
            seed=int(np.random.SeedSequence([42,self.sampling_epoch,self.cursor,177]).generate_state(1)[0])
            yield (*coordinate,seed)

class PairedDataset(Dataset):
    def __init__(self,original):
        self.original=original;self.records=[]
        original.all_images=[original.all_images[0]];original.total_images=1
    def __len__(self):return 1
    def __getitem__(self,coordinate):
        path,r,c,seed=coordinate
        self.original.all_images[0]=(path,r,c)
        state=np.random.get_state()
        try:
            np.random.seed(seed);sample=self.original[0]
        finally:np.random.set_state(state)
        self.records.append((Path(path).name,r,c,seed))
        return sample

def loader(cfg,job):
    args=cfg['train_data_loader']['args']
    original=b._ORIGINAL_LOADER(**args)
    dataset=original.dataset
    history=HERE/('smokes' if cfg['paired_depth']['smoke'] else 'jobs')/job/'sampling_epochs.jsonl'
    history.parent.mkdir(parents=True,exist_ok=True)
    sampler=PairedSampler(dataset,'random-16',42,929*256,history)
    stream=PairedDataset(dataset)
    result=DataLoader(stream,batch_size=32,sampler=sampler,num_workers=0,pin_memory=original.pin_memory)
    class FullEpochBatchSampler(type(result.batch_sampler)):
        def __len__(self):return 465
    result.batch_sampler.__class__=FullEpochBatchSampler
    result.crop_sampler=sampler;result.exposure_tracker=sampler;result.n_samples=929*16
    return result

def configure(job,smoke=False):
    # Pin the completed experiment recipe, avoiding mutable template defaults.
    cfg=copy.deepcopy(read(EXP/'jobs/vanilla-unet-ms-s42/config.json'))
    cfg['name']='PairedDepth60_UNetMS'
    cfg['arch']={'type':'ResearchUNet','args':architecture(mff=job!='vanilla-s42',se=job!='vanilla-s42',full=job!='vanilla-s42')}
    cfg['trainer'].update(epochs=60,early_stop=0,pretrained_model=None,save_dir=str(HERE/('smokes' if smoke else 'jobs')/job/'artifacts'))
    cfg['trainer'].pop('initial_state_path',None);cfg['trainer'].pop('initial_state_sha256',None)
    cfg['experiment_A'].pop('expected_initial_state_sha256',None)
    cfg['experiment_A'].update(run_id=job,experiment_id='paired-depth-s42-full60',max_optimizer_steps=2 if smoke else MAX_STEPS,
        validation_steps=[1,2] if smoke else list(range(465,MAX_STEPS+1,465)))
    cfg['experiment_B'].update(run_id=job,architecture=job,max_budget_epochs=60,early_stopping_patience=None)
    cfg['paired_depth']=dict(seed=42,early_stopping=False,full_epochs=60,optimizer_steps=MAX_STEPS,diagnostic_epochs=EPOCHS,
        shared_initialization='copy every canonical Vanilla state tensor with identical name and shape',
        sampling='independent coordinate/shuffle/per-sample A1 seeds; identical across architectures',
        full_width=True,encoder_se_only=True,test_evaluation=False,smoke=smoke)
    b.pin_config_hash(cfg)
    return cfg

def prepare():
    HERE.mkdir(exist_ok=True)
    for job in JOBS:(HERE/'jobs'/job).mkdir(parents=True,exist_ok=True)
    canonical=HERE/'canonical_initial_state.pth'
    if not canonical.exists():
        fix_seed();model=build_model(**architecture());torch.save(model.state_dict(),canonical)
        del model;gc.collect()
    sha=sha256_file(canonical)
    atomic_json(HERE/'plan.json',dict(seed=42,epochs=60,early_stopping=False,optimizer_steps_per_run=MAX_STEPS,
        updates_per_epoch=465,crops_per_update=32,crop_exposures_per_run=MAX_STEPS*32,
        source_split=dict(train=929,val=116,test=117),diagnostic_epochs=EPOCHS,
        jobs=JOBS,queue='sequential: Vanilla then full-width MFF + encoder-only SE',
        canonical_initial_state_sha256=sha,test_evaluated=False))
    for job in JOBS:atomic_json(HERE/'jobs'/job/'config.json',configure(job))

def initialize(cfg,job):
    fix_seed();model=build_model(**cfg['arch']['args'])
    canonical=torch.load(HERE/'canonical_initial_state.pth',map_location='cpu',weights_only=True)
    state=model.state_dict();compatible={n:p for n,p in canonical.items() if n in state and p.shape==state[n].shape}
    state.update(compatible);model.load_state_dict(state,strict=True)
    assert all(torch.equal(model.state_dict()[n],p) for n,p in compatible.items())
    atomic_json(HERE/'jobs'/job/'initialization_pairing.json',dict(canonical_sha256=sha256_file(HERE/'canonical_initial_state.pth'),
        copied_tensors=len(compatible),canonical_tensors=len(canonical),all_canonical_tensors_compatible=len(compatible)==len(canonical),
        copied_parameters=sum(p.numel() for p in compatible.values()),all_shared_tensors_equal=True))
    return model.cuda()

class PairedTrainer(ResearchTrainer):
    def __init__(self,*a,**kw):
        self.live_features={};self.hooks=[];self.capture=False
        super().__init__(*a,**kw)
        self.patience=float('inf');self.job=self.config['experiment_A']['run_id']
        self.jobroot=HERE/('smokes' if self.config['paired_depth']['smoke'] else 'jobs')/self.job
        self.reference={int(r['global_step']):r['batch_sha256'] for r in rows(HERE/'jobs/vanilla-s42/batch_stream.csv')} if self.job!='vanilla-s42' and not self.config['paired_depth']['smoke'] else {}
        for name in ['mff1','mff2','mff3','mff4'] if hasattr(self.model,'mff1') else ['encoder_1','encoder_2','encoder_3','encoder_4']:
            module=getattr(self.model,name)
            self.hooks.append(module.register_forward_hook(self.feature_hook(name)))
        # Trim telemetry written beyond the last atomic resumable checkpoint.
        for filename in ['batch_stream.csv','branch_training.csv']:
            self._truncate_csv(self.jobroot/filename,'global_step',self.global_step)
    def feature_hook(self,name):
        def hook(module,inputs,output):
            active=self.capture or (self.model.training and ((self.global_step+1)%25==0 or (self.global_step+1)%465==0 or self.global_step==0))
            if active:
                self.live_features[name]=dict(feature_rms=float(output.detach().square().mean().sqrt()),feature_l2=float(output.detach().norm()))
        return hook
    def _record_batch(self,*args,**kw):
        super()._record_batch(*args,**kw)
        records=self.data_loader.dataset.records;assert len(records)==32
        value=h(records);self.data_loader.dataset.records=[]
        if self.reference:assert self.reference[self.global_step]==value,f'Batch mismatch at {self.global_step}'
        append_csv(self.jobroot/'batch_stream.csv',dict(global_step=self.global_step,batch_sha256=value),['global_step','batch_sha256'])
        if self.live_features:
            for name,feature in self.live_features.items():
                module=getattr(self.model,name);params=[p for p in module.parameters() if p.grad is not None]
                norm=float(torch.stack([p.grad.detach().square().sum() for p in params]).sum().sqrt())
                r=dict(global_step=self.global_step,epoch=self._budget_epoch(),branch=name,grad_l2_postclip=norm,
                    parameter_count=sum(p.numel() for p in params),**feature)
                append_csv(self.jobroot/'branch_training.csv',r,list(r))
                self.tb_writer.add_scalar('branches/'+name+'/grad_l2_postclip',norm,self.global_step)
                self.tb_writer.add_scalar('branches/'+name+'/feature_rms',feature['feature_rms'],self.global_step)
            self.live_features={}
    def archive(self,epoch):
        path=self.output_dir/'trajectory'/f'epoch_{epoch:02d}.pth'
        if not path.exists():self._atomic_torch_save(dict(state_dict=self.model.state_dict(),config=self.config.config,
            global_step=self.global_step,epoch=epoch,selection='scheduled trajectory snapshot; not selected by test',seed=42),path)
    def diagnose(self,epoch):
        if self.config['paired_depth']['smoke']:return
        marker=self.jobroot/'diagnostics'/f'epoch_{epoch:02d}.json'
        if marker.exists():return
        marker.parent.mkdir(parents=True,exist_ok=True)
        for filename in ['branch_probe.csv','branch_sensitivity.csv']:
            self._truncate_csv(self.jobroot/filename,'global_step',self.global_step-1)
        rng=self._capture_rng_state();self.model.eval();self.capture=True
        try:
            manifest=read(EXP/'split_manifest.json');trainnames=sorted(manifest['splits']['train']['file_ids'])
            regions=['karak','hangu','kohistan','swat','abbottabad','chitral','mansehra','shangla']
            probe_names=[next(n for n in trainnames if n.startswith(region+'_')) for region in regions]
            probe=source_loader(dict(config=self.config.config,historical=False),probe_names)
            x,raw=next(iter(probe));x=x.cuda().float();target,_=encode_segmentation_target(raw.cuda(),mask_unknown_labels=True)
            self.model.zero_grad(set_to_none=True);logits,prob=self.model(x)
            loss=self.criterion(logits,target);loss.backward()
            for name,feature in self.live_features.items():
                params=[p for p in getattr(self.model,name).parameters() if p.grad is not None]
                grad=float(torch.stack([p.grad.square().sum() for p in params]).sum().sqrt())
                r=dict(epoch=epoch,global_step=self.global_step,branch=name,grad_l2=grad,mode='eval-mode fixed training probe',**feature)
                append_csv(self.jobroot/'branch_probe.csv',r,list(r))
            self.live_features={};self.capture=False;self.model.zero_grad(set_to_none=True)
            del probe,x,raw,target,logits,prob,loss
            valnames=sorted(manifest['splits']['val']['file_ids'])
            val=source_loader(dict(config=self.config.config,historical=False),valnames)
            baseline=[];results=[]
            cases=['baseline','decoder_4'] if not hasattr(self.model,'mff1') else ['baseline','mff1','mff2','mff3','mff4','decoder_4']
            for case in cases:
                counts=np.zeros(4,dtype=np.int64);changed=0;maxdelta=0.;sumdelta=0.
                handle=getattr(self.model,case).register_forward_hook(lambda m,a,o:torch.zeros_like(o)) if case!='baseline' else None
                try:
                    with torch.inference_mode():
                        for i,(x,raw) in enumerate(val):
                            _,p=self.model(x.cuda().float());p=p[:,1].cpu().numpy()
                            y,_=encode_segmentation_target(raw,mask_unknown_labels=True)
                            y=y.masked_fill(y==-100,255).numpy().astype(np.uint8);valid=y!=255
                            counts+=confusion(y,p>=.5)
                            if case=='baseline':baseline.append(p.copy())
                            else:
                                delta=np.abs(p-baseline[i]);maxdelta=max(maxdelta,float(delta[valid].max()));sumdelta+=float(delta[valid].sum(dtype=np.float64))
                                changed+=int((((p>=.5)!=(baseline[i]>=.5))&valid).sum())
                finally:
                    if handle:handle.remove()
                metrics=scores(counts);assert metrics['valid_pixels']==5707718
                r=dict(epoch=epoch,global_step=self.global_step,zeroed_branch=case,changed_predictions=changed,
                    mean_abs_probability_delta=sumdelta/metrics['valid_pixels'],max_abs_probability_delta=maxdelta,**metrics)
                results.append(r);append_csv(self.jobroot/'branch_sensitivity.csv',r,list(r))
            atomic_json(marker,dict(epoch=epoch,global_step=self.global_step,probe_sources=probe_names,validation=results,
                checkpoint=str(self.output_dir/'trajectory'/f'epoch_{epoch:02d}.pth'),rng_restored=True))
        finally:
            self.capture=False;self.live_features={};self.model.zero_grad(set_to_none=True);self.model.train();self._restore_rng_state(rng)
            gc.collect();torch.cuda.empty_cache()
    def _finish_validation(self,*a,**kw):
        result=super()._finish_validation(*a,**kw)
        epoch=int(self.global_step//465)
        if not self.config['paired_depth']['smoke'] and epoch in EPOCHS:
            self.archive(epoch);self.diagnose(epoch)
        report()
        return result
    def _write_final_summary(self):
        super()._write_final_summary()
        path=self.output_dir/'training_summary.json';data=read(path)
        data.update(early_stopping_enabled=False,early_stopping_patience=None,full_epochs_requested=60,paired_depth=self.config['paired_depth'])
        atomic_json(path,data)

def report():
    lines=['# Paired Vanilla vs full-width MFF+SE — seed 42, full 60 epochs','',
        'Sequential new runs; early stopping disabled. Same frozen larger split, Random-16/A1, W1 focal, batch 32, dropout 0.6, clip 0.5, AdamW 3e-4/1e-4, cosine 60 epochs to 1e-6, normalization and minimum-validation-loss checkpoint rule. No test evaluation.','',
        'Compatible shared tensors are copied from one canonical Vanilla initialization. Coordinate, shuffle and per-sample augmentation seeds are architecture-independent. MFF uses full skip widths 64/128/256/512 and encoder-only SE. This is a two-model comparison of MFF+SE as a package; it does not isolate MFF from SE individually. No residual or identity-SE intervention is introduced.','',
        'Both runs receive 27,900 updates / 892,800 crop exposures. One reported epoch = 465 updates; batches remain full and stream across sampling-cycle boundaries (929×16 crops = 464.5 batches).','',
        '| Run | Completed validation epoch | Steps | Best-loss epoch | Best val Forest IoU | Best val mIoU |','| --- | --- | --- | --- | --- | --- |']
    histories={}
    for job in JOBS:
        directory=HERE/'jobs'/job;history=[]
        for path in directory.glob('artifacts/models/*/ResearchUNet/*/validation_metrics.csv'):history=rows(path)
        histories[job]=history
        if history:
            last=history[-1];best=min(history,key=lambda r:float(r['val_loss']))
            lines.append(f"| {job} | {last['budget_epoch']} | {last['global_step']} | {best['budget_epoch']} | {float(best['iou_forest']):.5f} | {float(best['mean_iou']):.5f} |")
        else:lines.append(f'| {job} | pending | — | — | — | — |')
    lines+=['','## Branch diagnostics','',
        'Scheduled epochs: '+', '.join(map(str,EPOCHS))+'. Fixed diverse training probe: gradients and feature L2/RMS in evaluation mode. During training: feature norms and post-clip gradient norms every 25 updates and at validation boundaries. Full 116-source validation: zero each MFF output separately and zero the deepest decoder output, recording Forest IoU, mIoU, changed predictions and probability deltas. All diagnostic RNG state is restored.','']
    for job in JOBS:
        lines.append(f'- [{job} sensitivity](jobs/{job}/branch_sensitivity.csv), [fixed probe](jobs/{job}/branch_probe.csv), [training norms](jobs/{job}/branch_training.csv), [batch hashes](jobs/{job}/batch_stream.csv).')
    if all(histories.values()):
        reference=rows(HERE/'jobs/vanilla-s42/batch_stream.csv');candidate=rows(HERE/'jobs/full-mff-encse-s42/batch_stream.csv')
        matched=sum(a==b for a,b in zip(reference,candidate))
        lines+=['',f'Observed batch-stream pairing: {matched:,}/{len(candidate):,} candidate updates exactly match Vanilla.']
        if len(candidate)==MAX_STEPS:assert len(reference)==MAX_STEPS and matched==MAX_STEPS
    lines+=['','## Validation at matched training steps','',
        '| Epoch | Vanilla loss | MFF+SE loss | Vanilla Forest IoU | MFF+SE Forest IoU | IoU delta | Vanilla mIoU | MFF+SE mIoU |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |']
    candidates={r['global_step']:r for r in histories[JOBS[1]]}
    for a in histories[JOBS[0]]:
        if a['global_step'] in candidates:
            c=candidates[a['global_step']]
            lines.append(f"| {a['budget_epoch']} | {float(a['val_loss']):.5f} | {float(c['val_loss']):.5f} | {float(a['iou_forest']):.5f} | {float(c['iou_forest']):.5f} | {float(c['iou_forest'])-float(a['iou_forest']):+.5f} | {float(a['mean_iou']):.5f} | {float(c['mean_iou']):.5f} |")
    sensitivity=rows(HERE/'jobs/full-mff-encse-s42/branch_sensitivity.csv')
    if sensitivity:
        lines+=['','## Deep MFF route across checkpoints','',
            '| Epoch | Zeroing mff4: changed predictions (%) | Forest IoU before | Forest IoU after | Mean probability change |',
            '| --- | --- | --- | --- | --- |']
        for r in sensitivity:
            if r['zeroed_branch']=='mff4':
                baseline=next(b for b in sensitivity if b['epoch']==r['epoch'] and b['zeroed_branch']=='baseline')
                lines.append(f"| {r['epoch']} | {100*int(r['changed_predictions'])/int(r['valid_pixels']):.5f} | {float(baseline['iou_forest']):.5f} | {float(r['iou_forest']):.5f} | {float(r['mean_abs_probability_delta']):.8f} |")
    if all(len(histories[j])==60 for j in JOBS):
        a=min(histories[JOBS[0]],key=lambda r:float(r['val_loss']));c=min(histories[JOBS[1]],key=lambda r:float(r['val_loss']))
        lasta=histories[JOBS[0]][-1];lastc=histories[JOBS[1]][-1]
        lines+=['','## Seed-42 interpretation','',
            f"At minimum-validation-loss checkpoints, MFF+SE minus Vanilla Forest IoU = {float(c['iou_forest'])-float(a['iou_forest']):+.5f}; mIoU = {float(c['mean_iou'])-float(a['mean_iou']):+.5f}.",
            f"At matched endpoint epoch 60, Forest IoU delta = {float(lastc['iou_forest'])-float(lasta['iou_forest']):+.5f}; mIoU delta = {float(lastc['mean_iou'])-float(lasta['mean_iou']):+.5f}.",'',
            'Interpret the deep-route table together with these scores: stronger branch influence with no metric gain argues against weak use of that branch being the sole limiting cause. Persistently weak influence leaves the restoration mechanism untested. These are single-seed descriptive findings; they do not establish an architecture ranking or statistical significance. More seeds are not automatically launched.']
    lines+=['','Reports/curves are updated as checkpoints arrive. A later best epoch alone is not an improvement.','']
    (HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    if any(histories.values()):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for job,history in histories.items():
            if history:
                for ax,key in zip(axes,['val_loss','iou_forest','mean_iou']):
                    ax.plot([float(r['budget_epoch']) for r in history],[float(r[key]) for r in history],label=job)
                    ax.set_xlabel('epoch');ax.set_ylabel(key);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(HERE/'convergence.png',dpi=150);plt.close(fig)

def one(job,smoke=False):
    cfg=configure(job,smoke);validate_training_config(cfg)
    jobroot=HERE/('smokes' if smoke else 'jobs')/job;jobroot.mkdir(parents=True,exist_ok=True)
    checkpoint=jobroot/'artifacts/models'/cfg['name']/'ResearchUNet'/job/'model_last.pth'
    summary=checkpoint.parent/'training_summary.json'
    if summary.exists() and int(read(summary)['total_optimizer_steps'])>=(2 if smoke else MAX_STEPS):return
    model=initialize(cfg,job)
    parser=ConfigParser(cfg,resume=str(checkpoint) if checkpoint.exists() else None,run_id=job)
    loaded=loader(cfg,job)
    val=b._ORIGINAL_LOADER(**cfg['train_data_loader']['args'],mode='val')
    optimizer=torch.optim.AdamW(model.parameters(),**cfg['optimizer']['args'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,**cfg['lr_scheduler']['args'])
    trainer=PairedTrainer(model,focal_loss2d,[],optimizer,config=parser,device=torch.device('cuda'),data_loader=loaded,valid_data_loader=val,test_data_loader=None,lr_scheduler=scheduler)
    if trainer.global_step==0 and not smoke:trainer._save_last();trainer.archive(0);trainer.diagnose(0)
    # Finish a diagnostic missed by an interruption immediately after checkpoint save.
    epoch=trainer.global_step//465
    if trainer.global_step and epoch in EPOCHS and not smoke:trainer.archive(epoch);trainer.diagnose(epoch)
    atomic_json(jobroot/'status.json',dict(status='running',global_step=trainer.global_step,early_stopping=False))
    trainer.train()
    assert trainer.global_step==(2 if smoke else MAX_STEPS)
    atomic_json(jobroot/'status.json',dict(status='completed',optimizer_steps=trainer.global_step,epochs=trainer._budget_epoch(),early_stopping=False))
    for hook in trainer.hooks:hook.remove()
    del trainer,model,loaded,val,optimizer,scheduler;gc.collect();torch.cuda.empty_cache()
    report()

def preflight():
    prepare()
    # Verify pairing across architecture construction and a sampler resume boundary.
    configs=[configure(j,True) for j in JOBS];signatures=[]
    for cfg,job in zip(configs,JOBS):
        model=initialize(cfg,job);del model;gc.collect();torch.cuda.empty_cache()
        stream=loader(cfg,job);it=iter(stream)
        x,y=next(it);first=h(stream.dataset.records);xhash=hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest()
        state=copy.deepcopy(stream.crop_sampler.state_dict());next(it);expected=list(stream.dataset.records[32:]);stream.dataset.records=[]
        stream.crop_sampler.load_state_dict(state);next(iter(stream));assert stream.dataset.records==expected
        signatures.append(dict(job=job,coordinate_augmentation_hash=first,image_mask_hash=xhash,resume_stream_exact=True))
        del stream,it,x,y;gc.collect()
    assert signatures[0]['coordinate_augmentation_hash']==signatures[1]['coordinate_augmentation_hash']
    assert signatures[0]['image_mask_hash']==signatures[1]['image_mask_hash']
    for job in JOBS:one(job,True)
    atomic_json(HERE/'preflight.json',dict(status='passed',pairing=signatures,batch32_fp32_forward_backward_and_full_validation=True,
        no_early_stop=True,shared_initialization_verified=True))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','preflight','suite','one','report']);ap.add_argument('--job',choices=JOBS);a=ap.parse_args()
    if a.action=='prepare':prepare();report()
    elif a.action=='preflight':preflight()
    elif a.action=='report':report()
    elif a.action=='one':one(a.job)
    else:
        assert read(HERE/'preflight.json')['status']=='passed'
        atomic_json(HERE/'suite_status.json',dict(status='running',queue=JOBS,early_stopping=False))
        for job in JOBS:
            atomic_json(HERE/'suite_status.json',dict(status='running',active_job=job,queue=JOBS,early_stopping=False))
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'one','--job',job],cwd=ROOT,check=True)
        atomic_json(HERE/'suite_status.json',dict(status='completed',jobs=JOBS,epochs_per_run=60,steps_per_run=MAX_STEPS))
        report()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        atomic_json(HERE/'last_error.json',dict(error=repr(exc),time_utc=time.time()))
        if len(sys.argv)>1 and sys.argv[1] in ('suite','one'):
            atomic_json(HERE/'suite_status.json',dict(status='failed',error=repr(exc),queue=JOBS))
        raise
