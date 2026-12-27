"""Serial RGB reproduction and pretrained MiT-B3 comparison on frozen Experiment B."""
from __future__ import annotations
import argparse
import copy
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[2]
sys.path[:0] = [str(EXP/'architecture-improvement'), str(EXP/'diagnostics'), str(EXP), str(EXP.parent), str(EXP.parent/'experiment-A-early-step'), str(ROOT)]
from common import read_json, rows, write_rows, atomic_json, fix_seed, torch, np
import run_experiment_B as b
import run_diagnostics as d
from run_trial import ResearchTrainer
from parse_config import ConfigParser
from sampling import make_loader
from utils import WarmupPolynomialLR
from utils.training_protocol import validate_training_config, sha256_file, load_checkpoint
import train

# Windows readers/indexers can briefly prevent replacing an otherwise writable
# telemetry file. Retry the same atomic write; never change training state.
import early_step_trainer as _early_module
_original_atomic_json = _early_module.atomic_json


def retry_atomic_json(path, value):
    for attempt in range(10):
        try:
            return _original_atomic_json(path, value)
        except PermissionError:
            if attempt == 9: raise
            time.sleep(.1 * (attempt + 1))


_early_module.atomic_json = retry_atomic_json
b.atomic_json = retry_atomic_json

SEEDS = (42, 123, 2024)
ARCHES = ('UNet', 'UNetSE', 'UNetMFFSE', 'SegFormerB3')


def run_id(arch, modality, seed):
    return f'{arch.lower()}-{modality.lower()}-s{seed}'


def configure(arch, modality, seed):
    name = run_id(arch, modality, seed)
    # Copy the actual completed config rather than mutable protocol templates.
    source_arch = 'UNet' if arch == 'SegFormerB3' else arch
    label = b.ARCH_LABELS[source_arch]
    cfg = copy.deepcopy(read_json(EXP/'jobs'/f'{label}-s{seed}'/'config.json'))
    cfg['name'] = f'ExperimentB_{arch}_{modality}'
    cfg['seed'] = seed
    cfg['trainer']['save_dir'] = str(HERE/'jobs'/name/'artifacts')
    cfg['trainer']['early_stop'] = 10
    cfg['sampling_ablation']['history_path'] = str(HERE/'jobs'/name/'sampling_epochs.jsonl')
    cfg['train_data_loader']['args']['bands'] = [4,3,2] if modality == 'RGB' else list(range(1,19))
    cfg['arch']['args']['input_channels'] = 3 if modality == 'RGB' else 18
    cfg['experiment_A'].update(run_id=name, experiment_id='B-RGB-SegFormerB3', validation_steps=b.VALIDATION_STEPS, max_optimizer_steps=b.MAX_STEPS)
    cfg['experiment_A'].pop('expected_initial_state_sha256', None)
    cfg['experiment_B'].update(run_id=name, architecture=arch, experiment_id='B-RGB-SegFormerB3')
    if arch == 'SegFormerB3':
        template = read_json(ROOT/f'config/protocol_v3/CustomSegformer_{modality}.json')
        cfg['arch'] = template['arch']
        # Freeze the downloaded revision in a local snapshot, including input projection adaptation.
        # Keep the canonical name for the existing protocol validator; factory resolves pinned snapshot.
        cfg['arch']['args']['base_model'] = 'nvidia/mit-b3'
        cfg['optimizer'] = template['optimizer']
        cfg['lr_scheduler'] = template['lr_scheduler']
    cfg['rgb_segformer'] = dict(modality=modality, architecture=arch, test_used_for_selection=False,
        pretrained_revision=read_json(HERE/'pretrained.json')['revision'] if arch=='SegFormerB3' else 'existing VGG11 ImageNet initialization',
        segformer_regularization='native MiT drop path and decoder dropout, not UNet dropout 0.6' if arch=='SegFormerB3' else None)
    b.pin_config_hash(cfg)
    return cfg


def register_models():
    b.architecture_factories()
    from model.models.segformer import CustomSegformer
    def pinned_segformer(**kwargs):
        kwargs['base_model'] = read_json(HERE/'pretrained.json')['snapshot_path']
        return CustomSegformer(**kwargs)
    b.module_arch.CustomSegformer = pinned_segformer


class StepWarmup(WarmupPolynomialLR):
    def step(self, *args, **kwargs):
        if not getattr(self, 'validation_hold', False):
            return super().step(*args, **kwargs)


class SuiteTrainer(ResearchTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.config['lr_scheduler'].get('interval') == 'step':
            self.lr_scheduler.__class__ = StepWarmup
            self.lr_scheduler.validation_hold = False

    def _record_batch(self, *args, **kwargs):
        super()._record_batch(*args, **kwargs)
        if self.config['lr_scheduler'].get('interval') == 'step':
            self.lr_scheduler.validation_hold = False
            self.lr_scheduler.step()

    def _finish_validation(self, *args, **kwargs):
        if self.config['lr_scheduler'].get('interval') != 'step':
            return super()._finish_validation(*args, **kwargs)
        # Original Experiment B trainer steps cosine once per validation epoch.
        # MiT warmup/poly has already advanced once per actual optimizer update.
        self.lr_scheduler.validation_hold = True
        try:
            return super()._finish_validation(*args, **kwargs)
        finally:
            self.lr_scheduler.validation_hold = False


def loaders(cfg, seed, directory):
    def factory(*args, mode='train', **kwargs):
        loader = b._ORIGINAL_LOADER(*args, mode=mode, **kwargs)
        if mode != 'train': return loader
        loader = make_loader(loader, 'random-16', seed, directory/'sampling_epochs.jsonl')
        # Continuous batch sampler reports 1 by default. Expose one full epoch
        # to train.main so its step scheduler horizon is 60 * 465 = 27,900.
        sampler = loader.batch_sampler
        class EpochLengthSampler(type(sampler)):
            def __len__(self): return 465
        sampler.__class__ = EpochLengthSampler
        return loader
    b.module_data.Landsat8TrainDataLoader = factory


def evaluate(arch, modality, seed, cfg, model_dir):
    name = run_id(arch, modality, seed)
    directory = HERE/'jobs'/name
    d.HERE = directory/'evaluation'; d.HERE.mkdir(exist_ok=True)
    job = dict(run_id=name, architecture=cfg['arch']['type'], seed=seed)
    d.config = lambda job: cfg
    # Evaluation loader obtains normalization/bands through config(jobs()[0]).
    selected = []
    for split in ('train','val','test'):
        loader = d.loader(split)
        selected.append(d.evaluate(job, model_dir/'checkpoints/best_val_loss.pth', loader, split, 'best_val_loss', save_maps=split=='val'))
        del loader
    write_rows(directory/'metrics.csv', selected)
    policies = [selected[1]]
    loader = d.loader('val')
    for policy in ('best_val_forest_iou','best_val_miou','last'):
        path = model_dir/'model_last.pth' if policy=='last' else model_dir/'checkpoints'/f'{policy}.pth'
        policies.append(d.evaluate(job,path,loader,'val',policy))
    write_rows(directory/'checkpoint_policies.csv',policies)
    summary = read_json(model_dir/'training_summary.json')
    atomic_json(directory/'result.json',dict(architecture=arch, modality=modality, seed=seed, run_id=name,
        metrics=selected, checkpoint_policies=policies, summary=summary, config_sha256=sha256_file(directory/'config.json'),
        test_used_for_selection=False))


def one(arch, modality, seed, smoke=False, cpu=False):
    cfg = configure(arch,modality,seed)
    name = run_id(arch,modality,seed)
    directory = HERE/('cpu-smokes' if cpu else 'smokes' if smoke else 'jobs')/name
    directory.mkdir(parents=True,exist_ok=True)
    if not smoke and (directory/'result.json').exists(): return
    if smoke:
        cfg['name'] += '_smoke'
        cfg['trainer']['save_dir'] = str(directory/'artifacts')
        cfg['experiment_A'].update(validation_steps=[1,2], max_optimizer_steps=2)
    if cpu:
        cfg['n_gpu']=0
        torch.set_num_threads(2)
    b.pin_config_hash(cfg)
    validate_training_config(cfg)
    config_path = directory/'config.json'
    if config_path.exists() and read_json(config_path) != cfg: raise ValueError('Existing config differs: '+name)
    atomic_json(config_path,cfg)
    register_models()
    loaders(cfg,seed,directory)
    train.Trainer = SuiteTrainer
    path = directory/'artifacts/models'/cfg['name']/cfg['arch']['type']/name
    resume = path/'model_last.pth'
    parser = ConfigParser(cfg,resume=str(resume) if resume.exists() else None, run_id=name)
    train.main(parser)
    if smoke:
        checkpoint = load_checkpoint(path/'model_last.pth', map_location='cpu')
        if arch=='SegFormerB3':
            scheduler = checkpoint['lr_scheduler']
            assert scheduler['last_epoch'] == 2, scheduler
            assert scheduler['total_steps'] == 27900, scheduler
        atomic_json(directory/'passed.json',dict(status='passed', optimizer_updates=2, checkpoint_sha256=sha256_file(resume)))
    else: evaluate(arch,modality,seed,cfg,path)


def prepare():
    HERE.mkdir(exist_ok=True)
    (HERE/'configs').mkdir(exist_ok=True)
    if not (HERE/'pretrained.json').exists():
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download('nvidia/mit-b3', allow_patterns=['config.json','model.safetensors','pytorch_model.bin']))
        atomic_json(HERE/'pretrained.json',dict(model='nvidia/mit-b3',revision=snapshot.name,snapshot_path=str(snapshot),
            files={p.name:sha256_file(p) for p in snapshot.iterdir() if p.is_file()}))
    jobs=[]
    # RGB SegFormer first; then seed-42 comparisons, followed by all replications.
    combinations=[('SegFormerB3','RGB'),('UNet','RGB'),('UNetSE','RGB'),('UNetMFFSE','RGB'),('SegFormerB3','MS')]
    for seed in SEEDS:
        for arch,modality in combinations:
            cfg=configure(arch,modality,seed)
            validate_training_config(cfg)
            name=run_id(arch,modality,seed)
            atomic_json(HERE/'configs'/f'{name}.json',cfg)
            jobs.append(dict(architecture=arch,modality=modality,seed=seed,run_id=name))
    atomic_json(HERE/'plan.json',dict(jobs=jobs,reused_ms_runs=read_json(EXP/'queued_jobs.json')['jobs'],
        split_sha256=cfg['train_data_loader']['args']['split_manifest_sha256'], maximum_epochs=60,patience=10,
        primary_checkpoint='minimum validation W1 focal loss',rgb_bands=[4,3,2],test_used_for_selection=False,
        scheduling='Wait for existing architecture-improvement supervisor, then single GPU serial jobs.'))


def report():
    import build_report
    build_report.build()


def cpu_preflight():
    import gc
    from utils.training_protocol import load_normalization
    torch.set_num_threads(2)
    register_models()
    checks=[]
    for arch,modality in [('SegFormerB3','RGB'),('SegFormerB3','MS'),('UNet','RGB'),('UNetSE','RGB'),('UNetMFFSE','RGB')]:
        cfg=configure(arch,modality,42)
        fix_seed(42)
        model=getattr(b.module_arch,cfg['arch']['type'])(**cfg['arch']['args']).cpu().train()
        logits,prob=model(torch.randn(2,cfg['arch']['args']['input_channels'],128,128))
        assert logits.shape==(2,2,128,128) and torch.isfinite(logits).all()
        assert torch.allclose(prob.sum(1),torch.ones_like(prob[:,0]),atol=1e-5)
        loss=torch.nn.functional.cross_entropy(logits,torch.randint(0,2,(2,128,128)))
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if arch=='SegFormerB3':
            optimizer=torch.optim.AdamW(model.parameters(),**cfg['optimizer']['args'])
            scheduler=WarmupPolynomialLR(optimizer,total_steps=27900,**cfg['lr_scheduler']['args'])
            scheduler.__class__=StepWarmup
            optimizer.step();scheduler.step()
            scheduler.validation_hold=True;scheduler.step();scheduler.validation_hold=False
            assert scheduler.last_epoch==1 and scheduler.total_steps==27900
            assert scheduler.warmup_steps==1395
            del optimizer,scheduler
        args=cfg['train_data_loader']['args']
        mean,std=load_normalization(args['normalization_path'],args['normalization_sha256'],args['split_manifest_sha256'],args['bands'])
        assert len(mean)==len(args['bands'])
        checks.append(dict(architecture=arch,modality=modality,output_shape=list(logits.shape),finite_gradients=True,normalization_channels=len(mean)))
        print('CPU PREFLIGHT PASSED',arch,modality,flush=True)
        del model,logits,prob,loss;gc.collect()
    atomic_json(HERE/'cpu_preflight.json',dict(status='passed',checks=checks,segformer_scheduler_total_steps=27900,warmup_steps=1395))


def suite():
    import ctypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_bool,ctypes.c_ulong]
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    def alive(pid):
        handle=kernel.OpenProcess(0x00100000,False,pid)
        if not handle:return False
        try:return kernel.WaitForSingleObject(handle,0)==258
        finally:kernel.CloseHandle(handle)
    assert read_json(HERE/'cpu_preflight.json')['status']=='passed'
    lock=HERE/'suite.pid'
    if lock.exists() and alive(int(lock.read_text())): raise RuntimeError('Suite already live')
    lock.write_text(str(os.getpid()))
    old_lock=EXP/'architecture-improvement/suite.lock'
    if old_lock.exists():
        pid=int(old_lock.read_text())
        handle=kernel.OpenProcess(0x00100000,False,pid)
        if handle:
            atomic_json(HERE/'status.json',dict(status='waiting',waiting_for_pid=pid))
            try:
                while kernel.WaitForSingleObject(handle,0)==258: time.sleep(30)
            finally:kernel.CloseHandle(handle)
    plan=read_json(HERE/'plan.json')
    for job in plan['jobs']:
        name=job['run_id']
        if (HERE/'jobs'/name/'result.json').exists(): continue
        # Validate actual full batch + backward + two optimizer/validation steps
        # once for each graph/modality before starting its full first-seed run.
        for smoke in ([True,False] if job['seed']==42 else [False]):
            if smoke and (HERE/'smokes'/name/'passed.json').exists(): continue
            command=[sys.executable,str(__file__),'--one',job['architecture'],job['modality'],str(job['seed'])]
            if smoke: command.append('--smoke')
            directory=HERE/('smokes' if smoke else 'jobs')/name
            directory.mkdir(parents=True,exist_ok=True)
            with (directory/'console.txt').open('a') as out,(directory/'error.txt').open('a') as err:
                child=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err)
                atomic_json(HERE/'status.json',dict(status='running',job=job,smoke=smoke,pid=child.pid))
                while child.poll() is None:
                    progress=next(iter((directory/'artifacts/models').glob('*/ */*/progress.json'.replace(' ',''))),None)
                    state=dict(status='running',job=job,smoke=smoke,pid=child.pid)
                    if progress and progress.exists():
                        try:
                            latest=read_json(progress)
                            state.update({k:latest.get(k) for k in ('global_step','budget_epoch','elapsed_seconds','bad_validation_epochs')})
                        except (OSError,ValueError): pass
                    atomic_json(HERE/'status.json',state)
                    time.sleep(30)
                code=child.returncode
            if code: raise RuntimeError(f'{name} exited {code}; see {directory}/error.txt')
        report()
    atomic_json(HERE/'status.json',dict(status='completed',jobs=len(plan['jobs'])))
    report()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--suite',action='store_true');p.add_argument('--cpu-preflight',action='store_true')
    p.add_argument('--one',nargs=3);p.add_argument('--smoke',action='store_true');p.add_argument('--smoke-cpu',action='store_true');a=p.parse_args()
    if a.prepare: prepare();report()
    elif a.cpu_preflight: cpu_preflight()
    elif a.one: one(a.one[0],a.one[1],int(a.one[2]),a.smoke or a.smoke_cpu,a.smoke_cpu)
    elif a.suite:
        try: suite()
        except Exception as e:
            atomic_json(HERE/'status.json',dict(status='failed',error=str(e)));raise
