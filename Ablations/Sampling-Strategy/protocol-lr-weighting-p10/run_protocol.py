"""Sequential LR -> weighting -> validation freeze -> descriptive test queue."""
import argparse
import copy
import csv
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLING = HERE.parent
ROOT = SAMPLING.parent.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(SAMPLING))
from report import atomic_json

REFERENCE = ROOT/'saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42_complete_2/config.json'
LR_JOBS = [('lr-3e-4',3e-4),('lr-1e-4',1e-4),('lr-5e-5',5e-5)]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_dir(job):
    return HERE/'jobs'/job/'models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42'


def summary(job):
    p = model_dir(job)/'summary.json'
    return read(p) if p.exists() else None


def prepare():
    from utils.training_protocol import validate_training_config
    reference = read(REFERENCE)
    probe = copy.deepcopy(reference)
    probe['trainer']['early_stop'] = 10
    manifest = validate_training_config(probe)
    if reference['arch'] != {'type':'UNet','args':{'input_channels':18,'num_classes':2,'topology':'ENC_4_DEC_4'}}:
        raise ValueError('Expected Vanilla UNet-MS')
    plan_path = HERE/'plan.json'
    if plan_path.exists():
        plan = read(plan_path)
        if plan['reference_sha256'] != sha(REFERENCE):
            raise ValueError('Reference config changed; refusing to reuse suite')
        if plan['class_weights'] != read(HERE/'class_weights.json'):
            raise ValueError('Pinned class weights changed')
        return plan
    import numpy as np
    counts = [0,0]
    args = reference['train_data_loader']['args']
    for name in manifest['splits']['train']['file_ids']:
        with (ROOT/args['data_dir']/name).open('rb') as handle:
            _,mask = pickle.load(handle,encoding='latin1')
        counts[0] += int(np.count_nonzero(mask==1))
        counts[1] += int(np.count_nonzero(mask==2))
    if not all(counts): raise ValueError('Both training classes required')
    forest_weight = 10*(counts[0]/counts[1])**0.5
    weights = {'unique_valid_training_pixels':counts,'class_order':['non_forest','forest'],
               'frequencies':[n/sum(counts) for n in counts],
               'W0':[10.,10.],'W1':[10.,forest_weight],
               'formula':'alpha_c proportional to 1/sqrt(f_c), normalized so alpha_non_forest=10',
               'counting':'Each frozen training source tile counted once, full tile, labels 1 and 2 only',
               'split_manifest_sha256':args['split_manifest_sha256']}
    atomic_json(HERE/'class_weights.json',weights)
    plan = {'reference':str(REFERENCE),'reference_sha256':sha(REFERENCE),
            'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
            'seed':42,'max_epochs':60,'patience':10,'sampling':'fixed dense stride-8 grid, 256 crops/tile',
            'augmentation':'Existing A1 paired flips','updates_per_epoch':2360,'max_optimizer_steps':141600,
            'class_weights':weights,
            'queue':[j for j,_ in LR_JOBS]+['select-lr','weighting-W0 (reuse selected LR run)','weighting-W1','freeze-recipe','test-all-candidates'],
            'lr_selection':'Lowest minimum validation focal loss (W0); ties by higher Forest F1 at that loss-selected checkpoint',
            'weight_selection':'Higher validation Forest F1 at each objective-loss-selected checkpoint; ties by higher mIoU then lower common unweighted validation focal loss; exact ties retain W0',
            'interpretation':'Single-seed exploratory margins; later best epoch alone is not an improvement',
            'test_policy':'No test evaluation before LR and weighting decisions are frozen; tests never enter selection'}
    atomic_json(plan_path,plan)
    for job,lr in LR_JOBS:
        create_config(job,lr,'W0',plan)
    reports()
    return plan


def create_config(job,lr,policy,plan):
    path = HERE/'jobs'/job/'config.json'
    config = read(REFERENCE)
    config['train_data_loader']['args'].setdefault('num_workers',0)
    config['optimizer']['args']['lr']=lr
    config['trainer']['early_stop']=10
    config['trainer']['save_dir']=str(HERE/'jobs'/job)
    config['visualizations']={'enabled':False}
    config['protocol_ablation']={'job':job,'weighting':policy,'gamma':2,
        'class_weights':plan['class_weights'][policy],
        'class_weights_sha256':sha(HERE/'class_weights.json')}
    config['sampling_ablation']={'strategy':'baseline','crops_per_tile_per_sampling_epoch':256,
        'updates_per_budget_epoch':2360,'max_optimizer_steps':141600,'reference_crops_per_budget_epoch':75520,
        'output_root':str(HERE/'jobs'/job),'seed':42,'sampling_epochs_per_budget_epoch':1}
    if path.exists() and read(path)!=config:
        raise ValueError(f'Existing job config differs: {job}')
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,config)
    return config


def validate(config):
    from utils.training_protocol import validate_training_config
    if config['trainer']['early_stop']!=10 or config['trainer']['monitor']!='min val_loss':
        raise ValueError('Patience must be 10 and monitor min val_loss')
    return validate_training_config(config)


def train_job(job):
    import train
    import trainer.trainer as trainer_module
    import budget_trainer
    import utils.training_protocol as protocol
    from parse_config import ConfigParser
    from sampling import make_loader
    from protocol_trainer import ProtocolTrainer
    config=read(HERE/'jobs'/job/'config.json')
    validate(config)
    resume=model_dir(job)/'model_last.pth'
    if resume.exists():
        checkpoint=protocol.load_checkpoint(resume)
        protocol.assert_resume_compatible(config,checkpoint['config'])
        if checkpoint['config']['protocol_ablation']!=config['protocol_ablation']:
            raise ValueError('Resume class weights/diagnostics configuration mismatch')
        del checkpoint
    else:
        resume=None
    parsed=ConfigParser(config,resume=resume,run_id='unet_ms_s42')
    original_loader=train.module_data.Landsat8TrainDataLoader
    def loader(*args,**kwargs):
        original=original_loader(*args,**kwargs)
        if kwargs.get('mode','train')=='train':
            return make_loader(original,'baseline',42,parsed.models_dir/'sampling_history.jsonl')
        return original
    train.module_data.Landsat8TrainDataLoader=loader
    train.Trainer=ProtocolTrainer
    budget_trainer.build_reports=lambda _:reports()
    original_tqdm=trainer_module.tqdm
    trainer_module.tqdm=lambda *a,**kw:original_tqdm(*a,**dict(kw,disable=True))
    train.main(parsed)


def reports():
    jobs=[j for j,_ in LR_JOBS]+['weighting-W1']
    columns=['job','status','lr','best_epoch','best_step','val_loss','val_common_unweighted_focal_loss',
             'val_precision_forest','val_recall_forest','val_f1_forest','val_iou_forest','val_mean_iou',
             'val_precision_non_forest','val_recall_non_forest','val_f1_non_forest','val_iou_non_forest',
             'gap_f1_forest','gap_loss','total_steps','runtime_seconds']
    rows=[]; histories={}
    for job in jobs:
        config_path=HERE/'jobs'/job/'config.json'
        if not config_path.exists(): continue
        config=read(config_path); s=summary(job)
        status_path=HERE/'jobs'/job/'status.json'
        status=read(status_path).get('status','pending') if status_path.exists() else 'pending'
        row={'job':job,'status':status,'lr':config['optimizer']['args']['lr']}
        if s:
            best=s['best'];last=s['last']
            row.update(best_epoch=best.get('budget_epoch'),best_step=best.get('total_optimizer_steps'),
                       total_steps=last.get('total_optimizer_steps'),runtime_seconds=s.get('runtime_seconds'))
            row.update({k:best.get(k) for k in columns if k.startswith('val_') or k.startswith('gap_')})
            for k,v in best.items(): row['best_'+k]=v
            for k,v in last.items(): row['last_'+k]=v
        rows.append(row)
        metrics=model_dir(job)/'metrics.jsonl'
        if metrics.exists():
            h=[json.loads(line) for line in metrics.read_text().splitlines() if line]
            histories[job]=list({r['total_optimizer_steps']:r for r in h}.values())
    fields=list(dict.fromkeys(columns+[k for r in rows for k in r]))
    with (HERE/'comparison.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    def fmt(x): return '—' if x is None else f'{x:.6g}' if isinstance(x,float) else str(x)
    lines=['# Vanilla UNet-MS learning-rate and weighting ablations','',
           'Seed 42; fixed dense stride-8 sampling; existing A1; patience 10; maximum 60 epochs. Best checkpoints minimize their own validation focal loss.',
           'LR selection uses validation loss. Weight selection compares Forest F1 at the loss-selected checkpoints; weighted loss values across W0/W1 are not directly comparable. Common unweighted focal loss and per-class contributions are logged. Test results do not enter selection.','',
           '| '+' | '.join(columns)+' |','| '+' | '.join('---' for _ in columns)+' |']
    lines += ['| '+' | '.join(fmt(r.get(k)) for k in columns)+' |' for r in rows]
    for phase in ('lr','weighting'):
        path=HERE/f'{phase}_selection.json'
        if path.exists():lines+=['',f'{phase} selection: `{json.dumps(read(path))}`']
    if (HERE/'lr_selection.json').exists():
        selected=read(HERE/'lr_selection.json')['job']
        comparison=[('W0 (reused '+selected+')',summary(selected)),('W1',summary('weighting-W1'))]
        keys=['val_loss','val_common_unweighted_focal_loss','val_precision_forest','val_recall_forest',
              'val_f1_forest','val_iou_forest','val_mean_iou','val_precision_non_forest',
              'val_recall_non_forest','val_f1_non_forest','val_iou_non_forest']
        lines+=['','## Weighting comparison at minimum-objective-loss checkpoints','',
                '| policy | '+' | '.join(keys)+' |','| --- | '+' | '.join('---' for _ in keys)+' |']
        for label,s in comparison:
            lines.append('| '+label+' | '+' | '.join(fmt((s or {}).get('best',{}).get(k)) for k in keys)+' |')
    lines+=['','W0 reuses the selected LR run with the identical full training configuration. W1 starts fresh from the same seed-42 initialization.',
            'Convergence plots: `curves.png`; class contributions: `loss-contributions.png`. Full checkpoint metrics and last-epoch metrics are in `comparison.csv`.']
    (HERE/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if histories:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,3,figsize=(16,8),constrained_layout=True)
        for ax,key in zip(axes.flat,['loss','common_unweighted_focal_loss','f1_forest','iou_forest','mean_iou','precision_forest']):
            for job,history in histories.items():
                for phase,style in [('train','--'),('val','-')]:
                    ax.plot([r['total_optimizer_steps'] for r in history],[r.get(phase+'_'+key,float('nan')) for r in history],style,marker='.',label=job+' '+phase)
            ax.set_title(key);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=6)
        fig.savefig(HERE/'curves.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
        for ax,(phase,kind) in zip(axes.flat,[(p,k) for p in ('train','val') for k in ('weighted','unweighted')]):
            for job,history in histories.items():
                for cls,style in [('non_forest','--'),('forest','-')]:
                    key=f'{phase}_focal_{kind}_contribution_{cls}'
                    ax.plot([r['total_optimizer_steps'] for r in history],[r.get(key,float('nan')) for r in history],style,label=job+' '+cls)
            ax.set_title(phase+' '+kind+' contributions');ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=6)
        fig.savefig(HERE/'loss-contributions.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
        for ax,key in zip(axes.flat,['precision_forest','recall_forest','precision_non_forest','recall_non_forest']):
            for job,history in histories.items():
                for phase,style in [('train','--'),('val','-')]:
                    ax.plot([r['total_optimizer_steps'] for r in history],[r.get(phase+'_'+key,float('nan')) for r in history],style,label=job+' '+phase)
            ax.set_title(key);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=6)
        fig.savefig(HERE/'precision-recall.png',dpi=150);plt.close(fig)


def run_worker(job,mode='train'):
    folder=HERE/'jobs'/job
    folder.mkdir(parents=True,exist_ok=True)
    status_path=folder/('status.json' if mode=='train' else 'test_status.json')
    if status_path.exists() and read(status_path)['status']=='completed':return
    with (folder/('console.txt' if mode=='train' else 'test-console.txt')).open('a',encoding='utf-8') as console:
        console.write(f'\n=== {mode} {job} ===\n');console.flush()
        child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--'+mode,job],cwd=ROOT,stdout=console,stderr=subprocess.STDOUT)
        atomic_json(status_path,{'status':'running','pid':child.pid,'suite_pid':os.getpid()})
        atomic_json(HERE/'suite_status.json',{'status':'running','pid':os.getpid(),'stage':mode,'job':job})
        reports()
        code=child.wait()
    atomic_json(status_path,{'status':'completed' if code==0 else 'failed','exit_code':code})
    reports()
    if code:
        atomic_json(HERE/'suite_status.json',{'status':'failed','stage':mode,'job':job,'exit_code':code})
        raise RuntimeError(f'{job} {mode} failed; inspect {folder}')


def suite():
    plan=prepare()
    for job,lr in LR_JOBS:
        create_config(job,lr,'W0',plan)
        run_worker(job)
    best_job=min((j for j,_ in LR_JOBS),key=lambda j:(summary(j)['best']['val_loss'],-summary(j)['best']['val_f1_forest']))
    lr=read(HERE/'jobs'/best_job/'config.json')['optimizer']['args']['lr']
    lr_selection={'job':best_job,'lr':lr,'rule':plan['lr_selection'],'test_used':False,
                  'best_validation':summary(best_job)['best']}
    freeze_decision('lr_selection.json',lr_selection)
    w0=HERE/'jobs/weighting-W0';w0.mkdir(exist_ok=True)
    atomic_json(w0/'reuse.json',{'source_job':best_job,'source_config_sha256':sha(HERE/'jobs'/best_job/'config.json'),
                               'reason':'Full training configuration is identical to selected LR W0 condition'})
    atomic_json(w0/'config.json',read(HERE/'jobs'/best_job/'config.json'))
    atomic_json(w0/'summary.json',summary(best_job))
    create_config('weighting-W1',lr,'W1',plan)
    run_worker('weighting-W1')
    ranking=lambda j:(summary(j)['best']['val_f1_forest'],summary(j)['best']['val_mean_iou'],
                      -summary(j)['best']['val_common_unweighted_focal_loss'])
    winner='weighting-W1' if ranking('weighting-W1')>ranking(best_job) else best_job
    policy='W1' if winner=='weighting-W1' else 'W0'
    a,b=summary(best_job)['best'],summary('weighting-W1')['best']
    differences={k:b[k]-a[k] for k in ['val_precision_forest','val_recall_forest','val_f1_forest','val_iou_forest','val_mean_iou',
                                      'val_precision_non_forest','val_recall_non_forest','val_f1_non_forest','val_iou_non_forest',
                                      'val_common_unweighted_focal_loss']}
    freeze_decision('weighting_selection.json',{'job':winner,'weighting':policy,'rule':plan['weight_selection'],
        'test_used':False,'W1_minus_W0_at_loss_selected_checkpoints':differences})
    config=read(HERE/'jobs'/winner/'config.json')
    recipe={'status':'frozen from validation before any new test evaluation','selected_job':winner,
            'selected_config_sha256':sha(HERE/'jobs'/winner/'config.json'),
            'optimizer':config['optimizer'],'lr_scheduler':config['lr_scheduler'],'class_weights':plan['class_weights'][policy],
            'loss':'corrected focal loss on logits','gamma':2,'weighting':policy,'batch_size':32,'dropout':0.6,
            'grad_clip_max_norm':0.5,'seed':42,'patience':10,'max_epochs':60,'sampling':plan['sampling'],
            'augmentation':plan['augmentation'],'precision':'fp32','normalization':config['train_data_loader']['args'],
            'checkpoint_rule':'min val_loss','apply_to':'All UNet-family architectures; set dropout explicitly to 0.6',
            'evidence_limit':'One seed; numerical validation gains are exploratory, not a statistical significance claim'}
    freeze_decision('FINAL_RECIPE.json',recipe)
    atomic_json(HERE/'selected_config.json',config)
    write_recommendation(recipe,lr_selection,differences,best_job)
    reports()
    for job,_ in LR_JOBS:run_worker(job,'evaluate')
    run_worker('weighting-W1','evaluate')
    atomic_json(HERE/'suite_status.json',{'status':'completed','selected_job':winner,'weighting':policy,'lr':lr})
    reports()


def freeze_decision(name,value):
    path=HERE/name
    if path.exists() and read(path)!=value:
        raise ValueError(f'Frozen selection changed: {name}')
    atomic_json(path,value)


def write_recommendation(recipe,lr_selection,differences,w0_job):
    lr=recipe['optimizer']['args']['lr']
    policy=recipe['weighting']
    ratio=recipe['class_weights'][1]/recipe['class_weights'][0]
    baseline=summary('lr-3e-4')['best']
    selected=summary(w0_job)['best']
    lines=['# Recommended global UNet-family training recipe','',
           f'Recommend **LR {lr:g}, {policy} focal weighting** (forest/non-forest weight ratio {ratio:.6f}). This choice was frozen from validation before the suite evaluated any test data.','',
           f'The selected LR checkpoint has validation loss {selected["val_loss"]:.6f} and Forest F1 {selected["val_f1_forest"]:.6f}. Relative to LR 3e-4, the changes are {selected["val_loss"]-baseline["val_loss"]:+.6f} loss and {selected["val_f1_forest"]-baseline["val_f1_forest"]:+.6f} Forest F1. The later/earlier checkpoint epoch does not determine selection.','',
           'W1 minus W0 at their minimum-objective-loss checkpoints:','',
           '| Validation metric | Change |','| --- | ---: |']
    for k,v in differences.items():lines.append(f'| {k} | {v:+.6f} |')
    lines+=['',
            'Weight selection prioritizes Forest F1 at each loss-selected checkpoint, then mIoU and common unweighted focal loss. Weighted objective loss across W0/W1 is not used as a comparable scale. The table exposes forest and non-forest precision/recall trade-offs.','',
            '| Setting | Global recipe |','| --- | --- |',
            f'| AdamW initial LR | {lr:g} |','| Weight decay | 1e-4 |',
            '| Scheduler | CosineAnnealingLR, T_max=60, eta_min=1e-6, once per epoch |',
            f'| Corrected focal loss | gamma=2, class weights {recipe["class_weights"]} |',
            '| Batch size / dropout / gradient clip | 32 / 0.6 / 0.5 |',
            '| Sampling | Fixed dense stride 8, 256 crops per source tile |',
            '| Augmentation | Existing A1 paired geometric flips |',
            '| Precision / seed | FP32 / 42 |',
            '| Patience / maximum epochs | 10 / 60 |',
            '| Checkpoint rule | Minimum validation focal loss |',
            '| Data preprocessing | Frozen split, fitted v3 normalization, input clip 10, unknown labels ignored |','',
            'Apply this same recipe to all UNet-family architectures, including explicit dropout 0.6. This suite does not launch the architecture matrix or edit its configs.','',
            'One seed supports an exploratory protocol choice. Small numerical margins do not establish statistical significance. Full validation tables, convergence curves, and per-class loss contributions are in SUMMARY.md and comparison.csv. FINAL_RECIPE.json is the frozen machine-readable recipe; TEST_RESULTS.md reports subsequent descriptive tests.']
    (HERE/'FINAL_PROTOCOL.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def evaluate_job(job):
    if not (HERE/'FINAL_RECIPE.json').exists():raise ValueError('Freeze validation decisions before testing')
    from protocol_evaluation import evaluate_job as evaluate
    evaluate(job)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--report-only',action='store_true')
    parser.add_argument('--train')
    parser.add_argument('--evaluate')
    args=parser.parse_args()
    os.chdir(ROOT)
    if args.train:train_job(args.train)
    elif args.evaluate:evaluate_job(args.evaluate)
    elif args.prepare_only:prepare()
    elif args.report_only:reports()
    else:suite()
