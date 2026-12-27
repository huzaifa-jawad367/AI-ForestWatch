"""Collect AI-ForestWatch run evidence from the archived reports and saved artifacts."""
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
B = Path('Ablations/Sampling-Strategy')
L = B/'experiment-B-larger-dataset-leakfree'
W = B/'experiment-B-larger-dataset'
S = L/'segformer-optimization-10h'
U = Path('analysis/unified_failure_audit/20261018T204448Z')
DOCS = {int(p.name.split('-')[0]):p for p in Path('Docs').glob('[0-9]*-*.md')}
documents = {p:p.read_text(encoding='utf-8-sig') for p in sorted(Path('Docs').rglob('*'))
             if p.is_file() and (p.suffix=='.md' or 'report-sources' in p.parts and p.suffix=='.txt')}
original_hashes = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in documents}
supplemental_docs = {p:p.read_text(encoding='utf-8-sig') for p in Path('saved').rglob('*.md')}

# A phase here denotes a distinct documented work package. Cross-cutting reports
# are indexed independently from the run count.
PHASES = [
('History and scope',[1,53],None),
('Original memorization baseline',[2],'Quantify the observed train/validation divergence.'),
('Initial dense/random sampling suite',[3,4],'Test whether dense overlap drives memorization at matched update/exposure budgets.'),
('Random crop count comparison',[5],'Compare fresh Random-32, Random-16 and Random-8 under matched budget intervals.'),
('Dense baseline patience 20',[6],'Obtain a dense reference with lower stopping patience.'),
('Sampling checkpoint re-evaluation',[7],None),
('Learning rate screen',[8,9,11],'Test whether a lower learning rate improves validation generalization.'),
('Focal weighting and recipe freeze',[8,9,10,11],'Test square-root inverse-frequency weighting and document the Forest precision/recall trade-off.'),
('Small MS architecture matrix',[12,13,14],'Compare MFF, encoder SE and MFF+SE under the frozen small-data recipe.'),
('Small MS precision/recall diagnostics',[15,16],None),
('Experiment A early checkpoint timing',[17,18],'Check whether once-per-budget-epoch validation misses a better checkpoint.'),
('Experiment B superseded split',[19,20],'Compare architectures on the larger collection.'),
('Experiment B corrected split',[21,22],'Compare architectures on the specified leakfree source split.'),
('Evaluation-mode and checkpoint controls',[22,23,24],None),
('Dropout follow-up',[25],'Test reduced dropout as a single change in MFF+SE.'),
('Regional imagery and provenance audit',[26,27,28],None),
('Tiny fixed-tile fitting',[29],'Check whether Vanilla and stock MFF+SE can fit selected training tiles with regularization disabled.'),
('Larger validation PR analysis',[30],None),
('Compact MFF placement control',[31,34],'Match encoder-only SE while retaining compact fused skips.'),
('Full-width factorial',[31,34],'Restore native skip widths and separate MFF from encoder SE.'),
('Residual MFF',[31,34],'Preserve original skips through initially zero-scaled residual fusion.'),
('Identity SE',[31,34],'Preserve initial feature amplitudes while learning residual fusion.'),
('D4 augmentation pilots',[31,34],'Test paired rotations with a matched Vanilla control.'),
('Spectral augmentation pilots',[31,34],'Test mild raw reflectance perturbations with derived indices recomputed.'),
('Improvement bundle test and conclusion',[32,33,34],None),
('RGB UNet-family reproduction',[35,36],'Compare channel modalities under the documented training recipes.'),
('SegFormer B3 extension',[35,36],'Compare pretrained MiT-B3 across RGB and MS inputs.'),
('Unified audit inventory and provenance',[37,38,39,40,41],None),
('Unified cross-model failure audit',[42],None),
('Training pipeline audit',[43],None),
('Paired full 60 epochs',[44,45],'Control input order and compatible initialization while comparing Vanilla with full-width MFF and encoder SE.'),
('Paired factorial continuation',[46,47],'Separate MFF and SE effects after the deeper route sensitivity audit.'),
('SegFormer legacy references',[48,50],'Establish reference recipes and identify artifacts available for comparison.'),
('SegFormer RGB optimizer search',[48,49,50],'Test parameter-group decay and encoder/decoder learning rates.'),
('SegFormer MS transfer search',[48,49,50],'Test whether transfer of the RGB optimizer and projection initialization improves MS validation.'),
('SegFormer objective and normalization refinements',[48,50],'Screen single changes around the validation-selected RGB parent.'),
('SegFormer full-budget confirmation',[48,49,50],'Continue qualifying screens on their own optimizer and sampler state.'),
('SegFormer frozen test comparison',[51],None),
('Validation accuracy checkpoint audit',[52],None),
('Latest eight-model paired RGB/MS retraining',[54,55],'Retrain updated RGB/MS bases on the same data stream and retain both validation checkpoint policies.'),
('Eight-model regional oracle diagnostics',[56],None),
('Technical data flow and patch-size notes',[],None),
('Supplemental saved legacy architecture attempts',[] ,None),
('Supplemental saved large-data attempts',[],None),
('Supplemental saved normalization and corrected protocol attempts',[],None),
('Supplemental saved precision benchmark attempts',[],None),
]
def phase(number): return f'P{number:02}'
def j(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}
def c(path):
    if not path.is_file(): return []
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def locate(path):
    path = Path(str(path).replace('\\','/'))
    if path.is_absolute():
        try:return path.relative_to(ROOT)
        except ValueError:return path
    return path

def classify(path, run):
    x=path.as_posix()
    if 'startup-attempt' in x:return 31
    if path.is_relative_to(B/'runs'):return 3
    if 'baseline-p20' in x:return 5
    if 'max-sampling-p50' in x:return 4
    if 'protocol-lr-weighting-p10' in x:return 8 if run.startswith('weighting') else 7
    if 'architecture-ms-final' in x:return 9
    if 'experiment-A-early-step' in x:return 11
    if path.is_relative_to(W):return 12
    if 'paired-depth' in x:return 32 if 'adaptive-followups' in x else 31
    if 'fusion-retrain' in x:return 40
    if 'segformer-optimization' in x:return 35 if run.startswith('ms-') else 36 if run.startswith('refine-') else 34
    if 'rgb-segformer' in x:return 27 if run.startswith('segformer') else 26
    if 'dropout02' in x:return 15
    if 'architecture-improvement' in x:
        return (17 if 'tiny-fit' in x else 19 if run.startswith('compact') else 20 if run.startswith('full') else
                23 if '-d4-' in run else 24 if '-spectral-' in run else 22 if 'identityse' in run else 21)
    if path.is_relative_to(L/'jobs'):return 13
    if run=='unet_ms_s42_complete_2':return 2
    if 'CustomSegformer' in x and 'experiments_3seeds/models' in x:return 33
    if 'precision_benchmarks' in x:return 46
    if 'experiments_big_dataset' in x:return 44
    if 'corrected_protocol' in x or 'normalization_benchmarks' in x:return 45
    return 43

def protocol(config, group):
    a=config.get('train_data_loader',{}).get('args',{})
    h=a.get('split_manifest_sha256','')
    if group==17:return 'Eight training-only source tiles', 'tiny_fit_train_only', 'four quadrants per training tile'
    if group==28:return '', 'historical_exposure_unknown', 'multiple; see evaluation records'
    if h.startswith('3d38ae25'):return 'Forest-Dataset 1,162', 'large_leakfree_929_116_117', 'unique pixels; four nonoverlapping quadrants'
    if h.startswith('0576c10d'):return 'Forest-Dataset 1,162', 'large_superseded_929_116_117', 'unique pixels; four nonoverlapping quadrants'
    if h.startswith('a3e3f43b'):return 'Original 369-source collection', 'small_frozen_295_37_37', 'unique pixels; four nonoverlapping quadrants' if group==11 else 'dense stride-8 crop pooling; supplementary protocols tagged separately'
    return a.get('data_dir',''), 'unverified_manifest_or_legacy_split', 'unverified; see config and log'

runs={}
config_files = sorted(set(B.rglob('config.json')) | set(Path('saved').rglob('config.json')))
unrepresented = []
for p in config_files:
    if 'resume_backups' in p.parts or 'source_snapshot' in p.parts:
        unrepresented.append((p,'backup or source snapshot'));continue
    if 'models' in p.parts:
        folder = p.parent
        idx=p.parts.index('models')
        job=Path(*p.parts[:idx])
        if job.name=='artifacts':job=job.parent
        if not p.is_relative_to(B):job=folder
        # A model folder distinguishes separate attempts even if it shares a job root.
        key=folder
    else:
        unrepresented.append((p,'launcher config; reconciled below'));continue
    run=job.name if job.is_relative_to(B) and job.name not in {'startup-attempt-1','artifacts'} else folder.name
    runs[key]=dict(folder=folder,job=job,config_path=p,run=run,group=classify(folder,run))

for p,reason in unrepresented:
    if reason!='launcher config; reconciled below' or not p.is_relative_to(B):continue
    job=p.parent
    if job.name=='weighting-W0' or any(r['job']==job for r in runs.values()):continue
    run=job.name
    runs[job]=dict(folder=job,job=job,config_path=p,run=run,group=classify(job,run))

tiny=L/'architecture-improvement/tiny-fit'
for item in j(tiny/'summary.json'):
    name=item['model'];key=tiny/name
    runs[key]=dict(folder=key,job=key,config_path=None,run=name,group=17,tiny=item)

model69=Path('Data/models/model_69_topologyENC_4_DEC_4_lr1e-06_bands18.pt')
runs[model69]=dict(folder=model69,job=model69,config_path=None,run='historical-model69',group=28,legacy=True)

def planned(path, name, source, **metadata):
    if any(r['job']==path for r in runs.values()):return
    runs[path]=dict(folder=path,job=path,config_path=metadata.pop('config_path',None),run=name,
                    group=classify(path,name),planned=source,metadata=metadata)

for base in (W,L,L/'rgb-segformer'):
    source=base/('plan.json' if base.name=='rgb-segformer' else 'queued_jobs.json')
    for entry in j(source).get('jobs',[]):
        name=entry['run_id'];raw=locate(entry.get('config',''))
        cfg=raw if raw.is_file() else base/'configs'/f'{name}.json'
        planned(base/'jobs'/name,name,source,config_path=cfg if cfg.is_file() else None,**entry)
for base in (B,B/'baseline-p20',B/'max-sampling-p50'):
    for name in j(base/'plan.json').get('strategies',{}):
        if base.name=='baseline-p20' and name!='baseline' or base.name=='max-sampling-p50' and name=='baseline':continue
        p=base/'configs'/f'{name}.json'
        planned(base/'runs'/name,name,base/'plan.json',config_path=p if p.is_file() else None)
base=L/'paired-depth-s42-60epochs'
for name in j(base/'adaptive_decision.json').get('followup_jobs',[]):
    planned(base/'adaptive-followups/jobs'/name,name,base/'adaptive_decision.json',seed=42)
for name in ['refine-d4','refine-equal-weights','refine-warmup1pct']:
    planned(S/'jobs'/name,name,DOCS[48],seed=42,architecture='SegFormer B3',modality='RGB')
benchmark_entries=defaultdict(list)
for source in Path('saved/precision_benchmarks/campaigns').glob('*/manifest.json'):
    manifest=j(source)
    for entry in manifest.get('runs',[manifest.get('run',{})]):
        if not entry:continue
        path=locate(entry.get('run_dir',''))
        name=entry.get('run_id',path.name)
        if path==Path('.'):
            matches=[key for key,item in runs.items() if item['run']==name and key.is_relative_to(source.parent)]
            if not matches:continue
            path=matches[0]
        benchmark_entries[path].append((source,entry))
        if entry.get('state')=='todo' and path not in runs:
            cfg=locate(entry.get('config',''))
            planned(path,name,source,config_path=cfg if cfg.is_file() else None,**entry)

# Explicit joins for common evaluation tables. Preserve the original field names,
# exact values, policy and population rather than harmonizing incompatible scores.
evaluation_index=defaultdict(list)
def add_eval(run,group,path,row,split,geometry,population,policy=''):
    evaluation_index[(group,run)].append(dict(source=path.as_posix(), split=split,geometry=geometry,
        population=population,policy=policy,metrics=row))

tables=[
 (B/'experiment-A-early-step/held-out-test/test_results.csv',[11],'small test (37)','unique quadrants','test'),
 (L/'final-test/experiment_B_final_test_results.csv',[13],'large leakfree test (117)','unique quadrants','test'),
 (L/'diagnostics/checkpoint_policy_validation.csv',[13,15],'large leakfree validation (116)','unique quadrants','val'),
 (L/'diagnostics/train_eval.csv',[13,15],'large leakfree training sources','unique quadrants','train'),
 (L/'architecture-improvement/test-report/metrics.csv',[13,19,20,21,22,23,24],'large leakfree test (117)','unique quadrants','test'),
 (S/'test-comparison/test_metrics.csv',[34,35,36],'large leakfree test (117)','unique quadrants','test'),
]
for path,groups,pop,geometry,split in tables:
    for row in c(path):
        name=row.get('run_id') or row.get('model_id') or row.get('job')
        for group in groups:
            add_eval(name,group,path,row,row.get('split',split),geometry,pop,
                     row.get('policy',row.get('checkpoint_policy',row.get('selection_criterion',''))))
compare=B/'max-sampling-p50/test-comparison'
for prefix,run,group in [('original-stride-8','unet_ms_s42_complete_2',2),('random-16','random-16',4),('historical-model69','historical-model69',28)]:
    for p in sorted(compare.glob('*.json')):
        name=p.stem
        if prefix not in name:continue
        small=name in {prefix,'historical-model69-small'}
        add_eval(run,group,p,j(p),'test','unique quadrants' if name.startswith('nonoverlap') else 'dense stride-8 crop pooling',
                 'small test (37)' if small else 'large leakfree test (117)','see original record')
# The protocol ablation report contains a column for each exact training job.
for heading,block in re.findall(r'^###? (small-stride8|117-tiles-stride8|117-tiles-nonoverlap)\s*\n(.*?)(?=^#|\Z)',documents[DOCS[11]],re.M|re.S):
    lines=[line.strip('|').split('|') for line in block.splitlines() if line.startswith('|')]
    if len(lines)<3:continue
    for i,job in enumerate(lines[0][1:],1):
        name=job.strip()
        add_eval(name,8 if name=='weighting-W1' else 7,DOCS[11],
            {row[0].strip():row[i].strip() for row in lines[2:] if len(row)>i},'test',
            'unique quadrants' if 'nonoverlap' in heading else 'dense stride-8 crop pooling',heading)
# Historical audit metrics belong to the physical checkpoint in the inventory.
audit_ids={}
for r in c(U/'inventory.csv'):
    if not r['checkpoint_relative'] and r['historical'].lower()!='true':
        matches=[key for key,item in runs.items() if item['run']==r['model_id'] and item['group'] in (26,27)]
        if len(matches)==1:audit_ids[r['model_id']]=matches[0]
        continue
    p=locate(r['checkpoint_relative'])
    if 'checkpoints' in p.parts:p=p.parent.parent
    else:p=p.parent
    if p in runs:audit_ids[r['model_id']]=p
    elif r['historical'].lower()=='true':audit_ids[r['model_id']]=model69
audit_eval=defaultdict(list)
for file,pop,geom in [
 ('global_metrics.csv','large leakfree validation (116)','unique quadrants'),
 ('small_test_all_checkpoints.csv','small test (37); exposure caveats apply','unique quadrants'),
 ('small_test_stride8_all_checkpoints.csv','small test (37); exposure caveats apply','dense stride-8 crop pooling')]:
    for row in c(U/file):
        if (p:=audit_ids.get(row.get('model_id'))):
            audit_eval[p].append(dict(source=(U/file).as_posix(),population=pop,geometry=geom,
                split='val' if file.startswith('global') else 'test',metrics=row))

def number(value):
    try:
        x=float(value)
        return x if math.isfinite(x) else None
    except (ValueError,TypeError):return None
def select(rows, key, highest=False):
    valid=[row for row in rows if number(row.get(key)) is not None]
    return (max if highest else min)(valid,key=lambda row:float(row[key])) if valid else {}

def logs(path):
    if not path.is_file():return '',[]
    text=path.read_text(encoding='utf-8-sig',errors='replace')
    parts=re.split(r'(?m)^Epoch (\d+) Summary\s*$',text)
    rows=[]
    for epoch,block in zip(parts[1::2],parts[2::2]):
        row={'epoch':int(epoch)}
        for k,v in re.findall(r'^\s+([a-zA-Z0-9_]+)\s*:\s*([-+0-9.eE]+)\s*$',block,re.M):
            if number(v) is not None:row[k]=float(v)
        if 'val_loss' in row:rows.append(row)
    return text,rows

def get_artifacts(record):
    folder=record['folder'];job=record['job']
    summary_path=next((folder/x for x in ('training_summary.json','summary.json') if (folder/x).is_file()),None)
    summary=j(summary_path) if summary_path else {}
    log=folder/'training_log.txt';text,hist=logs(log)
    validation=folder/'validation_metrics.csv'; val=c(validation)
    status_path=job/'status.json';state=j(status_path)
    direct=[]
    for p in [folder/'final_test_metrics.json',job/'metrics.csv',job/'eval_mode_results.csv',
              job/'checkpoint_policies.csv',job/'result.json',job/'evaluation/metrics.csv',
              L/'fusion-retrain-s42-latest-20261107/evaluation'/record['run']/'metrics.csv' if record['group']==40 and 'smokes' not in folder.parts else folder/'__none__']:
        if p.is_file():
            value=c(p) if p.suffix=='.csv' else j(p)
            if isinstance(value,list):
                for item in value:
                    direct.append(dict(source=p.as_posix(),split=item.get('split',''),
                        policy=item.get('policy',''),geometry='unique quadrants' if record['group'] in (13,15,19,20,21,22,23,24,26,27,40) else 'see source',
                        metrics=item))
            else:
                direct.append(dict(source=p.as_posix(),split='test' if p.name=='final_test_metrics.json' else '',
                    geometry='see source and run protocol',metrics=value))
    return (summary_path,summary,log,text,hist,validation,val,status_path,state,direct)

def context(group,run):
    name, ids, objective=PHASES[group-1]
    ids=ids or [1]
    # Retain documented phase conclusions verbatim as attributed excerpts.
    p=DOCS[ids[-1]];s=documents[p]
    m=re.search(r'(?m)^## Conclusion and influence on the next experiment\s*\n(.*?)(?=^## |\Z)',s,re.S)
    excerpt=m[1].strip() if m else ''
    if group>=43:excerpt=''
    if group in (19,20,21,22,23,24):
        for line in documents[DOCS[31]].splitlines():
            if f'Run {run.removesuffix("-s42")} seed' in line:objective=line.split(': Run ',1)[-1].split(': ',1)[-1]
    if group in (34,35,36):
        for line in documents[DOCS[48]].splitlines():
            if f'`{run}`:' in line:objective=line.split(f'`{run}`:',1)[-1].strip()
    return ids,objective,excerpt
def link(path):
    return f'[{path.name}](../../{path.as_posix()})'

rows=[]
gaps=[]
for key,r in sorted(runs.items(),key=lambda item:(item[1]['group'], item[0].as_posix())):
    group=r['group'];run=r['run'];folder=r['folder'];job=r['job'];cfgpath=r['config_path']
    cfg=j(cfgpath) if cfgpath else {}
    args=cfg.get('train_data_loader',{}).get('args',{})
    trainer=cfg.get('trainer',{});opt=cfg.get('optimizer',{});arch=cfg.get('arch',{})
    loss=cfg.get('protocol_ablation',{});sampling=cfg.get('sampling_ablation',{})
    sp,summary,log,text,hist,vp,val,st,st_data,direct=get_artifacts(r)
    docs,objective,conclusion=context(group,run)
    doc_path=DOCS[docs[-1]]
    if group in (43,44,45,46):
        if group==43:original=Path('saved/experiments_3seeds/README.md')
        elif group==44:original=Path('saved/experiments_big_dataset/README.md')
        elif group==46:
            campaign=Path(*folder.parts[:4])
            original=campaign/'RESULTS.md'
        else:original=Path('saved/corrected_protocol/evaluations/masked_fp32_seed042_20260920_083739_new_eval.md') if 'masked_fp32_seed042_20260920' in run else None
        doc_path=original if original and original.is_file() else log if log.is_file() else cfgpath
    if group==33:doc_path=DOCS[50]
    if r.get('legacy'):doc_path=DOCS[38]
    eid='AFW-'+hashlib.sha256(key.as_posix().encode()).hexdigest()[:16]
    status=summary.get('status') or st_data.get('status') or st_data.get('stage') or ''
    kind='diagnostic_attempt' if any('smoke' in v or 'preflight' in v or 'startup-attempt' in v for v in folder.parts) or group==17 else 'training_run'
    best=summary.get('best_checkpoints',{})
    last=val[-1] if val else hist[-1] if hist else {}
    logged_epochs=len(hist)
    total=summary.get('total_optimizer_steps',summary.get('last',{}).get('total_optimizer_steps'))
    total=total if total is not None else last.get('global_step',st_data.get('last_complete_optimizer_step'))
    epochs=summary.get('budget_epoch') or summary.get('last',{}).get('budget_epoch') or last.get('budget_epoch') or last.get('epoch')
    if total is None and hist and all('optimizer_steps' in x for x in hist):
        total=sum(x['optimizer_steps'] for x in hist)
    evidence='training_summary' if sp else 'validation_log' if val or hist else 'checkpoint_only' if folder.is_dir() and any(folder.glob('*.pth')) else 'startup_log' if text.strip() else 'configuration_only'
    if 'planned' in r or evidence=='configuration_only':
        kind='planned_or_config_only'
        status='no_execution_evidence'
    if not status:
        status='validation_logged_completion_unverified' if val or hist else 'startup_outcome_unverified'
    if 'running'==status:status='last_record_running_current_outcome_unverified'
    if group==4 and run=='random-8':status='interrupted'
    if group==3 and run=='baseline':status='interrupted'
    if group==32 and run=='se-only-s42' and kind=='training_run':status='paused_at_epoch_16'
    if group==26 and run=='unet-rgb-s123' and kind=='training_run':status='interrupted_for_audit'
    if 'startup-attempt' in folder.parts or 'failed1' in run:status='startup_failed'
    if group==46 and kind=='training_run':
        if run.startswith('bigdata_full60_fp16'):status='numerical_integrity_failure; interrupted'
        elif run in ('full60_fp16_seed123_20260828','bigdata_full60_bf16_seed123_20260828','pilot5_fp32_seed123'):
            status='interrupted'
        elif run.startswith('short2_'):status='completed'
    if group==12 and kind!='planned_or_config_only':
        status='superseded_wrong_split; '+status
        if run=='unet-se-ms-s42':status='superseded_wrong_split; interrupted'
    if group==2 and len(hist)==60:status='60_epochs_logged'
    if group==34 and run=='rgb-reference' and kind=='training_run':status='60_epochs_logged; final_scheduler_assertion_failed'
    if group==35 and run=='ms-rgb-preserve' and kind=='training_run':status='20_epoch_screen_completed; promotion_not_run'
    if group==17:status='completed';evidence='tiny_fit_summary';total=r['tiny']['steps']
    if r.get('legacy'):kind='historical_checkpoint_only';status='training_provenance_unknown';evidence='weights_only'
    dataset,split,geometry=protocol(cfg,group)
    evals=direct+audit_eval[key]
    if kind not in ('diagnostic_attempt','planned_or_config_only'):evals+=evaluation_index[(group,run)]
    if group in (7,8):
        for label in ('small-stride8','117-tiles-stride8','117-tiles-nonoverlap'):
            for path in job.glob(f'**/{label}.json'):
                evals.append(dict(source=path.as_posix(),split='test',population=label,
                    geometry='unique quadrants' if 'nonoverlap' in label else 'dense stride-8 crop pooling',metrics=j(path)))
    for item in evals:
        if item.get('population','').startswith('small test') and split=='large_leakfree_929_116_117':
            item['validity']='known cross-collection leakage (7 of 37 old test source contents in large train)'
        elif r.get('legacy'):item['validity']='historical training exposure unknown'
    if val:
        for label,metric,highest in [('observed_min_loss','val_loss',False),('observed_max_accuracy','accuracy',True),('observed_max_forest_iou','iou_forest',True),('observed_max_miou','mean_iou',True)]:
            entry=select(val,metric,highest)
            if entry:evals.append(dict(source=vp.as_posix(),split='val',geometry=geometry,policy=label,metrics=entry))
    elif hist:
        entry=select(hist,'val_loss')
        if entry:evals.append(dict(source=log.as_posix(),split='val',geometry=geometry,policy='observed_min_loss',metrics=entry))
    if summary.get('best'):
        evals.append(dict(source=sp.as_posix(),split='val',geometry=geometry,policy='saved_best',metrics=summary['best']))
    if group==17:
        arch={'type':'Vanilla UNet' if run=='vanilla' else 'stock UNet MFF+SE'}
        trainer={'dropout':0,'grad_clip_max_norm':.5,'precision':'fp32','max_optimizer_steps':1500}
        opt={'type':'AdamW','args':{'lr':.0003,'weight_decay':0}}
        loss={'weighting':'W1'}
        sampling={'strategy':'32 fixed nonoverlapping crops from eight train sources'}
        evals.append(dict(source=(tiny/'summary.json').as_posix(),split='train',geometry=geometry,metrics=r['tiny']))
    if r.get('legacy'):
        arch={'type':'UNet','args':{'topology':'ENC_4_DEC_4','input_channels':18}}
    architecture_details=arch.get('args',{})
    recipe=cfg.get('latest_retrain',{}).get('spec',cfg.get('segformer_tuning',{}).get('spec',{}))
    if recipe:
        architecture_details={**architecture_details,'recorded_recipe':recipe}
    preprocess={k:args[k] for k in ('bands','model_input_size','stride','normalization_path','normalization_sha256','input_clip','one_hot') if k in args}
    preprocess.update({k:trainer[k] for k in ('mask_unknown_labels','unknown_label','ignore_index') if k in trainer})
    if r.get('legacy'):preprocess={'inference_only':'18 raw bands/indices; no fitted normalization'}
    if recipe.get('input_norm')=='imagenet':preprocess['normalization_override']='ImageNet RGB mean/std'
    hypothesis=''
    doc_context=objective or ''
    if group in (3,4,7,8,11,15,17,19,20,21,22,23,24,31,32,34,35,36,37,40):hypothesis=doc_context
    metadata=r.get('metadata',{})
    source_paths=[p for p in [cfgpath,sp,log if log.is_file() else None,vp if val else None,st if st.is_file() else None,r.get('planned')] if p]
    if group==17:source_paths.extend([tiny/'summary.json',tiny.parent/'tiny_sources.json'])
    if r.get('legacy'):source_paths.append(model69)
    missing=[]
    if not cfg and group!=17:missing.append('resolved training configuration')
    if not hypothesis:missing.append('explicit run-level hypothesis')
    if not (val or hist or summary.get('best')) and group!=17:missing.append('per-run validation trajectory')
    if not evals:missing.append('quantitative run metrics')
    if split in ('unverified_manifest_or_legacy_split','historical_exposure_unknown'):missing.append('verified training split identity or exposure')
    if kind=='planned_or_config_only':missing.append('execution evidence')
    else:
        if total is None:missing.append('committed optimizer-update count')
        if ('unverified' in status or 'unknown' in status):missing.append('terminal execution status')
        def has_test(e):
            return (e.get('split')=='test' or 'test' in Path(e['source']).name or
                    isinstance(e.get('metrics'),list) and any(v.get('split')=='test' for v in e['metrics'] if isinstance(v,dict)))
        if not any(has_test(e) for e in evals):missing.append('test metrics or intentionally omitted test')
    if not loss and cfg:missing.append('explicit focal gamma/class weighting')
    scope='Source report treatment: '
    notes=[]
    if kind=='diagnostic_attempt':notes.append('Diagnostic execution; exclude from full-training comparisons.')
    if group==7 and run=='lr-3e-4':notes.append('Reused as W0 in the weighting phase.')
    if group==27 and kind=='training_run' and run.startswith('segformer'):
        notes.append('Reused in subsequent SegFormer historical inventory; no new run there.')
    if group==34 and run=='rgb-reference':notes.append('20-epoch screen resumed to 60 in the same run.')
    if group==35 and run=='ms-rgb-preserve':notes.append('Failed initial projection lookup before training; corrected retry completed 20 epochs in this job.')
    if group in (19,20,21,22,23,24):notes.append('Exploratory seed-42 trial; see the run-specific iteration record and summary.')
    if group==17:notes.append('In-sample fit diagnostic on eight chosen training tiles.')
    if group==12:notes.append('Excluded by the original wrong-split notice.')
    if group==2:notes.append('Training metrics improve while validation loss worsens over the documented trajectory.')
    if group in (2,3,4,5,7,8,9,11,12,13,15,19,20,21,22,23,24,26,27,31,32,34,35,36,40) and not r.get('legacy'):
        if not recipe and group not in (19,20,21,22,23,24):augmentation_default='A1 paired flips (phase protocol)'
        else:augmentation_default=''
    else:augmentation_default=''
    for doc_id in docs:
        report=documents[DOCS[doc_id]]
        for line in report.splitlines():
            if line.startswith('- ') and f'Observed {run}:' in line:
                notes.append(line.split(f'Observed {run}:',1)[1].strip())
    if group==46:
        sources = benchmark_entries.get(key,[])
        source_paths.extend(path for path,_ in sources)
        if sources:notes.append('Manifest states: '+', '.join(str(state.get('state','')) for _,state in sources))
        if run.startswith('bigdata_full60_fp16'):
            notes.append('Campaign report records nonfinite train and validation loss in epochs 2–14 and interruption in epoch 15.')
        if run=='bigdata_full60_bf16_seed123_20260828':
            notes.append('Campaign report records external interruption at epoch 1 batch 5,904 with no checkpoint.')
    if r.get('legacy'):notes.append('Reported as historical evaluation only. Filename does not establish training epoch or LR.')
    seed=cfg.get('seed',metadata.get('seed',42 if group==17 else ''))
    values=dict(experiment_id=eid,phase_id=phase(group),phase=PHASES[group-1][0],run_name=run,record_type=kind,status=status,
        execution_evidence=evidence,run_directory=key.as_posix(),original_document=doc_path.as_posix(),
        related_documents=[DOCS[i].as_posix() for i in docs],evidence_files=[p.as_posix() for p in source_paths],
        config_file=cfgpath.as_posix() if cfgpath else '',seed=seed,
        original_hypothesis_or_question=hypothesis,motivation=doc_context,architecture=arch.get('type',metadata.get('architecture','')),
        architecture_args=architecture_details,dataset_version=dataset,training_split_protocol=split,
        data_root=args.get('data_dir',''),split_path=args.get('data_split_lists_path',''),split_manifest_sha256=args.get('split_manifest_sha256',''),
        preprocessing=preprocess,sampling=sampling,augmentation=(recipe.get('augmentation') or cfg.get('architecture_improvement',{}).get('spec',{}).get('augmentation') or ('none' if group==17 else augmentation_default)),
        validation_geometry=geometry,trainer_config=trainer,optimizer=opt,scheduler=cfg.get('lr_scheduler',{}),
        batch_size=args.get('batch_size',32 if group==17 else ''),learning_rate=opt.get('args',{}).get('lr',''),
        loss=cfg.get('loss','W1 focal' if group==17 else ''),loss_config=loss,configured_metrics=cfg.get('metrics',[]),
        epochs_observed=epochs if epochs is not None else '',optimizer_updates_observed=total if total is not None else '',
        runtime_seconds=summary.get('runtime_seconds',r.get('tiny',{}).get('runtime_seconds','')),
        checkpoint_selection=best,quantitative_results=evals,
        qualitative_observations=' '.join(notes),documented_phase_conclusion=conclusion,missing_information=missing)
    rows.append(values)
    if missing:gaps.append((eid,run,missing))

def write_csv(path,entries):
    def clean(value):
        if isinstance(value,float) and not math.isfinite(value):return None
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,list):return [clean(v) for v in value]
        return value
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(entries[0]))
        writer.writeheader()
        for row in entries:
            writer.writerow({k:json.dumps(clean(v),ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})

def main():
    write_csv(OUT/'experiment_registry.csv',rows)
    by_phase=defaultdict(list)
    for row in rows:by_phase[row['phase_id']].append(row)
    kinds=Counter(row['record_type'] for row in rows)
    audit_checkpoint_missing=sorted(set(r['model_id'] for r in c(U/'inventory.csv'))-set(audit_ids))
    active_docs=[p for p in documents if p.suffix=='.md']
    archives=[p for p in documents if p.suffix=='.txt']
    started=[row for row in rows if row['record_type'] in ('training_run','diagnostic_attempt')]
    assert len({row['experiment_id'] for row in rows})==len(rows)
    assert all(Path(row['original_document']).is_file() for row in rows)
    assert set(DOCS)==set(i for _,ids,_ in PHASES for i in ids)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==digest for p,digest in original_hashes.items())
    assert all(path.parent in runs for path in config_files if 'models' in path.parts and 'resume_backups' not in path.parts and 'source_snapshot' not in path.parts)
    assert not audit_checkpoint_missing,audit_checkpoint_missing
    covered=sum(bool(row['quantitative_results']) for row in rows)
    lines=['# Phase 1 Historical experiment registry','',
        '## Scope and counts','',
        'The requested documentation archive is `Docs/`. The collection read the numbered chapters, technical notes and preserved source reports. Supporting logs, configurations, plans and prior evaluation artifacts were reconciled at run level. A phase is a distinct work package, including evaluation and audit packages. Chapter count and training run count measure different things.','',
        '| Audit item | Count |','| --- | ---: |',
        f'| Numbered chapters | {len(DOCS)} |',f'| Other Markdown files in Docs | {len(active_docs)-len(DOCS)} |',
        f'| Archived original report texts | {len(archives)} |',f'| Total files read in Docs | {len(documents)} |',
        f'| Supplemental saved Markdown files | {len(supplemental_docs)} |',
        f'| Documented work packages | {len(PHASES)} |',
        f"| Work packages with recorded training or diagnostic attempts | {len({row['phase_id'] for row in started})} |",
        f"| Main training run records with saved execution evidence | {kinds['training_run']} |",
        f"| Diagnostic attempts with saved execution evidence | {kinds['diagnostic_attempt']} |",
        f"| Of the above training and diagnostic attempts, startup-log-only | {sum(row['execution_evidence']=='startup_log' for row in started)} |",
        f"| Planned or config-only records | {kinds['planned_or_config_only']} |",
        f"| Historical checkpoint with unknown training history | {kinds['historical_checkpoint_only']} |",
        f'| Registry records | {len(rows)} |',f'| Records with quantitative evidence | {covered} |',
        f'| Records with unresolved or unavailable fields | {len(gaps)} |',
        f'| Run-field gap instances | {sum(len(fields) for _,_,fields in gaps)} |','',
        'Started runs with unverified completion remain in the registry. Diagnostic attempts include startup/preflight, smoke tests and tiny fitting. A resume belongs to the same run when the job continued from its own checkpoint. A preserved failed attempt with its own model directory is recorded separately. Evaluation tables, checkpoints, oracles, and reuse of W0 or reference models do not create new training runs. Identical metrics or configuration values alone do not establish common run ancestry.','',
        '## Reading the CSV','',
        'IDs use a stable hash of the repository-relative run path. Blank fields indicate unavailable values. Structured fields are JSON cells. Quantitative records preserve source metric names and precision, plus the population, geometry and policy where they are documented. Per-region and per-tile tables stay linked in the source reports. The observed metric extrema describe logged checkpoints and do not assert that weights were saved. The historical conclusions are attributed phase excerpts. The question field captures documented experimental intent where available.','',
        '[Registry CSV](experiment_registry.csv) · [Missing information](missing_information.md) · [Methodology timeline](methodology_timeline.md)','',
        '## Experiment phases and runs','']
    for i,(name,doc_ids,question) in enumerate(PHASES,1):
        batch=by_phase[phase(i)]
        lines.extend([f'### {phase(i)} {name}',''])
        if question:lines.extend([question,''])
        if doc_ids:lines.extend([' · '.join(link(DOCS[n]) for n in doc_ids),''])
        if not batch:lines.extend(['This package records interpretation, plans, re-evaluation, or reuse of existing runs. Its source file identifies the relevant checkpoints.','']);continue
        lines.extend(['| ID | Run | Type | Status | Last recorded epoch | Updates | Original documentation |','| --- | --- | --- | --- | ---: | ---: | --- |'])
        for r in batch:
            lines.append(f"| {r['experiment_id']} | {r['run_name']} | {r['record_type']} | {r['status']} | {r['epochs_observed']} | {r['optimizer_updates_observed']} | {link(Path(r['original_document']))} |")
        lines.append('')
    lines+=['## Completeness audit','',
        'All numbered files are mapped to at least one work package. Each retained model-directory configuration has one registry record. The unified audit inventory resolves to existing registry rows, including Model69. Each row has a resolvable original documentation link. Duplicate launcher configs and checkpoint backups were reconciled with their originating run. The original reports and notes passed a byte-hash preservation check.','',
        '### Documentation checklist','',
        '| Source | Contents reviewed |','| --- | --- |']
    for p in active_docs:
        ids=[phase(i) for i,(_,members,_) in enumerate(PHASES,1) if p in [DOCS[n] for n in members]]
        lines.append(f'| {link(p)} | {", ".join(ids) or "P42 technical context"} |')
    lines+=['','### Preserved original reports','']+[f'- {link(p)}' for p in archives]+['']
    lines+=['### Supplemental saved reports','']+[f'- {link(p)}' for p in sorted(supplemental_docs)]+['']
    (OUT/'experiment_registry.md').write_text('\n'.join(lines),encoding='utf-8')
    counts=Counter(item for _,_,fields in gaps for item in fields)
    missing=['# Missing information','',
        f'{len(gaps)} records have {sum(counts.values())} flagged field instances. Includes metrics intentionally omitted by the original protocol and proposed runs with no execution evidence.','',
        '| Field or issue | Records |','| --- | ---: |']+[f'| {field} | {count} |' for field,count in sorted(counts.items())]
    missing+=['','## Interpretation limits and unresolved lineage','',
        '- Model69 has a weights-only checkpoint. Original split, train/test exposure, hyperparameters, and training outcomes remain unknown.',
        '- The corrected Experiment B manifest demonstrates source separation within the chosen split. Spatial and temporal independence of nearby source tiles and original label provenance remain unresolved.',
        '- Old small-test evaluation of larger-trained models contains seven exact source matches to large training. The historical 28/5/4 estimate was superseded by the content-based 7/13/17 mapping.',
        '- The early interrupted dense baseline and the later patience-20 dense run have separate artifact roots. Their epoch-one values agree. No resume relationship is asserted without a source linking their state.',
        '- The optimization RGB reference reached 60 epochs, but the queue logged a final scheduler consistency assertion failure. Preserve the failure and measured checkpoint results together. The MS promotion did not run.',
        '- Missing best-accuracy weights in the older SegFormer search mean the logged accuracy maxima cannot be evaluated retrospectively from the existing weights.',
        '- A historical checkpoint or a log tail without a final summary does not establish successful completion. Planned slots are listed as such.',
        '- Patch-level dense stride-8 pooling and whole-tile or stitched unique-pixel evaluation have different pixel support. The previous paper’s exact stitching, stride, border and aggregation settings still require source verification before a replication.',
        '', '## Run-level gaps','', '| ID | Run | Fields or evidence unavailable |','| --- | --- | --- |']
    missing.extend(f'| {eid} | {run} | {", ".join(fields)} |' for eid,run,fields in gaps)
    (OUT/'missing_information.md').write_text('\n'.join(missing)+'\n',encoding='utf-8')
    print(json.dumps(dict(documents=len(documents),phases=len(PHASES),types=kinds,records=len(rows),gaps=len(gaps),instances=sum(counts.values())),indent=2))
if __name__=='__main__':main()
