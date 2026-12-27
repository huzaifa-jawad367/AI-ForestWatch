"""Post-queue eight-model oracle analysis from aligned, frozen probability maps.

This process never trains models or selects a checkpoint/threshold from test.
It runs independently of the already-running immutable training queue.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OUT=HERE/'oracle_analysis'
DOC=ROOT/'Docs/56-eight-model-oracle-and-regional-analysis.md'
POLICIES=['best_val_loss','best_val_accuracy']
SPLITS=['val','test']
METHODS=['oracle_perfect_selector','majority_vote_ties_nonforest','mean_probability_0p5']

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):result.update(block)
    return result.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=True),encoding='utf-8')
    for attempt in range(10):
        try:os.replace(temp,path);return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.1*(attempt+1))
def table(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def status(stage,**kwargs):
    write(OUT/'status.json',dict(stage=stage,heartbeat_unix=time.time(),pid=os.getpid(),**kwargs))

def schedule():
    base=read(HERE/'plan.json')
    assert len(base['jobs'])==8 and len(set(base['jobs']))==8
    plan=dict(scheduled_date='2026-11-07',jobs=base['jobs'],checkpoint_policies=POLICIES,
        ordered_splits=SPLITS,trigger='base suite_status.json stage completed, then verify all eight full trainings and all fixed-policy probability maps',
        aggregation='global and filename-region pooled confusion matrices; per-source counts also exported',
        source_counts=dict(val=116,test=117),crop_counts=dict(val=464,test=468),threshold=.5,
        split_sha256=base['split_sha256'],oracle='correct if any model is correct at that pixel, otherwise wrong; supplied ground truth is required',
        additional_fixed_comparators=['each individual model','majority vote; four-of-eight ties predict nonforest','uniform mean probability >= 0.5'],
        test_used_for_selection=False,oracle_is_deployable=False,model_training=False,
        script_sha256=sha(Path(__file__)),base_plan_sha256=sha(HERE/'plan.json'))
    path=OUT/'plan.json'
    if path.exists():assert read(path)==plan,'Follow-up plan changed'
    else:write(path,plan)
    report([],[])
    status('scheduled_waiting_for_base_queue',jobs=base['jobs'])

def score(c):
    tn,fp,fn,tp=map(int,c);n=tn+fp+fn+tp
    def div(a,b):return a/b if b else float('nan')
    r=dict(tn=tn,fp=fp,fn=fn,tp=tp,valid_pixels=n,accuracy=div(tn+tp,n))
    for cls,a,b,d in [('forest',tp,fp,fn),('nonforest',tn,fn,fp)]:
        r.update({f'precision_{cls}':div(a,a+b),f'recall_{cls}':div(a,a+d),
            f'f1_{cls}':div(2*a,2*a+b+d),f'dice_{cls}':div(2*a,2*a+b+d),f'iou_{cls}':div(a,a+b+d)})
    finite=[r[k] for k in ['iou_forest','iou_nonforest'] if math.isfinite(r[k])]
    r['miou']=sum(finite)/len(finite) if finite else float('nan')
    return r

def confusion(target,prediction):
    valid=target!=255
    return np.bincount((target[valid].astype(np.int64)*2+prediction[valid]).astype(np.int64),minlength=4)

def predictions(target,probabilities):
    assert probabilities.ndim==target.ndim+1
    hard=probabilities>=.5
    any_correct=(hard==target[None]).any(axis=0)
    oracle=np.zeros(target.shape,dtype=np.uint8)
    valid=target!=255
    oracle[valid]=np.where(any_correct[valid],target[valid],1-target[valid])
    return hard,dict(oracle_perfect_selector=oracle,
        majority_vote_ties_nonforest=hard.sum(axis=0)>len(hard)/2,
        mean_probability_0p5=probabilities.mean(axis=0,dtype=np.float64)>=.5)

def prerequisites():
    base=read(HERE/'plan.json')
    if not (HERE/'suite_status.json').exists():return False,'base status is not yet available'
    current=read(HERE/'suite_status.json')
    if current['stage']!='completed':return False,f"base queue {current['stage']}: {current.get('active_job',current.get('error',''))}"
    for job in base['jobs']:
        cfg=read(HERE/'jobs'/job/'config.json')
        directory=Path(cfg['trainer']['save_dir'])/'models'/cfg['name']/cfg['arch']['type']/job
        summary=read(directory/'training_summary.json')
        assert int(summary['total_optimizer_steps'])==base['steps_per_job'],f'Incomplete training: {job}'
        for policy in POLICIES:
            assert policy in summary['best_checkpoints']
            for split in SPLITS:
                folder=HERE/'evaluation'/job
                for path in [folder/f'{split}-{policy}.json',folder/'maps'/f'{job}_{split}_{policy}.npz']:
                    if not path.exists():return False,f'waiting for fixed-checkpoint evaluation: {path}'
    return True,'all eight full runs and evaluation maps are ready'

def load_inputs(policy,split):
    plan=read(OUT/'plan.json');jobs=plan['jobs'];n=plan['source_counts'][split]
    target=names=probabilities=None;roster=[]
    expected=None
    for index,job in enumerate(jobs):
        cfgpath=HERE/'jobs'/job/'config.json';cfg=read(cfgpath)
        assert cfg['seed']==42 and cfg['train_data_loader']['args']['split_manifest_sha256']==plan['split_sha256']
        assert Path(cfg['train_data_loader']['args']['data_split_lists_path']).name=='temp_split_seed42_leakfree'
        manifestpath=Path(cfg['train_data_loader']['args']['split_manifest'])
        assert sha(manifestpath)==plan['split_sha256']
        if expected is None:
            manifest=read(manifestpath)
            expected={Path(v).name for v in manifest['splits'][split]['file_ids']}
            assert len(expected)==n
        directory=Path(cfg['trainer']['save_dir'])/'models'/cfg['name']/cfg['arch']['type']/job
        selection=read(directory/'training_summary.json')['best_checkpoints'][policy]
        checkpoint=directory/'checkpoints'/f'{policy}.pth'
        folder=HERE/'evaluation'/job;metricpath=folder/f'{split}-{policy}.json'
        metrics=read(metricpath);maps=folder/'maps'/f'{job}_{split}_{policy}.npz'
        assert metrics['policy']==policy and metrics['split']==split and metrics['threshold']==.5
        assert metrics['checkpoint_sha256']==sha(checkpoint)==selection['sha256']
        assert int(metrics['step'])==int(selection['global_step'])
        assert metrics['source_tiles']==n and metrics['crops']==4*n
        with np.load(maps,allow_pickle=False) as data:
            y=data['target'];p=data['probability'];ids=data['source_ids'].astype(str)
            assert y.shape==p.shape==(n,256,256)
            assert set(np.unique(y)).issubset({0,1,255})
            assert p.dtype==np.float32 and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
            assert len(ids)==len(set(ids))==n and set(ids)==expected
            if target is None:
                target=y.copy();names=ids.copy();probabilities=np.empty((len(jobs),n,256,256),dtype=np.float32)
            else:assert np.array_equal(target,y) and np.array_equal(names,ids),'Source/mask/order mismatch'
            probabilities[index]=p
            cm=confusion(y,p>=.5)
            assert list(map(int,cm))==[metrics[k] for k in ['tn','fp','fn','tp']],'Cache does not reproduce evaluated confusion matrix'
        roster.append(dict(job=job,policy=policy,split=split,epoch=metrics['epoch'],step=metrics['step'],
            checkpoint=str(checkpoint),checkpoint_sha256=metrics['checkpoint_sha256'],config_sha256=sha(cfgpath),
            evaluation_json_sha256=sha(metricpath),probability_map=str(maps),probability_map_sha256=sha(maps)))
    return target,names,probabilities,roster

def analyze(policy,split):
    status('analyzing',policy=policy,split=split)
    jobs=read(OUT/'plan.json')['jobs'];y,names,probabilities,roster=load_inputs(policy,split)
    global_cm={m:np.zeros(4,dtype=np.int64) for m in jobs+METHODS}
    region_cm=collections.defaultdict(lambda:np.zeros(4,dtype=np.int64))
    region_n=collections.Counter();tile_rows=[]
    for index,name in enumerate(names):
        region=str(name).split('_2015_')[0];region_n[region]+=1
        hard,derived=predictions(y[index],probabilities[:,index])
        results={**{job:hard[j] for j,job in enumerate(jobs)},**derived}
        for method,pred in results.items():
            cm=confusion(y[index],pred);global_cm[method]+=cm;region_cm[(region,method)]+=cm
            tile_rows.append(dict(split=split,policy=policy,source_id=str(name),region=region,method=method,**score(cm)))
    global_rows=[dict(split=split,policy=policy,method=m,source_tiles=len(names),**score(cm)) for m,cm in global_cm.items()]
    regional_rows=[dict(split=split,policy=policy,region=region,method=m,source_tiles=region_n[region],**score(cm)) for (region,m),cm in sorted(region_cm.items())]
    support={r['valid_pixels'] for r in global_rows};assert len(support)==1
    oracle=next(r for r in global_rows if r['method']=='oracle_perfect_selector')
    assert all(oracle['accuracy']+1e-12>=r['accuracy'] for r in global_rows if r['method'] in jobs+['majority_vote_ties_nonforest'])
    # Mean probabilities can correct a unanimous hard-prediction error only if
    # something is inconsistent; it also cannot exceed this hard-selector oracle.
    assert oracle['accuracy']+1e-12>=next(r['accuracy'] for r in global_rows if r['method']=='mean_probability_0p5')
    folder=OUT/policy/split
    table(folder/'global_metrics.csv',global_rows);table(folder/'per_region_metrics.csv',regional_rows);table(folder/'per_tile_metrics.csv',tile_rows)
    write(folder/'input_manifest.json',dict(split=split,policy=policy,models=roster,source_ids=names.tolist(),
        source_tiles=len(names),valid_pixels=oracle['valid_pixels'],unknown_pixels=int((y==255).sum()),
        test_used_for_selection=False,oracle_is_deployable=False))
    write(folder/'completed.json',dict(status='completed',source_tiles=len(names),valid_pixels=oracle['valid_pixels']))
    plot(regional_rows,policy,split)
    return global_rows,regional_rows

def plot(rows,policy,split):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    regions=sorted({r['region'] for r in rows});jobs=read(OUT/'plan.json')['jobs']
    methods=jobs+METHODS;lookup={(r['region'],r['method']):r for r in rows}
    fig,axes=plt.subplots(1,2,figsize=(18,max(5,len(regions)*.35)))
    for ax,key,title in zip(axes,['accuracy','iou_forest'],['Accuracy (%)','Forest IoU (%)']):
        a=np.array([[100*lookup[(region,m)][key] for m in methods] for region in regions])
        image=ax.imshow(a,vmin=0,vmax=100,cmap='viridis',aspect='auto')
        ax.set_yticks(range(len(regions)),regions)
        ax.set_xticks(range(len(methods)),[m.replace('-s42','') for m in methods],rotation=65,ha='right',fontsize=8)
        ax.set_title(title)
        for i in range(len(regions)):
            for j in range(len(methods)):
                if np.isfinite(a[i,j]):ax.text(j,i,f'{a[i,j]:.1f}',ha='center',va='center',fontsize=6,color='black' if a[i,j]>65 else 'white')
    fig.colorbar(image,ax=axes.ravel().tolist(),fraction=.02,pad=.02)
    fig.suptitle(f'{split}: {policy}; oracle is a ground-truth-assisted upper bound')
    fig.subplots_adjust(bottom=.36,left=.09,right=.93,wspace=.28,top=.9)
    fig.savefig(OUT/policy/split/'regional_comparison.png',dpi=150);plt.close(fig)

def pct(value):return f'{100*value:.2f}' if math.isfinite(value) else '—'

def report(global_rows,regional_rows):
    plan=read(OUT/'plan.json')
    lines=['# 56. Eight-model oracle and regional analysis','',
        '[Retraining plan](54-eight-model-latest-retraining-plan.md) · [Training and individual test results](55-eight-model-latest-retraining-results.md)','',
        '**Scheduled 2026-11-07.** Runs after all eight models complete 60 epochs and their validation-selected checkpoint probability maps are available.','',
        'Models: '+', '.join('`'+job+'`' for job in plan['jobs'])+'.','',
        '## Fixed analysis protocol','',
        '- Evaluate all eight together, separately for minimum-validation-loss and maximum-validation-accuracy checkpoint policies. Do not mix policies or select epochs using test results.',
        '- Compute validation first (116 sources / 464 crops), then test (117 sources / 468 crops), with four nonoverlapping 128×128 quadrants per 256×256 source. Pool valid pixels once; source label 0 remains ignored.',
        '- The perfect-selector oracle uses the provided label to choose a correct model at each pixel when one exists. It is an **unrealizable upper-bound diagnostic**, including on test. It is not an inference-time model or an achieved deployment result.',
        '- Also report every individual model, fixed majority vote (4/8 ties predict nonforest), and fixed uniform probability average at threshold 0.5. No model weights or thresholds are learned.',
        '- Report accuracy; Forest/nonforest precision, recall, F1/Dice and IoU; mIoU; confusion counts; valid pixels and source support globally, per region and per tile. Undefined class metrics are NaN/—. Regions are filename prefixes, not verified geographic holdouts.',
        '- Individual-model regional maxima are retrospective comparison references, not selected regional deployment policies. Small regional supports and previously inspected test data limit interpretation. Test results do not choose a model group, recipe, checkpoint policy or future gate.','',
        f"[Analysis status](../{(OUT/'status.json').relative_to(ROOT).as_posix()}) · [Pinned follow-up plan](../{(OUT/'plan.json').relative_to(ROOT).as_posix()})",'']
    for split in SPLITS:
        for policy in POLICIES:
            selected=[r for r in global_rows if r['split']==split and r['policy']==policy]
            lines+=[f'## {split.upper()} — {policy}','']
            if not selected:lines+=['Queued; awaiting the complete eight-model input set.',''];continue
            lines+=['| Method / model | Sources | Accuracy % | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |',
                '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
            keys=['accuracy','precision_forest','recall_forest','f1_forest','iou_forest','precision_nonforest','recall_nonforest','f1_nonforest','iou_nonforest','miou']
            for r in selected:lines.append('| '+' | '.join([r['method'],str(r['source_tiles'])]+[pct(r[k]) for k in keys])+' |')
            region_rows=[r for r in regional_rows if r['split']==split and r['policy']==policy]
            lines+=['','### Regional accuracy and oracle headroom','',
                '| Region | Tiles | Valid pixels | Best individual model by regional accuracy | Individual accuracy % | Majority % | Mean probability % | Oracle % | Oracle minus individual (pp) |',
                '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
            for region in sorted({r['region'] for r in region_rows}):
                records={r['method']:r for r in region_rows if r['region']==region}
                best=max((records[job] for job in plan['jobs']),key=lambda r:r['accuracy'])
                oracle=records['oracle_perfect_selector']
                lines.append('| '+' | '.join([region,str(oracle['source_tiles']),str(oracle['valid_pixels']),best['method'],pct(best['accuracy']),
                    pct(records['majority_vote_ties_nonforest']['accuracy']),pct(records['mean_probability_0p5']['accuracy']),pct(oracle['accuracy']),f"{100*(oracle['accuracy']-best['accuracy']):.2f}"])+' |')
            lines+=['','### Regional oracle segmentation metrics','',
                '| Region | Forest P % | Forest R % | Forest F1/Dice % | Forest IoU % | Nonforest P % | Nonforest R % | Nonforest F1/Dice % | Nonforest IoU % | mIoU % |',
                '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
            for r in region_rows:
                if r['method']=='oracle_perfect_selector':lines.append('| '+' | '.join([r['region']]+[pct(r[k]) for k in keys[1:]])+' |')
            folder=OUT/policy/split;rel='../'+folder.relative_to(ROOT).as_posix()
            lines+=['',f'![Region-by-model accuracy and Forest IoU]({rel}/regional_comparison.png)','',
                f'[All per-region model metrics]({rel}/per_region_metrics.csv) · [Per-source counts and metrics]({rel}/per_tile_metrics.csv) · [Checkpoint/cache hashes]({rel}/input_manifest.json)','']
    DOC.write_text('\n'.join(lines),encoding='utf-8')

def run():
    plan=read(OUT/'plan.json')
    assert sha(Path(__file__))==plan['script_sha256'],'Scheduled analysis source changed'
    assert sha(HERE/'plan.json')==plan['base_plan_sha256'],'Base model plan changed'
    ready,reason=prerequisites();assert ready,reason
    global_rows=[];regional_rows=[]
    for split in SPLITS:
        for policy in POLICIES:
            g,r=analyze(policy,split);global_rows+=g;regional_rows+=r
            table(OUT/'global_metrics.csv',global_rows);table(OUT/'per_region_metrics.csv',regional_rows)
            report(global_rows,regional_rows)
    status('completed',models=8,policies=POLICIES,splits=SPLITS,test_used_for_selection=False,oracle_is_deployable=False)

def watch():
    import msvcrt
    with (OUT/'followup.lock').open('a+b') as lock:
        if lock.tell()==0:lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            while True:
                ready,reason=prerequisites()
                if ready:run();return
                status('waiting_for_training_and_evaluation',reason=reason)
                time.sleep(30)
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

def check():
    # One disagreeing pixel, one unanimous error, one unanimous correct pixel,
    # one ignored pixel; exactly four-of-eight votes for the first pixel.
    y=np.array([[1,1,0,255]],dtype=np.uint8);p=np.zeros((8,1,4),dtype=np.float32);p[:4,0,0]=1
    hard,derived=predictions(y,p)
    a=score(confusion(y,derived['oracle_perfect_selector']))
    b=score(confusion(y,derived['majority_vote_ties_nonforest']))
    c=score(confusion(y,derived['mean_probability_0p5']))
    assert a['accuracy']==c['accuracy']==2/3 and b['accuracy']==1/3
    assert a['valid_pixels']==3 and a['tp']==1 and a['fn']==1 and a['tn']==1
    assert not derived['majority_vote_ties_nonforest'][0,0] and derived['mean_probability_0p5'][0,0]
    pooled=confusion(y,derived['oracle_perfect_selector'])+confusion(y,derived['majority_vote_ties_nonforest'])
    assert pooled.tolist()==[2,0,3,1] and score(pooled)['valid_pixels']==6
    write(OUT/'checks.json',dict(status='passed',oracle_unanimous_error_retained=True,unknown_excluded=True,
        majority_tie_nonforest=True,soft_average_threshold_fixed=True,pooled_counts_verified=True,no_training_or_inference=True))
    print('Oracle, ignored-mask, vote-tie, soft-average and pooled-count checks passed.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['schedule','check','watch','run']);args=parser.parse_args()
    try:globals()[args.action]()
    except Exception as exc:
        status('failed',action=args.action,error=repr(exc));raise
