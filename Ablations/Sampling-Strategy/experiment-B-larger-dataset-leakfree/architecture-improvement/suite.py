"""Serial adaptive architecture experiments; validation only, with paired controls."""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

from common import *
from models import architecture


from Docs.document_paths import source_path, writable_source

def log_decision(message):
    path=writable_source(HERE/'iterations.md')
    if not source_path(path).exists():path.write_text('## Iteration decision log\n\n',encoding='utf-8')
    with path.open('a',encoding='utf-8') as f:
        f.write(f'- {datetime.now(timezone.utc).isoformat()}: {message}\n')
    print(message,flush=True)
    render_report()


def collect_results():
    data=[]
    for p in sorted((HERE/'runs').glob('*/result.json')):
        data.append(read_json(p))
    write_rows(HERE/'trial_results.csv',data)
    render_report()
    return data


def run(spec,seed):
    spec_dir=HERE/'specs';spec_dir.mkdir(exist_ok=True)
    spec_path=spec_dir/f"{spec['name']}.json"
    if source_path(spec_path).exists() and read_json(spec_path)!=spec:
        raise ValueError('Refusing to change an existing trial definition: '+spec['name'])
    atomic_json(spec_path,spec)
    root=HERE/'runs'/f"{spec['name']}-s{seed}"
    if (source_path(root/'result.json')).exists():
        log_decision(f"Reuse completed exact-spec trial {spec['name']} seed {seed}.")
        return read_json(root/'result.json')
    root.mkdir(parents=True,exist_ok=True)
    log_decision(f"Run {spec['name']} seed {seed}: {spec['hypothesis']} Augmentation {spec.get('augmentation','A1')}; primary checkpoint remains minimum validation loss.")
    state('running',f"{spec['name']} seed {seed}",current_run=str(root.relative_to(ROOT)))
    command=[sys.executable,'-u',str(HERE/'run_trial.py'),'--spec',str(spec_path),'--seed',str(seed)]
    with (root/'console.txt').open('a',encoding='utf-8') as out,(root/'error.txt').open('a',encoding='utf-8') as err:
        process=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err)
        atomic_json(root/'process.json',dict(pid=process.pid,command=command))
        while process.poll() is None:
            time.sleep(30)
            progress=list((root/'artifacts/models').glob('*/*/*/progress.json')) if (source_path(root/'artifacts/models')).exists() else []
            extra={}
            if progress:
                try:
                    p=read_json(progress[0]);extra={k:p.get(k) for k in ('global_step','budget_epoch','elapsed_seconds','bad_validation_epochs')}
                except (OSError,ValueError):pass
            state('running',f"{spec['name']} seed {seed}",current_run=str(root.relative_to(ROOT)),**extra)
    if process.returncode:
        error=(source_path(root/'error.txt')).read_text(encoding='utf-8',errors='replace')[-4000:]
        atomic_json(root/'failure.json',dict(returncode=process.returncode,error_tail=error))
        log_decision(f"FAILED {spec['name']} seed {seed}; see its error log. No batch-size or protocol change is applied automatically.")
        if 'out of memory' in error.lower():return None
        raise RuntimeError(f"Trial failed: {root.name}\n{error}")
    if not (source_path(root/'result.json')).exists():raise RuntimeError('Trial exited without evaluation result')
    r=read_json(root/'result.json')
    collect_results()
    log_decision(f"Observed {root.name}: validation loss {r['val_loss']:.6f}, Forest IoU {r['iou_forest']:.4f} (delta vs original paired Vanilla {r['iou_delta']:+.4f}), recall {r['recall_forest']:.4f}; selected epoch {r['best_epoch']}.")
    return r


def baseline(seed):
    r=next(r for r in rows(EXP/'diagnostics/checkpoint_policy_validation.csv') if r['architecture']=='UNet' and int(r['seed'])==seed and r['policy']=='best_val_loss')
    return dict(iou_forest=float(r['iou_forest']),mean_iou=float(r['miou']),recall_forest=float(r['recall_forest']),val_loss=float(r['loss']),f1_forest=float(r['f1_forest']))


def comparison(results,controls=None,title='Candidate confirmation'):
    deltas=[]
    for r in results:
        b=controls[int(r['seed'])] if controls else baseline(int(r['seed']))
        deltas.append(dict(seed=int(r['seed']),iou=r['iou_forest']-b['iou_forest'],miou=r['mean_iou']-b['mean_iou'],
            recall=r['recall_forest']-b['recall_forest'],loss=r['val_loss']-b['val_loss'],f1=r['f1_forest']-b['f1_forest']))
    means={k:float(np.mean([d[k] for d in deltas])) for k in ('iou','miou','recall','loss','f1')}
    success=(len(deltas)==3 and means['iou']>=.005 and sum(d['iou']>0 for d in deltas)>=2 and means['miou']>=0 and means['recall']>=-.01 and means['loss']<=.002)
    text=f"## {title}\n\nCandidate: `{results[0]['trial']}`. Paired control: {'same-augmentation Vanilla' if controls else 'original frozen-protocol Vanilla'}.\n\n"
    text+='| Seed | Forest IoU delta | Forest F1 delta | mIoU delta | Forest recall delta | Validation loss delta |\n| ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for d in deltas:text+='| '+str(d['seed'])+' | '+' | '.join(f"{d[k]:+.5f}" for k in ('iou','f1','miou','recall','loss'))+' |\n'
    text+='| Mean | '+' | '.join(f"{means[k]:+.5f}" for k in ('iou','f1','miou','recall','loss'))+' |\n'
    text+=f'\nPrespecified promising-result criteria met: **{success}**. Replication across seeds addresses initialization variation; all seeds share the same repeatedly used validation set. This remains an exploratory result.\n'
    (HERE/'comparison.md').write_text(text,encoding='utf-8')
    atomic_json(HERE/'latest_comparison.json',dict(candidate=results[0]['trial'],deltas=deltas,mean_deltas=means,promising=success,control='matched augmentation' if controls else 'original Vanilla'))
    render_report()
    return success


def eligible_pilot(r,control=None):
    if r is None:return False
    b=control or baseline(42)
    return (r['iou_forest']-b['iou_forest']>=.005 and r['mean_iou']-b['mean_iou']>=-.002
            and r['recall_forest']-b['recall_forest']>=-.015 and r['val_loss']-b['val_loss']<=.002)


def confirm(spec,pilot,control_spec=None,control_pilot=None):
    controls={42:control_pilot} if control_spec else None
    results=[pilot]
    log_decision('Pilot meets the prespecified replication screen; run the two additional seeds without changing its definition.')
    for seed in (123,2024):
        if control_spec:
            c=run(control_spec,seed)
            if c is None:return False
            controls[seed]=c
        r=run(spec,seed)
        if r is None:return False
        results.append(r)
    if controls:
        matched_success=comparison(results,controls,title='Same-augmentation paired confirmation')
        matched_text=(source_path(HERE/'comparison.md')).read_text(encoding='utf-8')
        matched_json=read_json(HERE/'latest_comparison.json')
        original_success=comparison(results,None,title='Comparison with original frozen-protocol Vanilla')
        original_text=(source_path(HERE/'comparison.md')).read_text(encoding='utf-8')
        original_json=read_json(HERE/'latest_comparison.json')
        (HERE/'comparison.md').write_text(matched_text+'\n'+original_text,encoding='utf-8')
        atomic_json(HERE/'latest_comparison.json',dict(candidate=spec['name'],matched_control=matched_json,original_control=original_json,promising=matched_success and original_success))
        render_report()
        return matched_success and original_success
    return comparison(results,None)


def factorial_report():
    result_path=HERE/'runs/full-mff-encse-s42/result.json'
    mff_path=HERE/'runs/full-mff-only-s42/result.json'
    if not (source_path(result_path).exists() and source_path(mff_path).exists()):return
    vanilla=baseline(42)
    se=next(r for r in rows(EXP/'diagnostics/checkpoint_policy_validation.csv') if r['run_id']=='unet-se-ms-s42' and r['policy']=='best_val_loss')
    values=[('Neither',vanilla['iou_forest']),('Encoder SE only',float(se['iou_forest'])),('Full-width MFF only',read_json(mff_path)['iou_forest']),('Full-width MFF + encoder SE',read_json(result_path)['iou_forest'])]
    text='## Matched-placement, full-width MFF/SE factorial (seed 42)\n\nAll use the same frozen protocol. Original skip widths are retained. SE, when enabled, is in the encoder only. Existing Vanilla and encoder-SE results are reused.\n\n| Modules | Validation Forest IoU |\n| --- | ---: |\n'
    for name,value in values:text+=f'| {name} | {value:.5f} |\n'
    none,se_v,mff,both=[v for _,v in values]
    text+=f'\nMFF effect without SE: {mff-none:+.5f}; MFF effect with SE: {both-se_v:+.5f}; SE effect without MFF: {se_v-none:+.5f}; SE effect with MFF: {both-mff:+.5f}. Interaction: {both-mff-se_v+none:+.5f}. Single-seed contrasts remain exploratory.\n'
    path=writable_source(HERE/'iterations.md')
    with path.open('a',encoding='utf-8') as f:f.write('\n'+text+'\n')
    render_report()


def finish(spec,promising):
    if promising:
        text=f'## Current conclusion\n\nA promising validation improvement was found for `{spec["name"]}` and replicated on seeds 42, 123, and 2024 under the criteria defined before this search. See the paired comparison above. The test set has not been reopened. Further architecture searching stops here; validation-set reuse limits the strength of the claim. All configs, negative trials, logs, checkpoint choices, operating points, and curves are preserved.\n'
        status='completed_promising'
    else:
        text='## Current conclusion\n\nThis controlled candidate bundle produced no improvement satisfying the prespecified three-seed criteria. The negative trials are retained. The data-source provenance gaps remain unresolved, and further validation reuse would increase selection bias. No improvement or irreducible ceiling is claimed. No new test evaluation was run.\n'
        status='completed_without_qualifying_gain'
    (HERE/'conclusion.md').write_text(text,encoding='utf-8')
    state(status,'serial candidate bundle finished')


def main():
    # A single lock prevents duplicate suite launches. Stale locks are identified by PID.
    import os
    lock=HERE/'suite.lock'
    if source_path(lock).exists():
        prior=int(source_path(lock).read_text())
        try:os.kill(prior,0)
        except OSError:pass
        else:raise RuntimeError(f'A suite process is already active: {prior}')
    lock.write_text(str(os.getpid()))
    try:
        tiny=read_json(HERE/'tiny-fit/summary.json')
        if len(tiny)!=2 or not all(r['fitted_to_target'] for r in tiny):
            raise RuntimeError('Tiny fitting diagnostic has not passed for both models; resolve fitting first')
        if not (source_path(HERE/'audit.md')).exists() or not (source_path(HERE/'pr_analysis.md')).exists():raise RuntimeError('Preliminaries incomplete')
        specs=[
            dict(name='compact-mff-encse',architecture=architecture(mff=True,se=True),hypothesis='Align SE placement with the existing encoder-SE control; preserve the current compact fused widths.',augmentation='A1'),
            dict(name='full-mff-encse',architecture=architecture(mff=True,se=True,full=True),hypothesis='Restore original skip widths, changing only fusion output capacity from the matched compact encoder-SE variant.',augmentation='A1'),
            dict(name='full-mff-only',architecture=architecture(mff=True,full=True),hypothesis='Complete the Vanilla/SE/MFF/MFF+SE factorial at full original skip widths and matched SE placement.',augmentation='A1'),
            dict(name='residual-mff-encse',architecture=architecture(mff=True,se=True,full=True,residual=True),hypothesis='Preserve each original skip and learn an initially zero-scaled fused residual, instead of replacing the skip.',augmentation='A1'),
            dict(name='residual-mff-identityse',architecture=architecture(mff=True,se=True,full=True,residual=True,identity=True),hypothesis='Initialize encoder SE at identity to preserve feature magnitudes while the residual fusion path learns.',augmentation='A1'),
        ]
        atomic_json(HERE/'search_plan.json',dict(specs=specs,conditional_augmentation=['D4','spectral'],replication_seeds=[123,2024],primary_checkpoint='minimum_validation_loss',test_used=False,
            promising_criteria=dict(mean_forest_iou_delta=.005,minimum_seed_wins=2,minimum_mean_miou_delta=0,minimum_mean_recall_delta=-.01,maximum_mean_loss_delta=.002)))
        pilots=[]
        # Complete the matched 2x2 factorial before deciding whether more variants are needed.
        for spec in specs[:3]:
            r=run(spec,42)
            if r is not None:pilots.append((spec,r))
        factorial_report()
        for spec,pilot in sorted(pilots,key=lambda p:p[1]['iou_forest'],reverse=True):
            if spec['architecture']['use_se'] and eligible_pilot(pilot) and confirm(spec,pilot):finish(spec,True);return
        for spec in specs[3:]:
            r=run(spec,42)
            if r is not None:
                pilots.append((spec,r))
                if eligible_pilot(r) and confirm(spec,r):finish(spec,True);return
        candidates=[(s,r) for s,r in pilots if s['architecture']['use_se']]
        if not candidates:raise RuntimeError('No MFF+SE pilot could run at batch 32')
        best_spec,best_result=max(candidates,key=lambda p:p[1]['iou_forest'])
        for augmentation in ('D4','spectral'):
            log_decision(f'No replicated architecture gain yet. Test {augmentation} on the strongest MFF+SE pilot with a paired Vanilla control; keep all other settings fixed. This tests transfer under transformed training inputs, not a new checkpoint policy.')
            control_spec=dict(name=f'vanilla-{augmentation.lower()}',architecture=architecture(),augmentation=augmentation,hypothesis='Paired Vanilla control for the same generalization intervention.')
            augmented=dict(name=f"{best_spec['name']}-{augmentation.lower()}",architecture=best_spec['architecture'],augmentation=augmentation,hypothesis='Test additional paired rotations preserving all channels and labels.' if augmentation=='D4' else 'Perturb raw reflectance bands mildly, retain thermal bands, and recompute derived indices before frozen normalization; test appearance robustness.')
            control=run(control_spec,42);candidate=run(augmented,42)
            if control is not None and candidate is not None:
                # Must beat both the matched augmented control and original Vanilla.
                if eligible_pilot(candidate,control) and eligible_pilot(candidate) and confirm(augmented,candidate,control_spec,control):
                    finish(augmented,True);return
        finish(best_spec,False)
    finally:
        if source_path(lock).exists() and source_path(lock).read_text()==str(os.getpid()):lock.unlink()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('failed','suite stopped for diagnosis',error=f'{type(exc).__name__}: {exc}')
        raise
