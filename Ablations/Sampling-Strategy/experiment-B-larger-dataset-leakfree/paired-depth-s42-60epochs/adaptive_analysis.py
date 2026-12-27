"""Validation-only analysis and bounded follow-up decisions after the full pair."""
import argparse,gc,json,sys
from pathlib import Path
import numpy as np
import torch
import run_pair as p

HERE=p.HERE
JOBS=p.JOBS
FOLLOW=HERE/'adaptive-followups'

def modeldir(job,followup=False):
    root=FOLLOW if followup else HERE
    found=list((root/'jobs'/job).glob('artifacts/models/*/ResearchUNet/'+job))
    assert len(found)==1,(job,found)
    return found[0]

def encoder_checks(followup=None,quick=False):
    p.fix_seed()
    out=FOLLOW if followup else HERE
    path=out/('encoder_smoke.csv' if quick else 'deep_encoder_sensitivity.csv');existing=p.rows(path)
    jobs=[followup] if followup else JOBS
    if quick:jobs=jobs[:1]
    for job in jobs:
        directory=modeldir(job,bool(followup));cfg=p.read(directory/'config.json')
        summary=p.read(directory/'training_summary.json')
        assert summary['total_optimizer_steps']==27900
        selected=summary['best_checkpoints']['best_val_loss']['path']
        snapshots=[('selected_min_loss',Path(selected)),('epoch60',directory/'trajectory/epoch_60.pth')]
        if not followup:snapshots += [(f'epoch{e}',directory/'trajectory'/f'epoch_{e:02d}.pth') for e in [1,8,20,40]]
        if quick:snapshots=snapshots[:1]
        for label,checkpoint in snapshots:
            checksum=p.sha256_file(checkpoint)
            if any(r['model_id']==job and r['snapshot']==label and r['checkpoint_sha256']==checksum and r['case']=='encoder4_shuffle' for r in existing):continue
            payload=p.load_checkpoint(checkpoint,map_location='cpu')
            model=p.build_model(**cfg['arch']['args']).cuda().eval();model.load_state_dict(payload['state_dict'],strict=True)
            names=sorted(p.read(p.EXP/'split_manifest.json')['splits']['val']['file_ids'])
            if quick:names=names[:8]
            loader=p.source_loader(dict(config=cfg,historical=False),names)
            base=[];is_mff=hasattr(model,'mff1')
            # Shuffle a full source's four quadrants together across batch tiles.
            cases=['baseline','fusion_deep_zero','fusion_deep_shuffle','encoder4_zero','encoder4_shuffle'] if is_mff else ['baseline','encoder4_zero','encoder4_shuffle']
            for case in cases:
                handles=[];counts=np.zeros(4,dtype=np.int64);changed=0;delta_sum=0.;maximum=0.
                if case!='baseline':
                    def alter(module,args,output):
                        return output.roll(4,0) if case.endswith('shuffle') else torch.zeros_like(output)
                    targets=[getattr(model,f'mff{i}').proj_convs[3] for i in range(1,5)] if case.startswith('fusion') else [model.encoder_4]
                    handles=[module.register_forward_hook(alter) for module in targets]
                try:
                    with torch.inference_mode():
                        for i,(x,raw) in enumerate(loader):
                            _,prob=model(x.cuda().float());prob=prob[:,1].cpu().numpy()
                            y,_=p.encode_segmentation_target(raw,mask_unknown_labels=True)
                            y=y.masked_fill(y==-100,255).numpy().astype(np.uint8);v=y!=255
                            counts+=p.confusion(y,prob>=.5)
                            if case=='baseline':base.append(prob.copy())
                            else:
                                delta=np.abs(prob-base[i]);delta_sum+=float(delta[v].sum(dtype=np.float64));maximum=max(maximum,float(delta[v].max()))
                                changed+=int((((prob>=.5)!=(base[i]>=.5))&v).sum())
                finally:
                    for handle in handles:handle.remove()
                metrics=p.scores(counts)
                if not quick:assert metrics['valid_pixels']==5707718
                if case=='baseline' and not quick:
                    reference=next(r for r in p.rows(directory/'validation_metrics.csv') if int(r['global_step'])==int(payload['global_step']))
                    assert abs(metrics['iou_forest']-float(reference['iou_forest']))<1e-6
                    assert abs(metrics['miou']-float(reference['mean_iou']))<1e-6
                row=dict(model_id=job,snapshot=label,checkpoint_sha256=checksum,case=case,source_tiles=len(names),changed_predictions=changed,
                    mean_abs_probability_delta=delta_sum/metrics['valid_pixels'],max_abs_probability_delta=maximum,**metrics)
                existing=[r for r in existing if not (r['model_id']==job and r['snapshot']==label and r['case']==case)]
                existing.append(row)
                # Rewrite atomically so completed checkpoints are safely reusable.
                write_csv(path,existing)
            del model,loader,payload,base;gc.collect();torch.cuda.empty_cache()
    if not quick:render()

def write_csv(path,data):
    import csv,os
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.csv.tmp')
    with temporary.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    os.replace(temporary,path)

def stopping(history):
    best=float('inf');bad=0;selected=None;stop=None
    for r in history:
        if float(r['val_loss'])<best:best=float(r['val_loss']);bad=0;selected=r
        else:bad+=1
        if bad>=10:stop=r;break
    return dict(simulated_stop_epoch=float(stop['budget_epoch']) if stop else None,
        selected_epoch=float(selected['budget_epoch']),selected_forest_iou=float(selected['iou_forest']),
        full60_selected_epoch=float(min(history,key=lambda r:float(r['val_loss']))['budget_epoch']))

def decide():
    history={job:p.rows(modeldir(job)/'validation_metrics.csv') for job in JOBS}
    assert all(len(v)==60 and int(v[-1]['global_step'])==27900 for v in history.values())
    streams=[p.rows(HERE/'jobs'/job/'batch_stream.csv') for job in JOBS]
    assert len(streams[0])==len(streams[1])==27900 and streams[0]==streams[1]
    best={job:min(v,key=lambda r:float(r['val_loss'])) for job,v in history.items()}
    delta=float(best[JOBS[1]]['iou_forest'])-float(best[JOBS[0]]['iou_forest'])
    miou=float(best[JOBS[1]]['mean_iou'])-float(best[JOBS[0]]['mean_iou'])
    encoder=p.rows(HERE/'deep_encoder_sensitivity.csv')
    weak=True;evidence=[]
    for label in ['selected_min_loss','epoch60']:
        group=[r for r in encoder if r['model_id']==JOBS[1] and r['snapshot']==label]
        baseline=next(r for r in group if r['case']=='baseline')
        for case in ['encoder4_zero','encoder4_shuffle']:
            r=next(r for r in group if r['case']==case)
            d=abs(float(r['iou_forest'])-float(baseline['iou_forest']))
            influence=float(r['mean_abs_probability_delta'])
            evidence.append(dict(snapshot=label,case=case,absolute_iou_change=d,mean_probability_change=influence))
            weak=weak and d<.002 and influence<.001
    meaningful=delta>=.005 and miou>=0
    if meaningful:
        jobs=['se-only-s42','full-mff-only-s42'];reason='Combined model shows at least +0.5 percentage-point Forest IoU with no mIoU decline at locked minimum-loss checkpoints; isolate module contributions using the paired factorial controls.'
    elif weak:
        jobs=['residual-full-mff-encse-s42'];reason='No combined-model gain and deep encoder influence remains small under both zero and shuffle diagnostics. Test one change: preserve direct skips with zero-initialized learned residual fusion.'
    else:
        jobs=['se-only-s42','full-mff-only-s42'];reason='Deep encoder information already affects predictions despite weak mff4 output influence. The remaining useful question is whether MFF and SE have separate or interacting effects; complete the paired factorial.'
    result=dict(status='decided',seed=42,epochs=60,early_stopping=False,optimizer_steps=27900,followup_jobs=jobs,
        maximum_additional_training_runs=2,reason=reason,selected_checkpoint_iou_delta=delta,selected_checkpoint_miou_delta=miou,
        meaningful_combined_gain=meaningful,weak_deep_encoder_influence=weak,encoder_evidence=evidence,
        threshold_caveat='Operational follow-up routing thresholds, not statistical significance tests; specified before full pair completion.',
        early_stopping_replay={j:stopping(v) for j,v in history.items()},pairing_verified_updates=27900,test_used=False,
        uncertainty='Single seed and repeatedly reused validation population; no architecture superiority or causal sufficiency is claimed.')
    p.atomic_json(HERE/'adaptive_decision.json',result);render();return result

def convergence_lines():
    lines=[]
    if all((HERE/'jobs'/j/'status.json').exists() and p.read(HERE/'jobs'/j/'status.json')['status']=='completed' for j in JOBS):
        lines+=['## Earlier useful performance versus higher attainable performance','',
            '| Model | First epoch with Forest IoU >= 0.545 | Updates to that point | Elapsed minutes | Peak Forest IoU over 60 epochs | Peak epoch | Minimum-loss checkpoint Forest IoU |',
            '| --- | --- | --- | --- | --- | --- | --- |']
        for job in JOBS:
            history=p.rows(modeldir(job)/'validation_metrics.csv')
            crossing=next(r for r in history if float(r['iou_forest'])>=.545)
            peak=max(history,key=lambda r:float(r['iou_forest']));selected=min(history,key=lambda r:float(r['val_loss']))
            lines.append(f"| {job} | {crossing['budget_epoch']} | {crossing['global_step']} | {float(crossing['elapsed_seconds'])/60:.2f} | {float(peak['iou_forest']):.5f} | {peak['budget_epoch']} | {float(selected['iou_forest']):.5f} |")
        lines+=['',
            'MFF+SE reaches this illustrative threshold earlier in seed 42, including elapsed time, but its per-update cost is higher. First-crossing times and peak scores are descriptive, not statistical convergence tests or a change to checkpoint selection. Its epoch-14 IoU 0.54740 exceeds Vanilla epoch 30 (0.54673) by only 0.00067 (0.067 percentage points). Vanilla actually peaks at 0.54935 at epoch 27. Faster arrival at useful performance does not establish a higher attainable score.','',
            'At matched epoch 30 the models are almost identical (Vanilla 0.54673, MFF+SE 0.54680). The mechanism could involve multiscale access or SE changing optimization; the SE-only/MFF-only controls are required to attribute it.','']
    return lines


def render():
    lines=['# Paired depth experiments — analysis and adaptive follow-ups','',
        'Validation only. Test results do not enter the decision. Additional training stays at seed 42, 60 epochs / 27,900 updates, with early stopping disabled and the same canonical shared initialization and input stream. No extra seeds are automatically launched.','',
        '[Original paired report](REPORT.md) · [Monitor status](monitor_status.json) · [Routing policy](MONITOR_PLAN.md)','']
    if (HERE/'adaptive_decision.json').exists():
        decision=p.read(HERE/'adaptive_decision.json')
        lines+=['## Decision','',decision['reason'],'',
            f"Minimum-loss checkpoint Forest IoU delta: {decision['selected_checkpoint_iou_delta']:+.5f}; mIoU delta: {decision['selected_checkpoint_miou_delta']:+.5f}.",'',
            '## Offline patience-10 replay','',
            '| Model | Would stop at epoch | Selected epoch at that stop | Selected epoch with full 60 |','| --- | --- | --- | --- |']
        for job,s in decision['early_stopping_replay'].items():lines.append(f"| {job} | {s['simulated_stop_epoch']} | {s['selected_epoch']} | {s['full60_selected_epoch']} |")
        lines+=['','This replay isolates the stopping rule on the current trajectories. Comparing these runs to older experiments would additionally mix initialization, batch stream and architecture changes.','']
    else:lines+=['## Status','','Waiting for both original runs to complete; additional training decisions are pending.','']
    lines+=convergence_lines()
    encoder=p.rows(HERE/'deep_encoder_sensitivity.csv')
    if encoder:
        lines+=['## Deep encoder information, across all routes','',
            '`fusion_deep_*` alters stage-4 projected features in all four MFF blocks. `encoder4_*` alters the encoder output before both fusion and bottleneck. Source-level shuffle rolls batches by four crops, preserving the batch feature-value distribution. These are sensitivity diagnostics; zeroing can introduce distribution shifts and shuffle is a complementary control, not a causal proof.','',
            '| Model | Checkpoint | Altered route | Forest IoU | mIoU | Changed predictions | Mean probability change |','| --- | --- | --- | --- | --- | --- | --- |']
        for r in encoder:
            if r['snapshot'] in ['selected_min_loss','epoch60']:
                lines.append(f"| {r['model_id']} | {r['snapshot']} | {r['case']} | {float(r['iou_forest']):.5f} | {float(r['miou']):.5f} | {r['changed_predictions']} | {float(r['mean_abs_probability_delta']):.7f} |")
        lines+=['','[All checkpoint encoder sensitivity measurements](deep_encoder_sensitivity.csv).','']
    lines+=['## Follow-up runs','',
        '| Run | Latest validation epoch | Best-loss epoch | Selected Forest IoU | Selected mIoU |','| --- | --- | --- | --- | --- |']
    completion_notes=[]
    for job in ['residual-full-mff-encse-s42','se-only-s42','full-mff-only-s42']:
        found=list((FOLLOW/'jobs'/job).glob('artifacts/models/*/ResearchUNet/*/validation_metrics.csv'))
        history=p.rows(found[0]) if found else []
        if history:
            best=min(history,key=lambda r:float(r['val_loss']))
            lines.append(f"| {job} | {history[-1]['budget_epoch']} | {best['budget_epoch']} | {float(best['iou_forest']):.5f} | {float(best['mean_iou']):.5f} |")
            if len(history)==60:
                reference=p.rows(modeldir('vanilla-s42')/'validation_metrics.csv')
                reference=min(reference,key=lambda r:float(r['val_loss']))
                combined=p.rows(modeldir('full-mff-encse-s42')/'validation_metrics.csv')
                combined=min(combined,key=lambda r:float(r['val_loss']))
                completion_notes+=['',f"Completed {job}: selected Forest IoU delta versus Vanilla {float(best['iou_forest'])-float(reference['iou_forest']):+.5f}; versus combined MFF+SE {float(best['iou_forest'])-float(combined['iou_forest']):+.5f}; mIoU delta versus Vanilla {float(best['mean_iou'])-float(reference['mean_iou']):+.5f}.",'']
        elif (HERE/'adaptive_decision.json').exists() and job in p.read(HERE/'adaptive_decision.json')['followup_jobs']:
            lines.append(f'| {job} | queued / preflight | — | — | — |')
    lines+=completion_notes
    lines+=['','If influence increases without validation improvement, weak deep-route use is insufficient to explain the plateau. If influence remains weak, the intended restoration has not been demonstrated. A single-seed gain needs later replication. Completed follow-ups retain training logs, trajectory checkpoints, functional sensitivity, fixed-probe gradients and batch-stream pairing checks.','']
    if (FOLLOW/'deep_encoder_sensitivity.csv').exists():
        lines+=['## Follow-up deep encoder influence','',
            '| Model | Snapshot | Altered route | Forest IoU | mIoU | Changed predictions | Mean probability change |',
            '| --- | --- | --- | --- | --- | --- | --- |']
        for r in p.rows(FOLLOW/'deep_encoder_sensitivity.csv'):
            lines.append(f"| {r['model_id']} | {r['snapshot']} | {r['case']} | {float(r['iou_forest']):.5f} | {float(r['miou']):.5f} | {r['changed_predictions']} | {float(r['mean_abs_probability_delta']):.7f} |")
        lines+=['','[Follow-up deep encoder sensitivity CSV](adaptive-followups/deep_encoder_sensitivity.csv).','']
    lines+=['![MFF branch trajectories](branch_trajectory.png)','']
    (HERE/'FOLLOWUP_ANALYSIS.md').write_text('\n'.join(lines),encoding='utf-8')
    plots()

def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    probe=p.rows(HERE/'jobs/full-mff-encse-s42/branch_probe.csv')
    if not probe:return
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    functional=p.rows(HERE/'jobs/full-mff-encse-s42/branch_sensitivity.csv')
    for branch in ['mff1','mff2','mff3','mff4']:
        group=[r for r in probe if r['branch']==branch]
        epochs=[int(r['epoch']) for r in group]
        axes[0].plot(epochs,[max(float(r['grad_l2']),1e-16) for r in group],label=branch,marker='.')
        axes[1].plot(epochs,[float(r['feature_rms']) for r in group],label=branch,marker='.')
        group=[r for r in functional if r['zeroed_branch']==branch]
        axes[2].plot([int(r['epoch']) for r in group],[100*int(r['changed_predictions'])/int(r['valid_pixels']) for r in group],label=branch,marker='.')
    axes[0].set_yscale('log')
    for ax,title in zip(axes,['Fixed-probe gradient L2','Fixed-probe feature RMS','Validation predictions changed (%)']):
        ax.set_title(title);ax.set_xlabel('epoch');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(HERE/'branch_trajectory.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['encoder','decide','report']);ap.add_argument('--followup');ap.add_argument('--quick',action='store_true');a=ap.parse_args()
    if a.stage=='encoder':encoder_checks(a.followup,a.quick)
    elif a.stage=='decide':decide()
    else:render()
