"""Read-only validation, checkpoint and TensorBoard diagnostics."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLING = HERE.parent
ROOT = SAMPLING.parent.parent
ARCH = SAMPLING / 'architecture-ms-final'
PROTOCOL = SAMPLING / 'protocol-lr-weighting-p10'
sys.path[:0] = [str(ROOT), str(SAMPLING), str(PROTOCOL)]

RUNS = [
    ('Vanilla UNet-MS', 42, PROTOCOL/'jobs/weighting-W1/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42'),
    ('UNet-MFF-MS', 42, ARCH/'jobs/mff-s42/models/Landsat8_UNetMFF_MS_v3/UNetMFF/s42'),
    ('UNet-SE-MS', 42, ARCH/'jobs/se-s42/models/Landsat8_UNetSE_MS_v3/UNetSE/s42'),
    ('UNet-MFF-SE-MS', 42, ARCH/'jobs/mffse-s42/models/Landsat8_UNetMFFSE_MS_v3/UNetMFFSE/s42'),
    ('UNet-MFF-SE-MS', 123, ARCH/'jobs/mffse-s123/models/Landsat8_UNetMFFSE_MS_v3/UNetMFFSE/s123'),
]
THRESHOLDS = [round(i/100, 2) for i in range(5, 100, 5)]
METRICS = {
    'validation_focal_loss': ('val/loss', 'min'),
    'forest_precision': ('val/precision_forest', 'max'),
    'forest_recall': ('val/recall_forest', 'max'),
    'forest_f1_dice': ('val/f1_forest', 'max'),
    'forest_iou': ('val/iou_forest', 'max'),
    'non_forest_precision': ('val/precision_non_forest', 'max'),
    'non_forest_recall': ('val/recall_non_forest', 'max'),
    'non_forest_f1_dice': ('val/f1_non_forest', 'max'),
    'non_forest_iou': ('val/iou_non_forest', 'max'),
    'mean_iou': ('val/mean_iou', 'max'),
    'validation_pixel_accuracy': ('val/accuracy', 'max'),
}


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def run_id_folder(folder):
    return folder


def checkpoint_state(folder, which='model_best.pth'):
    import torch
    from utils.training_protocol import load_checkpoint
    path = folder/which
    if not path.is_file():
        return None, None
    ckpt = load_checkpoint(path, map_location='cpu')
    return path, ckpt


def tensorboard_history(folder):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    selected = {}
    files = sorted((folder/'tensorboard_logs').glob('events.out.tfevents.*'))
    for event_file in files:
        acc = EventAccumulator(str(event_file), size_guidance={'scalars': 0})
        acc.Reload()
        for tag in acc.Tags().get('scalars', []):
            for event in acc.Scalars(tag):
                key = (tag, event.step)
                candidate = {'tag': tag, 'step': int(event.step), 'value': float(event.value),
                             'wall_time': float(event.wall_time), 'source_event_file': event_file.name}
                if key not in selected or candidate['wall_time'] >= selected[key]['wall_time']:
                    selected[key] = candidate
    points = list(selected.values())
    points.sort(key=lambda x: (x['step'], x['tag']))
    return points, files


def metric_at_epoch(points, tag, epoch):
    values = [p for p in points if p['tag'] == tag and p.get('epoch') == epoch]
    return values[-1]['value'] if values else None


def load_history(run_name, seed, folder):
    points, event_files = tensorboard_history(folder)
    summary_path = folder/'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    metrics_path = folder/'metrics.jsonl'
    json_rows = [json.loads(line) for line in metrics_path.read_text(encoding='utf-8').splitlines() if line] if metrics_path.exists() else []
    step_epoch = {int(r['total_optimizer_steps']): int(r['budget_epoch']) for r in json_rows}
    # The event stream is authoritative for metric values. The committed per-epoch
    # rows only provide the explicit epoch mapping for optimizer-step summaries.
    for p in points:
        p['epoch'] = step_epoch.get(p['step'])
        p['run'] = run_name
        p['seed'] = seed
    scalar_rows = []
    for p in points:
        scalar_rows.append({k: p.get(k) for k in ('run','seed','epoch','step','tag','value','wall_time','source_event_file')})
    return points, summary, json_rows, event_files, scalar_rows


def best_logged_rows(points, run_name, seed):
    output = []
    loss_tag = METRICS['validation_focal_loss'][0]
    losses = [p for p in points if p['tag'] == loss_tag and p['epoch'] is not None]
    if not losses:
        return output
    best_loss = min(losses, key=lambda p: p['value'])
    for metric, (tag, direction) in METRICS.items():
        vals = [p for p in points if p['tag'] == tag and p['epoch'] is not None]
        if not vals:
            output.append({'run':run_name,'seed':seed,'metric':metric,'tensorboard_tag':tag,
                'best_epoch':None,'best_step':None,'best_value':None,'value_at_min_val_loss_epoch':None,
                'difference_best_minus_minloss':None,'available':'no matching scalar tag'})
            continue
        best = (min if direction == 'min' else max)(vals, key=lambda p: p['value'])
        at_loss = next((p for p in vals if p['epoch'] == best_loss['epoch']), None)
        value_at_loss = at_loss['value'] if at_loss else None
        delta = (best['value']-value_at_loss) if value_at_loss is not None else None
        output.append({'run':run_name,'seed':seed,'metric':metric,'tensorboard_tag':tag,
            'best_epoch':best['epoch'],'best_step':best['step'],'best_value':best['value'],
            'value_at_min_val_loss_epoch':value_at_loss,'difference_best_minus_minloss':delta,
            'min_val_loss_epoch':best_loss['epoch'],'min_val_loss_step':best_loss['step'],
            'available':'yes' if vals else 'no'})
    return output


def metrics_from_counts(counts):
    # rows are actual class 0/1; columns are predicted class 0/1
    tn, fp, fn, tp = [int(x) for x in counts]
    def div(a,b): return a/b if b else float('nan')
    p0, r0 = div(tn, tn+fn), div(tn, tn+fp)
    p1, r1 = div(tp, tp+fp), div(tp, tp+fn)
    f0 = div(2*p0*r0, p0+r0) if math.isfinite(p0+r0) and p0+r0 else float('nan')
    f1 = div(2*p1*r1, p1+r1) if math.isfinite(p1+r1) and p1+r1 else float('nan')
    i0, i1 = div(tn, tn+fp+fn), div(tp, tp+fp+fn)
    return {'tn':tn,'fp_nonforest_as_forest':fp,'fn_forest_as_nonforest':fn,'tp':tp,
        'accuracy':div(tn+tp,tn+fp+fn+tp),
        'precision_non_forest':p0,'recall_non_forest':r0,'f1_non_forest':f0,'iou_non_forest':i0,
        'precision_forest':p1,'recall_forest':r1,'f1_forest':f1,'iou_forest':i1,
        'mean_iou':(i0+i1)/2}


def install_factories(module):
    def mff(**kwargs):
        return module.UNetModel(use_mff=True, use_se=False, **kwargs)
    def se(**kwargs):
        return module.UNetModel(use_mff=False, use_se=True, **kwargs)
    module.UNetMFF, module.UNetSE = mff, se


def threshold_eval(config, checkpoint, loader, device):
    import torch
    import evaluate
    import model.model as module_arch
    install_factories(module_arch)
    model = evaluate.build_model(config, checkpoint, device)
    model.eval()
    counts = torch.zeros((len(THRESHOLDS), 4), dtype=torch.int64, device=device)
    th = torch.tensor(THRESHOLDS, dtype=torch.float32, device=device).view(-1,1,1,1)
    with torch.inference_mode():
        for image, raw_target in loader:
            image = image.to(device, non_blocking=True)
            raw_target = raw_target.to(device, non_blocking=True)
            _, prob = model(image)
            forest_prob = prob[:,1]
            target = raw_target.squeeze(1).long()
            valid = target != 0
            y = target[valid] - 1
            # Strict > reproduces argmax at exactly 0.50 (ties go to class 0).
            pf = (forest_prob.unsqueeze(0) > th).long()[:, valid]
            for i in range(len(THRESHOLDS)):
                encoded = y*2 + pf[i]
                counts[i] += torch.bincount(encoded, minlength=4)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return [metrics_from_counts(row) for row in counts.cpu().tolist()]


def read_config(folder):
    return json.loads((folder/'config.json').read_text(encoding='utf-8'))


def plot_histories(all_points, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    requested = [
        ('val/loss', 'Validation focal loss'),
        ('val/precision_forest', 'Forest precision'),('val/recall_forest','Forest recall'),
        ('val/precision_non_forest','Non-forest precision'),('val/recall_non_forest','Non-forest recall'),
        ('val/f1_forest','Forest F1'),('val/iou_forest','Forest IoU'),
        ('val/f1_non_forest','Non-forest F1'),('val/iou_non_forest','Non-forest IoU'),('val/mean_iou','Mean IoU')]
    label_order = list(dict.fromkeys(p['run']+f" s{p['seed']}" for p in all_points))
    for xkey, xlabel, suffix in [('epoch','Budget epoch','epoch'),('step','Global optimizer step','step')]:
        fig, axes = plt.subplots(3,4,figsize=(17,12))
        for ax,(tag,title) in zip(axes.flat,requested):
            for label in label_order:
                vals=[p for p in all_points if p['run']+f" s{p['seed']}"==label and p['tag']==tag and p.get(xkey) is not None]
                vals.sort(key=lambda p:p[xkey])
                if vals:
                    ax.plot([p[xkey] for p in vals],[p['value'] for p in vals],marker='.',markersize=3,label=label)
                    if tag=='val/loss': target=min(vals,key=lambda p:p['value'])
                    elif tag in ('val/f1_forest','val/iou_forest','val/mean_iou'): target=max(vals,key=lambda p:p['value'])
                    else: target=max(vals,key=lambda p:p['value'])
                    ax.axvline(target[xkey],alpha=.12,linewidth=.8)
            ax.set_title(title); ax.set_xlabel(xlabel); ax.grid(alpha=.2)
        axes.flat[-1].axis('off')
        handles,labels=axes.flat[0].get_legend_handles_labels()
        if not handles:
            for ax in axes.flat:
                handles,labels=ax.get_legend_handles_labels()
                if handles: break
        if handles: fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8)
        fig.tight_layout(rect=(0,.06,1,1))
        fig.savefig(outdir/f'validation_metrics_by_{suffix}.png',dpi=160)
        plt.close(fig)
    panels=[('val/loss','Training loss','train/loss'),('val/f1_forest','Forest F1','train/f1_forest'),
            ('val/iou_forest','Forest IoU','train/iou_forest'),('val/mean_iou','Mean IoU','train/mean_iou')]
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,(vtag,title,ttag) in zip(axes.flat,panels):
        for label in label_order:
            for tag,style,suffix in [(ttag,'--','train'),(vtag,'-','val')]:
                vals=sorted([p for p in all_points if p['run']+f" s{p['seed']}"==label and p['tag']==tag and p.get('epoch') is not None],key=lambda p:p['epoch'])
                if vals: ax.plot([p['epoch'] for p in vals],[p['value'] for p in vals],style,label=f'{label} {suffix}')
        ax.set_title(title);ax.set_xlabel('Budget epoch');ax.grid(alpha=.2)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    if handles: fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=7)
    fig.tight_layout(rect=(0,.12,1,1));fig.savefig(outdir/'train_validation_curves.png',dpi=160);plt.close(fig)


def diagnostic():
    import torch
    from data_loader.data_loaders import Landsat8TrainDataLoader
    outdir=HERE/'results';outdir.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not RUNS[0][2].joinpath('model_best.pth').is_file():
        raise FileNotFoundError('Vanilla W1 best checkpoint missing')
    # The five runs share the frozen data and preprocessing configuration.
    common=read_config(RUNS[0][2])
    loader=Landsat8TrainDataLoader(**common['train_data_loader']['args'],mode='val')
    all_points=[];event_rows=[];best_rows=[];threshold_rows=[];selection_rows=[];cross_rows=[]
    model_thresholds={}
    for run_name,seed,folder in RUNS:
        print(f'Processing {run_name} seed {seed}',flush=True)
        config=read_config(folder)
        best_path,best_ckpt=checkpoint_state(folder,'model_best.pth')
        if best_path is None:
            raise FileNotFoundError(f'Missing best checkpoint: {folder}')
        best_epoch=int(best_ckpt.get('epoch',-1));del best_ckpt
        points,summary,json_rows,event_files,rows=load_history(run_name,seed,folder)
        all_points.extend(points);event_rows.extend(rows)
        best_rows.extend(best_logged_rows(points,run_name,seed))
        best_loss_epoch=next((r['budget_epoch'] for r in json_rows if r['total_optimizer_steps']==(summary.get('best') or {}).get('total_optimizer_steps')),None)
        last_epoch=(summary.get('last') or {}).get('budget_epoch')
        metric_best={}
        for metric,(tag,direction) in METRICS.items():
            values=[p for p in points if p['tag']==tag and p.get('epoch') is not None]
            metric_best[metric]=(min(values,key=lambda p:p['value']) if direction=='min' else max(values,key=lambda p:p['value'])) if values else None
        selection_rows.append({'run':run_name,'seed':seed,'status':summary.get('status'),
            'minimum_val_loss_epoch':best_loss_epoch,'minimum_val_loss_step':(summary.get('best') or {}).get('total_optimizer_steps'),
            'minimum_val_loss':(summary.get('best') or {}).get('val_loss'),
            'maximum_forest_iou_epoch':(metric_best.get('forest_iou') or {}).get('epoch'),
            'maximum_forest_iou':(metric_best.get('forest_iou') or {}).get('value'),
            'forest_iou_checkpoint_available':(metric_best.get('forest_iou') or {}).get('epoch') in (best_epoch,last_epoch),
            'maximum_mean_iou_epoch':(metric_best.get('mean_iou') or {}).get('epoch'),
            'maximum_mean_iou':(metric_best.get('mean_iou') or {}).get('value'),
            'mean_iou_checkpoint_available':(metric_best.get('mean_iou') or {}).get('epoch') in (best_epoch,last_epoch),
            'best_loss_checkpoint_epoch':best_epoch,'last_checkpoint_epoch':last_epoch,
            'event_files':';'.join(str(x.relative_to(folder)) for x in event_files),
            'checkpoint_files':';'.join(x.name for x in folder.glob('model*.pth'))})
        epoch_choices={
            'minimum_validation_loss': (metric_best.get('validation_focal_loss') or {}).get('epoch'),
            'maximum_forest_iou': (metric_best.get('forest_iou') or {}).get('epoch'),
            'maximum_mean_iou': (metric_best.get('mean_iou') or {}).get('epoch'),
        }
        for criterion, epoch in epoch_choices.items():
            if epoch is None: continue
            row={'run':run_name,'seed':seed,'comparison_epoch_rule':criterion,'epoch':epoch}
            for metric,(tag,direction) in METRICS.items():
                point=next((p for p in points if p['tag']==tag and p['epoch']==epoch),None)
                row[metric]=point['value'] if point else None
                row[metric+'_step']=point['step'] if point else None
            cross_rows.append(row)
        values=threshold_eval(config,best_path,loader,device)
        for threshold,metrics in zip(THRESHOLDS,values):
            threshold_rows.append({'run':run_name,'seed':seed,'checkpoint':'model_best.pth',
                'checkpoint_epoch':best_epoch,'threshold':threshold,**metrics})
        model_thresholds[(run_name,seed)]=values
    # Summarize standard and validation-selected thresholds, separately for each checkpoint.
    threshold_summary=[]
    for run_name,seed,folder in RUNS:
        vals=model_thresholds[(run_name,seed)]
        best_f=max(vals,key=lambda m:m['f1_forest'])
        best_i=max(vals,key=lambda m:m['iou_forest'])
        best_m=max(vals,key=lambda m:m['mean_iou'])
        for label,metric in [('standard_0.50',vals[THRESHOLDS.index(.5)]),('best_forest_f1',best_f),
                             ('best_forest_iou',best_i),('best_mean_iou',best_m)]:
            threshold_summary.append({'run':run_name,'seed':seed,'operating_point':label,
                'threshold':THRESHOLDS[vals.index(metric)],**metric})
    write_csv(outdir/'tensorboard_scalar_history.csv',event_rows)
    write_csv(outdir/'tensorboard_best_epochs.csv',best_rows)
    write_csv(outdir/'checkpoint_selection_comparison.csv',selection_rows)
    write_csv(outdir/'cross_architecture_comparison.csv',cross_rows)
    write_csv(outdir/'threshold_analysis.csv',threshold_rows)
    write_csv(outdir/'threshold_operating_points.csv',threshold_summary)
    plot_histories(all_points,outdir)
    report(outdir,best_rows,selection_rows,threshold_summary,event_rows)
    print(f'Diagnostics written to {outdir}',flush=True)


def report(outdir,best_rows,selection_rows,threshold_summary,event_rows):
    lines=['# AI-ForestWatch architecture diagnostics','',
        'Read-only audit of the first four runs (Vanilla seed 42, MFF seed 42, SE seed 42, MFF-SE seed 42) plus the completed MFF-SE seed-123 best checkpoint. MFF-SE seed 2024 is excluded from this requested batch. The checkpoint and validation data are unchanged.','',
        'TensorBoard scalars were read directly from event files. Global steps are optimizer steps; epoch mapping uses matching committed metrics rows. Duplicate tag/step observations from resumed event files use the latest wall time.','',
        '## Threshold diagnosis','',
        'Thresholds are applied to the forest softmax probability. Validation labels 0 are ignored; source labels 1 and 2 map to non-forest and forest. Each checkpoint is inferred once while accumulating confusion counts across thresholds 0.05–0.95 in 0.05 increments. F1 and IoU are monotonic transforms for one class, so their maximizing thresholds should agree except for ties. The chosen thresholds are validation diagnostics only and are not applied to test data.','',
        '| Run | Seed | Point | Threshold | Forest P | Forest R | Forest F1 | Forest IoU | Non-forest P | Non-forest R | Non-forest F1 | Non-forest IoU | mIoU |','| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in threshold_summary:
        lines.append('| '+ ' | '.join([r['run'],str(r['seed']),r['operating_point'],f"{r['threshold']:.2f}"]+
            [f"{r[k]:.4f}" for k in ('precision_forest','recall_forest','f1_forest','iou_forest','precision_non_forest','recall_non_forest','f1_non_forest','iou_non_forest','mean_iou')])+' |')
    lines+=['','### Architecture ranking','']
    for point in ('standard_0.50','best_forest_f1','best_mean_iou'):
        group=[r for r in threshold_summary if r['operating_point']==point]
        ranked=sorted(group,key=lambda r:r['f1_forest'] if point!='best_mean_iou' else r['mean_iou'],reverse=True)
        metric='Forest F1' if point!='best_mean_iou' else 'mIoU'
        lines += [f'**{metric} ranking at {point}:** ' + ' > '.join(f"{r['run']} s{r['seed']} ({(r['f1_forest'] if metric=='Forest F1' else r['mean_iou']):.4f})" for r in ranked)+'.']
    lines += ['', 'Per-run rows and the threshold operating points are also in `threshold_operating_points.csv`. Optimized rankings use per-model validation-selected thresholds and are subject to validation threshold overfitting.','',
        '### Diagnosis','']
    base=next((r for r in threshold_summary if r['run']=='Vanilla UNet-MS' and r['operating_point']=='standard_0.50'),None)
    std={r['run']+' s'+str(r['seed']):r for r in threshold_summary if r['operating_point']=='standard_0.50'}
    best_forest={r['run']+' s'+str(r['seed']):r for r in threshold_summary if r['operating_point']=='best_forest_f1'}
    mffse_runs=[r for r in threshold_summary if r['run']=='UNet-MFF-SE-MS' and r['operating_point']=='standard_0.50']
    if base:
        for name in ('UNet-MFF-MS s42','UNet-SE-MS s42','UNet-MFF-SE-MS s42','UNet-MFF-SE-MS s123'):
            if name in std:
                r=std[name]
                lines.append(f"At threshold 0.50, **{name}** Forest F1/IoU are {r['f1_forest']:.4f}/{r['iou_forest']:.4f}, versus Vanilla {base['f1_forest']:.4f}/{base['iou_forest']:.4f}.")
    if mffse_runs:
        values=[]
        for r in mffse_runs:
            opt=best_forest.get(r['run']+' s'+str(r['seed']))
            if opt: values.append(f"seed {r['seed']}: threshold {opt['threshold']:.2f}, Forest recall {r['recall_forest']:.4f} to {opt['recall_forest']:.4f}, F1 {r['f1_forest']:.4f} to {opt['f1_forest']:.4f}")
        if values: lines.append('**MFF-SE threshold check:** '+'; '.join(values)+'. A material gain at a lower threshold suggests a decision-threshold component; remaining deficits versus Vanilla at the optimized point indicate a residual model/generalization gap.')
    vanilla_best=next((r for r in best_rows if r['run']=='Vanilla UNet-MS' and r['metric']=='forest_iou'),None)
    se_best=[]
    for model in ('UNet-MFF-MS','UNet-SE-MS','UNet-MFF-SE-MS'):
        r=next((x for x in best_rows if x['run']==model and x['seed']==42 and x['metric']=='forest_iou'),None)
        if r: se_best.append((model,r))
    if vanilla_best:
        s='Logged maxima versus min-loss Vanilla checkpoint: '
        bits=[]
        for model,r in se_best:
            bits.append(f"{model} seed42 maximum Forest IoU {r['best_value']:.4f} at epoch {r['best_epoch']} (min-loss-epoch value {r['value_at_min_val_loss_epoch']:.4f})")
        lines.append(s+'; '.join(bits)+f". Vanilla min-loss Forest IoU is {vanilla_best['value_at_min_val_loss_epoch']:.4f}; see the threshold table for the matched saved-checkpoint threshold comparison.")
    epochs=[r['best_epoch'] for r in best_rows if r['metric'] in ('forest_iou','mean_iou') and r['best_epoch'] is not None]
    if epochs: lines.append(f"**Checkpoint timing:** independently best Forest-IoU and mIoU epochs span {min(epochs)}–{max(epochs)} across the audited runs. Review the per-run epochs in `tensorboard_best_epochs.csv`; minimum-loss selection can miss later metric peaks.")
    if base: lines.append('**Checkpoint criterion:** minimum validation focal loss remains reproducible and matches the frozen protocol, but it does not guarantee maximum Forest IoU or mIoU. For a forest-focused deployment, choose a segmentation metric and threshold before a future training matrix, and save its checkpoint explicitly alongside the loss-selected checkpoint.')
    lines.append('**Confidence:** Vanilla, MFF, and SE have one seed each in this batch; MFF-SE has two. Cross-seed architectural conclusions remain tentative, and seed 2024 was not included.')
    lines += ['',
        '### Checkpoint-selection and TensorBoard audit','',
        'See `tensorboard_best_epochs.csv` for every requested metric’s best logged epoch, optimizer step, exact TensorBoard tag, metric at the minimum-loss epoch, and difference. `checkpoint_selection_comparison.csv` records whether the independently best Forest-IoU / mIoU epoch has a corresponding saved checkpoint. Available saved files are listed per run. Metrics from scalar logs do not imply a checkpoint exists for that epoch.','',
        '`cross_architecture_comparison.csv` compares the scalar metrics recorded at each run’s minimum-loss, maximum-Forest-IoU, and maximum-mIoU epochs. These are logged epoch metrics; they are not predictions from a saved checkpoint unless that epoch matches `model_best.pth` or `model_last.pth`.','',
        'TensorBoard histories and tag names are in `tensorboard_scalar_history.csv`. Missing tags are marked unavailable in the best-epoch table. Validation/training curves are plotted against epochs and optimizer steps in the PNG files.','',
        '### Interpretation limits','',
        'Only the minimum-validation-loss model checkpoint and final `model_last.pth` are saved by this trainer. If an independently best segmentation epoch is neither of those epochs, its predictions cannot be re-evaluated from an epoch checkpoint; its reported metrics are logged scalars only. A threshold sweep diagnoses decision-threshold effects on validation probabilities, but does not establish test-set performance. MFF-SE seed 42 versus 123 is descriptive variation across two seeds; do not treat seed 2024 as represented here. The threshold-optimized metrics are exploratory diagnostics; report the standard 0.50 results as the primary comparison unless an operating threshold is chosen in advance for a later, separate evaluation.','',
        '### Figures','',
        '![Validation metrics by epoch](validation_metrics_by_epoch.png)','',
        '![Validation metrics by optimizer step](validation_metrics_by_step.png)','',
        '![Training and validation curves](train_validation_curves.png)','']
    (outdir/'architecture_diagnostics.md').write_text('\n'.join(lines),encoding='utf-8')


def wait_for_training():
    status_path=ARCH/'suite_status.json'
    while True:
        try: status=json.loads(status_path.read_text(encoding='utf-8'))
        except (FileNotFoundError,json.JSONDecodeError): status={'status':'unknown'}
        (HERE/'scheduler_status.json').write_text(json.dumps({'status':'waiting','training_queue':status,
            'updated_at':time.time()},indent=2),encoding='utf-8')
        if status.get('status')=='completed': break
        if status.get('status') in ('failed','interrupted'):
            raise RuntimeError(f"Training queue ended with status {status}")
        time.sleep(60)
    (HERE/'scheduler_status.json').write_text(json.dumps({'status':'diagnostics_running',
        'training_queue':status,'updated_at':time.time()},indent=2),encoding='utf-8')
    code=subprocess.call([sys.executable,'-u',str(Path(__file__).resolve()),'--run'],cwd=ROOT,
        stdout=(HERE/'diagnostics-console.txt').open('a',encoding='utf-8'),
        stderr=subprocess.STDOUT)
    (HERE/'scheduler_status.json').write_text(json.dumps({'status':'completed' if code==0 else 'failed',
        'exit_code':code,'updated_at':time.time()},indent=2),encoding='utf-8')
    return code


def finalize_existing():
    """Recompute derived columns and publish the report from saved diagnostics."""
    outdir=HERE/'results'
    def read_csv(name):
        with (outdir/name).open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
    threshold_rows=read_csv('threshold_analysis.csv')
    for row in threshold_rows:
        counts=[int(row[k]) for k in ('tn','fp_nonforest_as_forest','fn_forest_as_nonforest','tp')]
        row.update(metrics_from_counts(counts))
    write_csv(outdir/'threshold_analysis.csv',threshold_rows)
    groups={}
    for r in threshold_rows: groups.setdefault((r['run'],int(r['seed'])),[]).append(r)
    operating=[]
    for (name,seed),rows in groups.items():
        rows.sort(key=lambda r:float(r['threshold']))
        for label,key in [('standard_0.50','standard'),('best_forest_f1','f1_forest'),
                          ('best_forest_iou','iou_forest'),('best_mean_iou','mean_iou')]:
            if label=='standard_0.50': selected=next(r for r in rows if abs(float(r['threshold'])-.5)<1e-9)
            else: selected=max(rows,key=lambda r:r[key])
            operating.append({'run':name,'seed':seed,'operating_point':label,
                'threshold':float(selected['threshold']),**{k:selected[k] for k in ('tn','fp_nonforest_as_forest',
                    'fn_forest_as_nonforest','tp','accuracy','precision_non_forest','recall_non_forest',
                    'f1_non_forest','iou_non_forest','precision_forest','recall_forest','f1_forest','iou_forest','mean_iou')}})
    write_csv(outdir/'threshold_operating_points.csv',operating)
    best_rows=read_csv('tensorboard_best_epochs.csv')
    for r in best_rows:
        for k in ('seed','best_epoch','best_step','best_value','value_at_min_val_loss_epoch','difference_best_minus_minloss'):
            if r.get(k) not in ('',None): r[k]=float(r[k])
    selection=read_csv('checkpoint_selection_comparison.csv')
    for r in selection:
        for k in ('seed','minimum_validation_loss_epoch','minimum_validation_loss_step','minimum_validation_loss',
                  'minimum_validation_loss','maximum_forest_iou_epoch','maximum_forest_iou',
                  'maximum_mean_iou_epoch','maximum_mean_iou','best_loss_checkpoint_epoch','last_checkpoint_epoch'):
            if r.get(k) not in ('',None): r[k]=float(r[k])
        for k in ('forest_iou_checkpoint_available','mean_iou_checkpoint_available'):
            r[k]=str(r.get(k,'')).lower()=='true'
    report(outdir,best_rows,selection,operating,[])
    print(f'Final report written to {outdir}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--wait-for-training',action='store_true')
    parser.add_argument('--finalize-existing',action='store_true')
    args=parser.parse_args()
    os.chdir(ROOT)
    if args.wait_for_training:
        raise SystemExit(wait_for_training())
    if args.finalize_existing:
        finalize_existing()
        raise SystemExit(0)
    diagnostic()
