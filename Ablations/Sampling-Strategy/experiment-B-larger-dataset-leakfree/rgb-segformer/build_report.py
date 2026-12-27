"""Descriptive reporting only; never chooses hyperparameters from test scores."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
EXP=HERE.parent


def read(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig',newline=''))) if path.exists() else []


def save(path,data):
    if not data:return
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


def build():
    results=[]
    for path in sorted((HERE/'jobs').glob('*/result.json')):
        results.append(json.loads(path.read_text()))
    aggregate=[]
    for path in [EXP/'diagnostics/train_eval.csv',EXP/'diagnostics/checkpoint_policy_validation.csv']:
        for r in read(path):
            if r['policy']=='best_val_loss':
                aggregate.append(dict(modality='MS',architecture=r['architecture'],seed=int(r['seed']),split=r['split'],
                    run_id=r['run_id'],epoch=float(r['epoch']),**{k:float(r[k]) for k in ('loss','accuracy','precision_forest','recall_forest','f1_forest','iou_forest','precision_nonforest','recall_nonforest','f1_nonforest','iou_nonforest','miou')}))
    for r in read(EXP/'final-test/experiment_B_final_test_results.csv'):
        aggregate.append(dict(modality='MS',architecture=r['architecture'],seed=int(r['seed']),split='test',run_id=r['run_id'],epoch=float(r['selection_budget_epoch']),
            **{k:float(r['test_loss'] if k=='loss' else r[k]) for k in ('loss','accuracy','precision_forest','recall_forest','f1_forest','iou_forest','precision_nonforest','recall_nonforest','f1_nonforest','iou_nonforest','miou')}))
    for item in results:
        for r in item['metrics']:
            aggregate.append(dict(modality=item['modality'],architecture=item['architecture'],seed=item['seed'],split=r['split'],run_id=r['run_id'],epoch=float(r['epoch']),
                **{k:float(r[k]) for k in ('loss','accuracy','precision_forest','recall_forest','f1_forest','iou_forest','precision_nonforest','recall_nonforest','f1_nonforest','iou_nonforest','miou')}))
        directory=HERE/'jobs'/item['run_id']
        cfg=json.loads((directory/'config.json').read_text())
        model_dir=directory/'artifacts/models'/cfg['name']/cfg['arch']['type']/item['run_id']
        history=read(model_dir/'validation_metrics.csv')
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,metric in zip(axes,('val_loss','iou_forest','recall_forest')):
            ax.plot([float(r['budget_epoch']) for r in history],[float(r[metric]) for r in history])
            ax.set_xlabel('Training epoch (465 optimizer updates)');ax.set_ylabel(metric);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(directory/'convergence.png',dpi=140);plt.close(fig)
    save(HERE/'comparison.csv',aggregate)
    lines=['# Experiment B: RGB reproduction and SegFormer B3', '',
        'Scope: UNet, UNet+SE, UNet+MFF+SE and SegFormer B3 in RGB and 18-channel MS, seeds 42/123/2024. Reuse the nine original MS UNet-family runs; train 15 additional runs sequentially. SegFormer RGB seed 42 is first after the existing architecture-improvement queue finishes.', '',
        'Frozen sources: 929 train / 116 validation / 117 test from `temp_split_seed42_leakfree`. RGB is bands 4/3/2 in that order; MS is bands 1–18. Use the existing train-only normalization statistics, subselected by channel. All models retain Random-16/A1 paired flips, batch 32, corrected W1 focal gamma 2, unknown masking, clipping 0.5, FP32, maximum 60 full training epochs (27,900 updates), patience 10, validation every 465 updates, and minimum validation-loss checkpoint selection. Evaluation covers each complete source tile once through four non-overlapping 128×128 quadrants at threshold 0.5.', '',
        'Architecture-specific recipe: UNets retain AdamW 3e-4 / weight decay 1e-4 / cosine decay / dropout 0.6. SegFormer uses the repository’s predefined AdamW 6e-5 / weight decay 0.01 / 5% warmup + linear polynomial decay per optimizer update, pretrained ImageNet MiT-B3 and its native regularization. This compares architecture-specific training recipes, not an architecture-only causal ablation. SegFormer’s RGB input projection retains pretrained weights; its 18-channel projection is reinitialized by the existing model wrapper. Decoder starts from scratch in both modalities. Pretrained revision and file hashes are pinned in [pretrained.json](pretrained.json).', '',
        'Test reporting occurs only after a run has stopped and its validation-selected checkpoint is locked. Test metrics never choose LR, augmentation, architecture variants, thresholds or checkpoint policies. F1 and Dice coincide for binary classwise hard predictions. All accuracy figures below are test accuracy.', '',
        f'New runs completed: {len(results)}/15. Live process information: [status.json](status.json).', '',
        '## Test comparison by seed', '',
        '| Input | Model | Seed | Accuracy % | Forest P | Forest R | Forest F1/Dice | Forest IoU | Nonforest P | Nonforest R | Nonforest F1/Dice | Nonforest IoU | mIoU |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    keys=('precision_forest','recall_forest','f1_forest','iou_forest','precision_nonforest','recall_nonforest','f1_nonforest','iou_nonforest','miou')
    tests=[r for r in aggregate if r['split']=='test']
    for r in sorted(tests,key=lambda r:(r['modality'],r['architecture'],r['seed'])):
        lines.append(f"| {r['modality']} | {r['architecture']} | {r['seed']} | {100*r['accuracy']:.2f} | "+' | '.join(f'{r[k]:.4f}' for k in keys)+' |')
    lines+=['','## Test mean ± sample standard deviation','','| Input | Model | Seeds complete | Accuracy % | Forest F1 | Forest IoU | Forest recall | mIoU |','| --- | --- | --- | --- | --- | --- | --- | --- |']
    for modality,architecture in sorted(set((r['modality'],r['architecture']) for r in tests)):
        group=[r for r in tests if r['modality']==modality and r['architecture']==architecture]
        cells=[]
        for key in ('accuracy','f1_forest','iou_forest','recall_forest','miou'):
            values=np.array([r[key] for r in group])*(100 if key=='accuracy' else 1)
            cells.append(f'{values.mean():.4f} ± {values.std(ddof=1):.4f}' if len(values)>1 else f'{values.mean():.4f} (one seed)')
        lines.append(f'| {modality} | {architecture} | {len(group)}/3 | '+' | '.join(cells)+' |')
    lines+=['','## Evaluation-mode train/validation diagnostics','','| Input | Model | Seed | Selected epoch | Train loss | Val loss | Train Forest F1 | Val Forest F1 | F1 gap |','| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for val in [r for r in aggregate if r['split']=='val']:
        training=next((r for r in aggregate if r['run_id']==val['run_id'] and r['split']=='train'),None)
        if training:
            lines.append(f"| {val['modality']} | {val['architecture']} | {val['seed']} | {val['epoch']:.0f} | {training['loss']:.5f} | {val['loss']:.5f} | {training['f1_forest']:.4f} | {val['f1_forest']:.4f} | {training['f1_forest']-val['f1_forest']:.4f} |")
    lines+=['','## Saved checkpoint policies on validation','','Exploratory comparisons only; primary selection remains minimum validation loss. No alternative checkpoint is evaluated on test.','','| Input | Model | Seed | Policy | Epoch | Val loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |','| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for item in results:
        for r in item['checkpoint_policies']:
            lines.append(f"| {item['modality']} | {item['architecture']} | {item['seed']} | {r['policy']} | {r['epoch']:.0f} | "+' | '.join(f'{r[k]:.4f}' for k in ('loss','precision_forest','recall_forest','f1_forest','iou_forest','miou'))+' |')
    lines+=['','## Run duration and selected checkpoint','','| Input | Model | Seed | Best epoch | Best step | Stop epoch | Total updates | Runtime minutes |','| --- | --- | --- | --- | --- | --- | --- | --- |']
    for item in results:
        s=item['summary'];selected=s['best_checkpoints']['best_val_loss']
        val=next(r for r in item['metrics'] if r['split']=='val')
        lines.append(f"| {item['modality']} | {item['architecture']} | {item['seed']} | {val['epoch']:.0f} | {val['step']} | {s['budget_epoch']:.0f} | {s['total_optimizer_steps']} | {s['runtime_seconds']/60:.1f} |")
    lines+=['','## Artifacts and diagnostics','','Each new run saves its resolved config, initialization hash, checkpoints, TensorBoard train/validation metrics, training step logs, source exposure history, convergence figure, evaluation-mode train/val/test metrics, validation checkpoint-policy comparison, per-tile metrics and descriptive PR curves. [Shared validation errors and PR figures](DIAGNOSTICS.md) update as models complete. The original [MS diagnostics](../diagnostics/REPORT.md) remain intact.','']
    for item in results:
        name=item['run_id']
        lines.extend([f'### {name}', '',f'[Metrics](jobs/{name}/metrics.csv) · [Validation checkpoint policies](jobs/{name}/checkpoint_policies.csv) · [Config](jobs/{name}/config.json)', '',f'![Validation convergence](jobs/{name}/convergence.png)',''])
    (HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    from diagnostics_report import build_diagnostics
    build_diagnostics(results)


if __name__=='__main__': build()
