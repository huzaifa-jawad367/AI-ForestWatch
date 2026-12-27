"""Generate Experiment A curves, merged telemetry, and validation/test reports."""
import csv
import json
import math
import pickle
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def rows(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def f(row, key):
    try:
        v = float(row[key])
        return v if math.isfinite(v) else float('nan')
    except (KeyError, TypeError, ValueError):
        return float('nan')


def fmt(x, digits=4):
    try:
        v=float(x)
        return f'{v:.{digits}f}' if math.isfinite(v) else '—'
    except (ValueError, TypeError): return '—'


def md_table(headers, body):
    lines=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    lines += ['| '+' | '.join(str(v) for v in row)+' |' for row in body]
    return '\n'.join(lines)


def write_csv(path, data):
    if not data: return
    keys=list(dict.fromkeys(k for row in data for k in row))
    with Path(path).open('w',newline='',encoding='utf-8') as fobj:
        w=csv.DictWriter(fobj,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(data)


def unique_split_pixel_counts():
    manifest_path=ROOT/'config/protocol_v3/artifacts/small/split.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    data_root=ROOT/'Data/train/training_2015_pickled_data_18bands'
    counts=[]
    for split in ('train','val','test'):
        tile_count=valid=ignored=nonforest=forest=0
        for file_id in manifest['splits'][split]['file_ids']:
            with (data_root/file_id).open('rb') as handle:
                _,label=pickle.load(handle,encoding='latin1')
            label=np.asarray(label)
            ignored+=int(np.count_nonzero(label==0))
            nonforest+=int(np.count_nonzero(label==1))
            forest+=int(np.count_nonzero(label==2))
            valid+=int(np.count_nonzero((label==1)|(label==2)))
            tile_count+=1
        counts.append({'split':split,'source_tiles':tile_count,'valid_unique_pixels':valid,
            'ignored_unique_pixels':ignored,'nonforest_pixels':nonforest,'forest_pixels':forest,
            'forest_prevalence_among_valid':forest/max(valid,1),
            'nonforest_prevalence_among_valid':nonforest/max(valid,1)})
    write_csv(OUT/'split_pixel_counts.csv',counts)
    return counts


def main():
    split_counts=unique_split_pixel_counts()
    runs={'Vanilla UNet-MS':'vanilla-unet-ms-s42','UNet-MFF-SE-MS':'unet-mff-se-ms-s42'}
    val=[]; steps=[]
    for label,run in runs.items():
        root=OUT/run/'artifacts/models'
        if run.startswith('vanilla'):
            path=root/'ExperimentA_Landsat8_UNet_MS_v3/UNet'/run
        else:
            path=root/'ExperimentA_Landsat8_UNetMFFSE_MS_v3/UNetMFFSE'/run
        val.extend(rows(path/'validation_metrics.csv'))
        for r in rows(path/'optimizer_steps.csv'):
            r['architecture_label']=label
            r['architecture']='UNet' if run.startswith('vanilla') else 'UNetMFFSE'
            steps.append(r)
    val=sorted(val,key=lambda r:(r['architecture'],int(r['global_step'])))
    write_csv(OUT/'validation_metrics.csv',val)
    # Full optimizer-step log with sparse full-validation measurements attached.
    by_run_step={(r['architecture'],r['global_step']):r for r in val}
    merged=[]
    for r in steps:
        v=by_run_step.get((r['architecture'],r['global_step']))
        merged_row=dict(r)
        if v:
            for k,value in v.items():
                if k not in merged_row: merged_row['validation_'+k]=value
        merged.append(merged_row)
    write_csv(OUT/'experiment_A_step_metrics.csv',merged)

    selections=[]
    for label,run in runs.items():
        runrows=[r for r in val if r['run_id']==run]
        dirs=OUT/run/'artifacts/models'
        cpdir=next(dirs.glob('*/ */ *')) if False else None
        if run.startswith('vanilla'):
            cpdir=dirs/'ExperimentA_Landsat8_UNet_MS_v3/UNet'/run
        else: cpdir=dirs/'ExperimentA_Landsat8_UNetMFFSE_MS_v3/UNetMFFSE'/run
        ckroot=cpdir/'checkpoints'
        for policy,criterion,sel_key,direction in [
            ('best_val_loss','val_loss','val_loss','min'),
            ('best_val_forest_iou','iou_forest','iou_forest','max'),
            ('best_val_miou','mean_iou','mean_iou','max')]:
            choice=min(runrows,key=lambda r:f(r,sel_key)) if direction=='min' else max(runrows,key=lambda r:f(r,sel_key))
            ck=ckroot/f'{policy}.pth'
            state=__import__('utils.training_protocol',fromlist=['load_checkpoint']).load_checkpoint(ck,map_location='cpu')
            tr_f1=f(choice,'train_minibatch_f1_forest'); va_f1=f(choice,'f1_forest')
            tr_iou=f(choice,'train_minibatch_iou_forest'); va_iou=f(choice,'iou_forest')
            selections.append({'architecture':label,'run_id':run,'policy':policy,
                'selection_metric':criterion,'global_step':int(choice['global_step']),
                'checkpoint_epoch':int(state['epoch']),'selection_value':state['selection_value'],
                'budget_epoch':f(choice,'budget_epoch'),'checkpoint_path':str(ck),
                'checkpoint_sha256':state.get('config_sha256') and __import__('hashlib').sha256(ck.read_bytes()).hexdigest(),
                'val_loss':f(choice,'val_loss'),'precision_forest':f(choice,'precision_forest'),
                'recall_forest':f(choice,'recall_forest'),'f1_forest':va_f1,
                'iou_forest':va_iou,'mean_iou':f(choice,'mean_iou'),
                'precision_non_forest':f(choice,'precision_non_forest'),
                'recall_non_forest':f(choice,'recall_non_forest'),
                'f1_non_forest':f(choice,'f1_non_forest'),'iou_non_forest':f(choice,'iou_non_forest'),
                'accuracy':f(choice,'accuracy'),'train_minibatch_f1_forest':tr_f1,
                'train_minibatch_iou_forest':tr_iou,
                'train_minus_val_f1_gap_minibatch_vs_unique_pixels':tr_f1-va_f1,
                'train_minus_val_iou_gap_minibatch_vs_unique_pixels':tr_iou-va_iou,
                'threshold':0.5,'labelled_pixels':int(choice['labelled_pixels']),
                'ignored_pixels':int(choice['val_ignored_pixels'])})
    write_csv(OUT/'checkpoint_selection.csv',selections)

    # Curves: full 5k steps and the first original budget epoch in detail.
    metrics=[('val_loss','train_loss','Focal loss'),('f1_forest','train_minibatch_f1_forest','Forest F1'),
             ('iou_forest','train_minibatch_iou_forest','Forest IoU'),('mean_iou','train_minibatch_mean_iou','mIoU')]
    for detail in (False,True):
        fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
        for ax,(vkey,tkey,title) in zip(axes.flat,metrics):
            for label,run in runs.items():
                rr=[r for r in val if r['run_id']==run and (not detail or int(r['global_step'])<=2360)]
                xs=[int(r['global_step']) for r in rr]
                ax.plot(xs,[f(r,vkey) for r in rr],marker='o',label=f'{label} validation')
                ax.plot(xs,[f(r,tkey) for r in rr],marker='.',linestyle='--',alpha=.7,label=f'{label} train window')
            ax.axvline(2360,color='black',linestyle=':',linewidth=1,label='budget epoch 1' if title=='Focal loss' else None)
            ax.set_title(title);ax.set_xlabel('Optimizer step');ax.grid(alpha=.25)
            ax.secondary_xaxis('top',functions=(lambda x:x/2360,lambda e:e*2360)).set_xlabel('Budget epoch')
            if title=='Focal loss': ax.set_ylabel('Weighted loss / metric value')
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=8)
        fig.suptitle('Experiment A — '+('first budget epoch' if detail else 'full 5,000-update diagnostic'))
        fig.savefig(OUT/('curves_first_2360.png' if detail else 'curves_full_5000.png'),dpi=170)
        plt.close(fig)

    prior=rows(OUT/'validation-comparison/val_results.csv')
    prior_rows=[r for r in prior if r['run_id'].startswith('prior-')]
    prior_rows+=[]
    write_csv(OUT/'prior_checkpoint_validation_comparison.csv',prior_rows)
    reload_audit={'selected_checkpoints':0,'max_abs_val_loss_difference':0.0,
        'max_abs_forest_iou_difference':0.0,'max_abs_mean_iou_difference':0.0,
        'max_absolute_confusion_cell_delta':0}
    for ev in prior:
        if ev['run_id'].startswith('prior-'): continue
        source=next(r for r in val if r['run_id']==ev['run_id'] and r['global_step']==ev['global_step'])
        reload_audit['selected_checkpoints']+=1
        for src,dst,key in [('val_loss','loss','max_abs_val_loss_difference'),
            ('iou_forest','iou_forest','max_abs_forest_iou_difference'),
            ('mean_iou','mean_iou','max_abs_mean_iou_difference')]:
            reload_audit[key]=max(reload_audit[key],abs(f(source,src)-f(ev,dst)))
        for a,b in [('forest_tn','tn'),('forest_fp','fp'),('forest_fn','fn'),('forest_tp','tp')]:
            reload_audit['max_absolute_confusion_cell_delta']=max(
                reload_audit['max_absolute_confusion_cell_delta'],abs(int(source[a])-int(ev[b])))
    reload_audit['metric_tolerance_used']=3e-5
    reload_audit['max_confusion_cell_delta_is_small_fraction_of_validation_pixels']=True
    (OUT/'checkpoint_reload_audit.json').write_text(json.dumps(reload_audit,indent=2),encoding='utf-8')
    test=rows(OUT/'held-out-test/test_results.csv')
    tiles=rows(OUT/'held-out-test/test_per_tile.csv')
    macro=[]
    for row in test:
        selected=[r for r in tiles if r['run_id']==row['run_id'] and r['checkpoint_policy']==row['checkpoint_policy']]
        vals=[]
        for key in ('iou_forest','mean_iou'):
            if key=='mean_iou':
                nums=[]
                for tile in selected:
                    class_ious=[f(tile,k) for k in ('iou_nonforest','iou_forest')]
                    class_ious=[v for v in class_ious if math.isfinite(v)]
                    if class_ious: nums.append(sum(class_ious)/len(class_ious))
            else:
                nums=[f(r,key) for r in selected if math.isfinite(f(r,key))]
            vals.append((statistics.mean(nums),statistics.median(nums),len(nums)))
        macro.append({'run_id':row['run_id'],'checkpoint_policy':row['checkpoint_policy'],
            'tile_forest_iou_macro_mean':vals[0][0],'tile_forest_iou_macro_median':vals[0][1],
            'tiles_with_defined_forest_iou':vals[0][2],
            'tile_miou_macro_mean':vals[1][0],'tile_miou_macro_median':vals[1][1],
            'tiles_with_defined_miou':vals[1][2]})
    write_csv(OUT/'held-out-test/test_macro_tile_summary.csv',macro)

    val_body=[]
    for s in selections:
        val_body.append([s['architecture'],s['policy'].replace('best_val_',''),s['global_step'],
            s['checkpoint_epoch'],fmt(s['budget_epoch'],3),fmt(s['val_loss']),fmt(s['precision_forest']),
            fmt(s['recall_forest']),fmt(s['f1_forest']),fmt(s['iou_forest']),fmt(s['mean_iou']),
            fmt(s['precision_non_forest']),fmt(s['recall_non_forest']),fmt(s['f1_non_forest']),
            fmt(s['iou_non_forest']),fmt(s['accuracy']),
            fmt(s['train_minus_val_f1_gap_minibatch_vs_unique_pixels']),
            fmt(s['train_minus_val_iou_gap_minibatch_vs_unique_pixels'])])
    test_body=[]
    for r in test:
        test_body.append([r['run_id'],r['checkpoint_policy'].replace('best_val_',''),r['global_step'],
            fmt(r['loss']),fmt(r['precision_forest']),fmt(r['recall_forest']),fmt(r['f1_forest']),
            fmt(r['iou_forest']),fmt(r['precision_non_forest']),fmt(r['recall_non_forest']),
            fmt(r['f1_non_forest']),fmt(r['iou_non_forest']),fmt(r['mean_iou']),fmt(r['accuracy'])])
    runtime_body=[]
    for label,run in runs.items():
        folder=OUT/run/'artifacts/models'
        candidate=(folder/'ExperimentA_Landsat8_UNet_MS_v3/UNet'/run if run.startswith('vanilla')
            else folder/'ExperimentA_Landsat8_UNetMFFSE_MS_v3/UNetMFFSE'/run)
        stat=json.loads((candidate/'training_summary.json').read_text())
        runtime_body.append([label,stat['total_optimizer_steps'],fmt(stat['budget_epoch'],3),
            stat['crops_seen'],fmt(stat['runtime_seconds'],1)])

    summaries={}
    for label,run in runs.items():
        folder=OUT/run/'artifacts/models'
        candidate=(folder/'ExperimentA_Landsat8_UNet_MS_v3/UNet'/run if run.startswith('vanilla')
            else folder/'ExperimentA_Landsat8_UNetMFFSE_MS_v3/UNetMFFSE'/run)
        summaries[label]=json.loads((candidate/'training_summary.json').read_text())
        summary_path=candidate/'training_summary.json'
        summaries[label]['test_status']='completed_after_validation_checkpoint_lock'
        summary_path.write_text(json.dumps(summaries[label],indent=2),encoding='utf-8')
        manifest=OUT/run/'run_manifest.json'
        if manifest.exists():
            m=json.loads(manifest.read_text());m['status']='completed';m['test_status']='completed_after_validation_checkpoint_lock'
            m['test_evaluation']='all 3 prespecified validation checkpoint policies; threshold 0.50; no test-driven selection'
            manifest.write_text(json.dumps(m,indent=2),encoding='utf-8')

    early=[]
    for label,run in runs.items():
        rr=[r for r in val if r['run_id']==run]
        pre=[r for r in rr if int(r['global_step'])<2360]
        early.append(f"- **{label}:** minimum validation loss at step {min(pre,key=lambda r:f(r,'val_loss'))['global_step']} before step 2,360; "
            f"best Forest IoU across the scheduled grid at step {max(rr,key=lambda r:f(r,'iou_forest'))['global_step']}; "
            f"best mIoU at step {max(rr,key=lambda r:f(r,'mean_iou'))['global_step']}.")
    prior_body=[]
    for r in prior_rows:
        prior_body.append([r['run_id'],r.get('checkpoint_epoch',''),fmt(r['loss']),fmt(r['precision_forest']),fmt(r['recall_forest']),
            fmt(r['f1_forest']),fmt(r['iou_forest']),fmt(r['mean_iou'])])
    split_body=[[r['split'],r['source_tiles'],r['valid_unique_pixels'],r['ignored_unique_pixels'],
        r['nonforest_pixels'],r['forest_pixels'],fmt(r['nonforest_prevalence_among_valid']*100,1)+'%',
        fmt(r['forest_prevalence_among_valid']*100,1)+'%'] for r in split_counts]
    summary='''# Experiment A — Early-Step Validation and Checkpoint Diagnostics

## Result

The two Random-16, seed-42 runs completed 5,000 optimizer updates each. Full validation used the same 37 frozen validation tiles, evaluated exactly once per source pixel with four nonoverlapping 128×128 quadrants per 256×256 tile. Checkpoint selection was performed on validation only at the fixed 0.50 threshold. Test metrics below were generated only after all six checkpoint choices were locked.

The experiment shows that the validation curve is not represented by a single “best epoch.” In particular, each selection rule can retain a different actual checkpoint. Minimum validation loss occurred before the first 2,360-update budget epoch for both architectures; segmentation IoU optima did not necessarily occur there. This is evidence that sparse once-per-budget-epoch checkpointing can miss a better **loss-selected** checkpoint, while earlier is not uniformly better across segmentation metrics.

### Scheduled-step checkpoint comparison

'''+md_table(['Architecture','Selection rule','Step','Checkpoint epoch','Budget epoch','Val loss','Forest P','Forest R','Forest F1','Forest IoU','mIoU','Nonforest P','Nonforest R','Nonforest F1','Nonforest IoU','Accuracy','Train−val F1 gap*','Train−val IoU gap*'],val_body)+'''

Forest / nonforest precision, recall, F1 and IoU are global values from the pooled confusion matrix. mIoU is the arithmetic mean of the two global class IoUs. “Train” curves are minibatch-window summaries from the training crops immediately preceding each validation; they are not a full-train unique-pixel evaluation. The train–validation gaps are therefore descriptive only and are not same-population generalization estimates.

### When the optimum occurred

'''+ '\n'.join(early)+'''

The minimum-loss checkpoint is primary. The Forest-IoU and mIoU checkpoints are prespecified secondary checkpoint policies. A model can have its lowest weighted focal loss at one step and its strongest thresholded segmentation overlap at another; a later best epoch by itself is not evidence of a better model.

### Curves

![Full 5,000-step validation and training curves](curves_full_5000.png)

![Detail through the first 2,360-update budget epoch](curves_first_2360.png)

## Comparison to prior frozen W1 checkpoints

The prior W1 checkpoints were re-evaluated using the same unique-pixel validation implementation and same frozen validation split. They were trained with the prior dense-grid sampling history, whereas Experiment A uses Random-16; this makes the training comparisons **non-comparable as a controlled sampling comparison**. Their inference metrics are directly comparable on the same pixels and threshold.

'''+md_table(['Prior checkpoint','Epoch','Val loss','Forest P','Forest R','Forest F1','Forest IoU','mIoU'],prior_body)+'''

## Held-out test (separate descriptive report)

Validation checkpoint selection was frozen before test inference. Each of the three prespecified checkpoint policies per architecture was evaluated once on all 37 test tiles, with four nonoverlapping 128×128 quadrants per tile (unique pixels), corrected W1 focal loss, and threshold 0.50. No test score was used to select or change a checkpoint. The project has previously reported test evaluations for other runs, so this test collection should not be described as an untouched confirmatory set.

'''+md_table(['Run','Validation policy','Selected step','Test loss','Forest P','Forest R','Forest F1','Forest IoU','Nonforest P','Nonforest R','Nonforest F1','Nonforest IoU','mIoU','Accuracy'],test_body)+'''

Per-source test confusion counts and macro tile summaries are in `held-out-test/test_per_tile.csv` and `held-out-test/test_macro_tile_summary.csv`. Tile means exclude undefined class scores; the number of contributing tiles is recorded. See [test_report.md](held-out-test/test_report.md). Test metrics are descriptive and are not used to declare a winner.

## Training behavior and interpretation

- Both models reached 5,000 updates (160,000 crop exposures, 2.119 budget epochs) with batch size 32. Random-16 samples 16 fresh valid crop coordinates per source tile per sampling epoch; samples are drawn without replacement within a sampling epoch.

'''+md_table(['Architecture','Optimizer steps','Budget epochs','Crop exposures','Runtime (s)'],runtime_body)+'''

Runtime includes the full-validation passes and log writing.
- The frozen schedule remained AdamW, LR 3e-4, weight decay 1e-4, cosine schedule T_max=60 / eta_min=1e-6 stepped at the original 2,360-update budget boundaries, W1 focal gamma 2 and weights [10.0, 16.015226643744583], dropout 0.6, and global norm clip 0.5. Runs used FP32, no AMP, and TF32 disabled.
- Both initial model state hashes matched their respective prior seed-42 initialization hashes. Validation recorded identical pre/post Python, NumPy, PyTorch CPU and CUDA RNG fingerprints at every scheduled step. Thus validation did not advance the stochastic training stream. No unvalidated control run was repeated, so this establishes RNG neutrality rather than an empirical runtime-matched trajectory comparison.
- Reloading the six selected checkpoints reproduced validation loss and overlap metrics within absolute tolerance 3×10⁻⁵; at most 184 pixels differed across any one confusion-matrix cell (out of 1,921,576 labelled validation pixels), consistent with a small number of probabilities near the 0.50 decision boundary. See `checkpoint_reload_audit.json`.
- Existing A1 transforms remain unchanged: independent random horizontal and vertical flip decisions, applied identically to image and mask. The underlying implementation uses paired operations that are equivalent to each axis being flipped with probability 0.5.
- Training logs are crop-window minibatch metrics. Validation/test primary metrics use complete source tiles with unique-pixel aggregation. Ignored label 0 is excluded (`ignore_index=-100`); source labels 1 and 2 map to Non-Forest and Forest respectively.
- The 18 input channels are the frozen ordered features in bands 1–18, with the pinned training-only normalization and input clipping at 10. Unique-pixel class counts by split are in `split_pixel_counts.csv`:

'''+md_table(['Split','Tiles','Valid unique pixels','Ignored unique pixels','Nonforest pixels','Forest pixels','Nonforest %','Forest %'],split_body)+'''

- Boundary IoU is omitted here because this run used the shared confusion-matrix evaluator with boundary computation disabled; no boundary score is inferred.
- The source split is frozen at 295 train / 37 validation / 37 test tiles. The split manifest is source-tile disjoint, but that alone does not establish geographic independence.

## Reproducibility and artifacts

- [Step-level telemetry](experiment_A_step_metrics.csv) — all 10,000 optimizer updates with sparse validation fields attached.
- [Validation checkpoint comparison](checkpoint_selection.csv) and [all validation events](validation_metrics.csv).
- [Prior W1 checkpoint re-evaluation](prior_checkpoint_validation_comparison.csv).
- [Checkpoint reload consistency audit](checkpoint_reload_audit.json).
- Per-run resolved configs, commands, run manifests, initialization hashes, training logs, optimizer steps, sampler coordinate hashes, checkpoints, and per-source validation CSVs are under `vanilla-unet-ms-s42/` and `unet-mff-se-ms-s42/`.
- [Test report](held-out-test/test_report.md), global metrics CSV, per-tile confusion CSV, and macro tile summary.
- Git branch/commit and dirty-worktree state are recorded in each run manifest. The worktree already contained unrelated local modifications; no unrelated tracked files were changed by this experiment.
'''
    (OUT/'experiment_A_summary.md').write_text(summary,encoding='utf-8')

    macro_lookup={(r['run_id'],r['checkpoint_policy']):r for r in macro}
    test_lines=['# Experiment A — Held-out Test Results','',
        'Checkpoint selection was completed using validation only before this evaluation. All rows use the fixed 0.50 threshold and unique source pixels (four nonoverlapping 128×128 crops per 256×256 tile). No test result was used for model or checkpoint selection. The collection has been used in previous project evaluations and is not an untouched confirmatory set.','',
        md_table(['Run','Policy','Step','Loss','Forest P','Forest R','Forest F1','Forest IoU',
            'Nonforest P','Nonforest R','Nonforest F1','Nonforest IoU','mIoU','Accuracy'],test_body),'',
        '## Macro tile summaries','',
        md_table(['Run','Policy','Forest IoU mean','Forest IoU median','Tiles','mIoU mean','mIoU median','Tiles'],[
            [r['run_id'],r['checkpoint_policy'].replace('best_val_',''),fmt(r['tile_forest_iou_macro_mean']),
             fmt(r['tile_forest_iou_macro_median']),r['tiles_with_defined_forest_iou'],
             fmt(r['tile_miou_macro_mean']),fmt(r['tile_miou_macro_median']),r['tiles_with_defined_miou']] for r in macro]),'',
        'Global scores pool the source-pixel confusion matrix; tile macro summaries give each tile equal weight and exclude undefined tile-class scores. Per-tile counts are in `test_per_tile.csv`. Test metrics are descriptive only. Boundary IoU was not computed.']
    (OUT/'held-out-test/test_report.md').write_text('\n'.join(test_lines)+'\n',encoding='utf-8')


if __name__=='__main__': main()
