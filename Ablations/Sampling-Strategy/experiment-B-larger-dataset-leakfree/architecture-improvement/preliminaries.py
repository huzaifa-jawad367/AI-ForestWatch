"""Read-only source audit, tiny-set fitting, and validation-only PR analysis."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pickle
import re
import time
from pathlib import Path

from common import *
from models import build_model, architecture
from utils import encode_segmentation_target


def load_pickle(name):
    path = ROOT / 'Data/AI_ForestWatch/Forest-Dataset/pickle_data' / name
    return pickle.loads(path.read_bytes(), encoding='latin1')


def baseline_tiles(split, seed=42):
    return rows(EXP / 'diagnostics/per-tile' / f'vanilla-unet-ms-s{seed}_{split}_best_val_loss.csv')


def source_metadata(path):
    import tifffile
    with tifffile.TiffFile(path) as tf:
        p = tf.pages[0]
        scale = p.tags.get(33550); tie = p.tags.get(33922)
        meta = p.tags.get(42112)
        return dict(path=str(path.relative_to(ROOT)), width=p.imagewidth, height=p.imagelength,
                    shape=list(tf.series[0].shape), axes=tf.series[0].axes,
                    pixel_scale=list(scale.value) if scale else None,
                    tiepoint=list(tie.value) if tie else None,
                    band_descriptions=re.findall(r'role="description">(.*?)</Item>', meta.value) if meta else [],
                    acquisition_date='not established; filename year 2015 is not an acquisition date',
                    sha256=sha256_file(path))


def audit():
    state('running', 'read-only source and regional audit')
    cfg, manifest, _ = protocol()
    data_root = ROOT / 'Data/AI_ForestWatch/Forest-Dataset'
    source_root = data_root / 'all_billion_tree_regions/landsat-8/train_data'
    audit_dir = HERE / 'audit'; audit_dir.mkdir(exist_ok=True)
    metadata, matches, spectral, selection = [], [], [], []
    selected = []
    for split in ('train', 'val'):
        existing = baseline_tiles(split)
        for prefix in ('karak', 'hangu', 'kohistan'):
            group = [r for r in existing if region(r['source_id']) == prefix]
            group.sort(key=lambda r: float(r['f1_forest']) if math.isfinite(float(r['f1_forest'])) else 0)
            if split == 'train':
                picks = [group[0], group[len(group)//2]]
            else:
                picks = group if prefix != 'kohistan' else [group[i] for i in np.linspace(0,len(group)-1,6,dtype=int)]
            for r in picks:
                selection.append(dict(split=split, region=prefix, source_id=r['source_id'], baseline_f1=r['f1_forest'], selection='training worst/median or complete difficult validation group; Kohistan stratified F1 control'))
                selected.append((split, r['source_id']))
            for r in group:
                image, label = load_pickle(r['source_id'])
                raw = image.astype(np.float32)
                valid = np.isin(label, [1,2])
                green, swir, red, nir = raw[:,:,2], raw[:,:,5], raw[:,:,3], raw[:,:,4]
                ndvi = (nir-red)/(nir+red+1e-7)
                ndsi = (green-swir)/(green+swir+1e-7)
                visible = raw[:,:,1:4].mean(2)
                for cls in (1,2):
                    mask = valid & (label == cls)
                    spectral.append(dict(split=split,region=prefix,source_id=r['source_id'],label=cls,pixels=int(mask.sum()),
                        mean_ndvi=float(ndvi[mask].mean()) if mask.any() else float('nan'),
                        mean_visible=float(visible[mask].mean()) if mask.any() else float('nan'),
                        snowlike_pixels=int((mask & (ndsi>.4) & (green>.1)).sum()),
                        bright_pixels=int((mask & (visible>.3)).sum()),
                        dark_pixels=int((mask & (visible<.06)).sum())))
            # Metadata and provenance checks are restricted to these source groups.
            if split != 'train':
                continue
            image_path = source_root / f'landsat8_2015_region_{prefix}.tif'
            fnf_path = source_root / f'fnf_self_2015_region_{prefix}.tif'
            image_meta, fnf_meta = source_metadata(image_path), source_metadata(fnf_path)
            same_origin = image_meta['tiepoint'] == fnf_meta['tiepoint']
            metadata.append(dict(region=prefix, imagery=image_meta, available_fnf=fnf_meta,
                                 available_fnf_origin_matches_imagery=same_origin,
                                 fnf_is_training_ground_truth='not established; historical generator points to missing GroundTruth/{region}_2015.tif'))
            try:
                import tifffile
                from PIL import Image
                src = tifffile.imread(image_path)
                fnf = tifffile.imread(fnf_path)
                if src.ndim != 3 or src.shape[-1] < 11:
                    raise ValueError(f'Unexpected source shape {src.shape}')
                fnf_resized = np.asarray(Image.fromarray(fnf.astype(np.float32)).resize((src.shape[1],src.shape[0]), Image.Resampling.NEAREST))
                fingerprints = {}
                for rr in range(0, src.shape[0]-255, 256):
                    for cc in range(0,src.shape[1]-255,256):
                        a = np.nan_to_num(src[rr:rr+256,cc:cc+256,0]).astype(np.float32)
                        digest = hashlib.sha256(a.tobytes()).hexdigest()
                        fingerprints.setdefault(digest,[]).append((rr,cc))
                for sp, name in selected:
                    if region(name) != prefix:
                        continue
                    image, label = load_pickle(name)
                    digest = hashlib.sha256(np.nan_to_num(image[:,:,0]).astype(np.float32).tobytes()).hexdigest()
                    candidates = fingerprints.get(digest,[])
                    verified = [(rr,cc) for rr,cc in candidates if np.array_equal(np.nan_to_num(src[rr:rr+256,cc:cc+256,:11]).astype(np.float32), np.nan_to_num(image[:,:,:11]).astype(np.float32))]
                    item = dict(source_id=name, split=sp, imagery_matches=len(verified), source_locations=verified)
                    if len(verified)==1:
                        rr,cc=verified[0]
                        candidate = fnf_resized[rr:rr+256,cc:cc+256]
                        item['available_fnf_fraction_equal_to_pickle_mask'] = float((candidate == label).mean())
                        item['available_fnf_exact_mask_match'] = bool(np.array_equal(candidate,label))
                    matches.append(item)
                metadata[-1]['available_fnf_values'] = np.unique(fnf).tolist()[:30]
                del src, fnf, fnf_resized
                gc.collect()
            except Exception as exc:
                metadata[-1]['pixel_provenance_check_unavailable'] = f'{type(exc).__name__}: {exc}'
    # Complete prefix counts and metrics, averaged over seeds after pooling pixels per prefix.
    grouped = []
    for seed in (42,123,2024):
        for split in ('train','val'):
            data = baseline_tiles(split,seed)
            for prefix in sorted({region(r['source_id']) for r in data}):
                g=[r for r in data if region(r['source_id'])==prefix]
                counts=[sum(int(r[k]) for r in g) for k in ('forest_tn','forest_fp','forest_fn','forest_tp')]
                grouped.append(dict(seed=seed,split=split,region=prefix,tiles=len(g),**per_class_metrics(counts)))
    write_rows(audit_dir/'regional_metrics.csv',grouped)
    write_rows(audit_dir/'spectral_proxies.csv',spectral)
    write_rows(audit_dir/'selected_sources.csv',selection)
    atomic_json(audit_dir/'source_metadata.json',metadata)
    atomic_json(audit_dir/'source_pixel_provenance.json',matches)
    # Training-only selection for the fitting diagnostic: two Karak, two Hangu, four Kohistan.
    tiny=[]
    for prefix,n in [('karak',2),('hangu',2),('kohistan',4)]:
        g=[r for r in baseline_tiles('train') if region(r['source_id'])==prefix and int(r['forest_tp'])+int(r['forest_fn'])>512 and int(r['forest_tn'])+int(r['forest_fp'])>512]
        g.sort(key=lambda r:float(r['f1_forest']))
        tiny += [g[i]['source_id'] for i in np.linspace(0,len(g)-1,n,dtype=int)]
    atomic_json(HERE/'tiny_sources.json',dict(source_ids=tiny,split='train',quadrants_per_source=4,total_crops=32,selection='training-only F1-stratified difficult and successful region examples',source_sha256={n:sha256_file(data_root/'pickle_data'/n) for n in tiny}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    maps=np.load(EXP/'diagnostics/maps/vanilla-unet-ms-s42_val_best_val_loss.npz')
    val_index={str(n):i for i,n in enumerate(maps['source_ids'])}
    for page,start in enumerate(range(0,len(selected),3),1):
        batch=selected[start:start+3]
        fig,axes=plt.subplots(len(batch),4,figsize=(13,3.6*len(batch)),squeeze=False)
        for row,(split,name) in enumerate(batch):
            image,label=load_pickle(name)
            rgb=image[:,:,[3,2,1]].astype(float)
            for k in range(3):
                lo,hi=np.percentile(rgb[:,:,k],[2,98]);rgb[:,:,k]=np.clip((rgb[:,:,k]-lo)/max(hi-lo,1e-8),0,1)
            ndvi=(image[:,:,4]-image[:,:,3])/(image[:,:,4]+image[:,:,3]+1e-7)
            gt=np.zeros((256,256,3));gt[label==1]=.6;gt[label==2]=[0,.65,.1]
            err=gt.copy()
            if split=='val':
                pred=maps['probability'][val_index[name]]>=.5
                err[(label==2)&~pred]=[.1,.3,1];err[(label==1)&pred]=[1,.1,.1]
            for col,(array,title) in enumerate(zip([rgb,gt,ndvi,err],['RGB 4/3/2','Stored mask: green forest, gray nonforest','NDVI (display only)','Val errors: blue FN / red FP; train = mask'])):
                axes[row,col].imshow(array,cmap='RdYlGn' if col==2 else None,vmin=-1 if col==2 else None,vmax=1 if col==2 else None);axes[row,col].axis('off');axes[row,col].set_title(title,fontsize=8)
            axes[row,0].text(0,-.06,split+': '+name,transform=axes[row,0].transAxes,fontsize=8)
        fig.tight_layout();fig.savefig(audit_dir/f'panels_{page}.png',dpi=130);plt.close(fig)
    lines=['## Source, mask, and regional audit','',
        'All original files and the frozen split are unchanged. The generator in `base/datagen.py` resizes the label array to imagery dimensions using nearest-neighbor interpolation; it does not verify or reproject geospatial transforms. The historical generator references `GroundTruth/{region}_2015.tif`, which is not present in this workspace. Available `fnf_self` files are therefore treated as unverified references, not automatically as training ground truth.','',
        'Metadata confirm mismatched available FNF origins for Karak/Hangu and matching origins for Kohistan. This finding does not by itself establish that the actual pickle masks were misregistered. Pixel provenance attempts and metadata limitations are recorded below. Exact acquisition dates cannot be established from the year in a filename; no seasonal alignment is claimed.','',
        '| Region | Split | Sources | Mean Forest F1 across seeds | Mean Forest recall |','| --- | --- | ---: | ---: | ---: |']
    for prefix in ('karak','hangu','kohat','kohistan'):
        for split in ('train','val'):
            g=[r for r in grouped if r['region']==prefix and r['split']==split]
            lines.append(f"| {prefix} | {split} | {g[0]['tiles']} | {np.mean([r['f1_forest'] for r in g]):.4f} | {np.mean([r['recall_forest'] for r in g]):.4f} |")
    lines += ['', 'Spectral snowlike/bright/dark measures are heuristics, not validated QA flags or proof of label errors. Unknown-mask text is excluded from supervised metrics. Karak has a large within-prefix train/validation gap; Hangu has low fitting scores on both populations. Filename groups are not verified independent geographic holdouts.','',
        '[Source metadata](audit/source_metadata.json), [pixel provenance](audit/source_pixel_provenance.json), [regional metrics](audit/regional_metrics.csv), [spectral proxies](audit/spectral_proxies.csv), [audit selection](audit/selected_sources.csv).','']
    lines += [f'![Audit examples {i}](audit/panels_{i}.png)\n' for i in range(1,math.ceil(len(selected)/3)+1)]
    (HERE/'audit.md').write_text('\n'.join(lines),encoding='utf-8')
    state('running','audit complete; tiny-data fitting next')


def tiny_fit():
    from base import BaseTrainDataset
    from torchvision.transforms import ToTensor
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter
    selected=read_json(HERE/'tiny_sources.json')['source_ids']
    cfg,manifest,norm=protocol()
    paths=[str(ROOT/'Data/AI_ForestWatch/Forest-Dataset/pickle_data'/n) for n in selected]
    coords=[(p,r,c) for p in paths for r in (0,128) for c in (0,128)]
    dataset=BaseTrainDataset(paths,None,128,128,list(range(1,19)),2,True,mode='test',transforms=ToTensor(),frozen_samples=coords,normalization=norm,input_clip=10)
    data,raw=next(iter(DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0)))
    device=torch.device('cuda')
    x=data.to(device);target,_=encode_segmentation_target(raw.to(device),mask_unknown_labels=True,unknown_label=0,ignore_index=-100,num_classes=2)
    w=torch.tensor(cfg['protocol_ablation']['class_weights'],device=device)
    tiny_dir=HERE/'tiny-fit';tiny_dir.mkdir(exist_ok=True)
    summaries=[]
    for name,args in [('vanilla',architecture()),('stock-mffse',architecture(mff=True,se=True,decoder=True))]:
        state('running',f'tiny fitting {name}')
        fix_seed(42);args['dropout_p']=0.0
        model=build_model(**args).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0)
        initial={k:p.detach().cpu().clone() for k,p in model.named_parameters() if k in ('encoder_1.conv1.weight','binary_last_conv.weight')}
        writer=SummaryWriter(str(tiny_dir/name/'tensorboard_logs'))
        history=[];gradients=[];start=time.perf_counter();best=0
        for step in range(1,1501):
            model.train();optimizer.zero_grad(set_to_none=True)
            logits,prob=model(x);num,den,*_=focal_parts(logits,target,w);loss=num/den
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite tiny-fit loss')
            loss.backward()
            if step in (1,50,200,500,1000,1500):
                for prefix in ('encoder_1','encoder_4','mff1','mff4','decoder_1','binary_last_conv'):
                    ps=[p for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None]
                    gradients.append(dict(step=step,module=prefix,gradient_l2=float(sum(p.grad.detach().double().square().sum().item() for p in ps)**.5),parameter_count=sum(p.numel() for p in ps)))
            norm_pre=torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
            if step%25==0 or step==1:
                model.eval()
                with torch.inference_mode():
                    logits,prob=model(x);n,d,*_=focal_parts(logits,target,w)
                    valid=target!=-100;pred=(prob[:,1]>=.5).long()
                    c=torch.bincount(target[valid]*2+pred[valid],minlength=4).cpu().tolist()
                    metric=per_class_metrics(c)
                r=dict(step=step,training_loss=float(loss.item()),eval_loss=float((n/d).item()),gradient_norm=float(norm_pre),elapsed_seconds=time.perf_counter()-start,**metric)
                history.append(r);write_rows(tiny_dir/name/'history.csv',history)
                for key in ('eval_loss','training_loss','iou_forest','f1_forest','recall_forest'):
                    writer.add_scalar(key,r[key],step)
                writer.flush()
                print(f'Tiny {name} step {step}: eval IoU {metric["iou_forest"]:.4f}, F1 {metric["f1_forest"]:.4f}',flush=True)
                best=max(best,metric['iou_forest'])
                if metric['iou_forest']>=.97:
                    break
        deltas={k:float((dict(model.named_parameters())[k].detach().cpu()-p).abs().mean()) for k,p in initial.items()}
        torch.save(dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),architecture=args,step=step,source_ids=selected),tiny_dir/name/'last.pth')
        write_rows(tiny_dir/name/'gradient_audit.csv',gradients)
        summaries.append(dict(model=name,steps=step,best_forest_iou=best,final_forest_iou=metric['iou_forest'],final_forest_f1=metric['f1_forest'],fitted_to_target=best>=.97,runtime_seconds=time.perf_counter()-start,weight_mean_abs_changes=deltas))
        atomic_json(tiny_dir/'summary.json',summaries)
        writer.close();del optimizer,model;gc.collect();torch.cuda.empty_cache()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for s in summaries:
        data=rows(tiny_dir/s['model']/'history.csv')
        for ax,key in zip(axes,('eval_loss','iou_forest')):
            ax.plot([int(r['step']) for r in data],[float(r[key]) for r in data],label=s['model']);ax.set_xlabel('Optimizer steps');ax.set_ylabel(key);ax.legend(loc='best');ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(tiny_dir/'curves.png',dpi=150);plt.close(fig)
    lines=['## Tiny-data fitting diagnostic','',
           'Eight training-only source tiles (two Karak, two Hangu, four Kohistan), evaluated as 32 fixed nonoverlapping crops. No augmentation, dropout 0, AdamW weight decay 0, LR 3e-4, no scheduler, W1 focal loss, clipping 0.5, FP32. This is an intentional fitting diagnostic, not a protocol performance ablation. Success target: Forest IoU >= 0.97 within 1,500 full-batch updates. Success does not validate label correctness.','',
           '| Model | Steps | Best training IoU | Final training F1 | Target reached |','| --- | ---: | ---: | ---: | --- |']
    for s in summaries:lines.append(f"| {s['model']} | {s['steps']} | {s['best_forest_iou']:.4f} | {s['final_forest_f1']:.4f} | {s['fitted_to_target']} |")
    lines += ['', '![Tiny fitting curves](tiny-fit/curves.png)','', '[Selected training sources](tiny_sources.json), [fitting summary](tiny-fit/summary.json). Per-module gradients and actual weight changes are retained.','']
    (HERE/'tiny_fit.md').write_text('\n'.join(lines),encoding='utf-8')
    state('running','tiny fitting complete; validation PR next')


def pr_analysis():
    state('running','validation precision-recall operating points')
    output=HERE/'pr';output.mkdir(exist_ok=True)
    summary=[];curves={}
    for job in read_json(EXP/'queued_jobs.json')['jobs']:
        z=np.load(EXP/'diagnostics/maps'/f"{job['run_id']}_val_best_val_loss.npz")
        target,prob,names=z['target'],z['probability'],z['source_ids']
        for prefix in ('all','karak','hangu','kohistan'):
            indices=np.arange(len(names)) if prefix=='all' else np.array([i for i,n in enumerate(names) if region(str(n))==prefix])
            y=target[indices];p=prob[indices];valid=y!=255;y=y[valid];p=p[valid]
            curve=[]
            for threshold in np.linspace(.01,.99,99):
                pred=p>=threshold
                c=[int(((y==0)&~pred).sum()),int(((y==0)&pred).sum()),int(((y==1)&~pred).sum()),int(((y==1)&pred).sum())]
                curve.append(dict(threshold=float(threshold),**per_class_metrics(c)))
            best=max(curve,key=lambda r:r['f1_forest'] if math.isfinite(r['f1_forest']) else -1)
            eligible=[r for r in curve if r['recall_forest']>=.80 and math.isfinite(r['precision_forest'])]
            recall_choice=max(eligible,key=lambda r:r['precision_forest']) if eligible else None
            fixed=curve[49]
            summary.append(dict(run_id=job['run_id'],seed=job['seed'],architecture=job['architecture'],group=prefix,sources=len(indices),
                fixed_f1=fixed['f1_forest'],fixed_precision=fixed['precision_forest'],fixed_recall=fixed['recall_forest'],
                best_f1=best['f1_forest'],best_f1_threshold=best['threshold'],best_f1_precision=best['precision_forest'],best_f1_recall=best['recall_forest'],
                recall80_threshold=recall_choice['threshold'] if recall_choice else None,recall80_precision=recall_choice['precision_forest'] if recall_choice else None))
            write_rows(output/f"{job['run_id']}_{prefix}.csv",curve)
            if job['seed']==42:curves[(job['architecture'],prefix)]=curve
    write_rows(output/'operating_points.csv',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(17,4))
    for ax,prefix in zip(axes,('all','karak','hangu','kohistan')):
        for arch in ('UNet','UNetSE','UNetMFFSE'):
            c=curves[(arch,prefix)];ax.plot([r['recall_forest'] for r in c],[r['precision_forest'] for r in c],label=arch)
            r=c[49];ax.scatter([r['recall_forest']],[r['precision_forest']],s=20)
        ax.set_title(prefix+' validation; seed 42');ax.set_xlabel('Forest recall');ax.set_ylabel('Forest precision');ax.grid(alpha=.2);ax.legend(fontsize=7);ax.set_xlim(0,1);ax.set_ylim(0,1)
    fig.tight_layout();fig.savefig(output/'validation_pr.png',dpi=160);plt.close(fig)
    lines=['## Validation precision-recall trade-offs','',
           'Thresholds 0.01 through 0.99 are explored on validation only. Optimized operating points reuse the validation set and are descriptive. They do not replace the fixed 0.50 architecture comparison or the minimum-loss checkpoint rule. No test data are evaluated.','',
           '| Run | Group | F1 at 0.50 | Best validation F1 | Threshold | Precision at recall >= 0.80 |','| --- | --- | ---: | ---: | ---: | ---: |']
    for r in summary:
        if r['seed']==42:lines.append(f"| {r['run_id']} | {r['group']} | {r['fixed_f1']:.4f} | {r['best_f1']:.4f} | {r['best_f1_threshold']:.2f} | {fmt(r['recall80_precision'])} |")
    lines+=['','![Validation PR curves](pr/validation_pr.png)','','[All seed and group operating points](pr/operating_points.csv). The circles mark threshold 0.50.','',
            '### Means across three seeds','',
            '| Architecture | Group | F1 at 0.50 | Mean best validation F1 | Mean precision at recall >= 0.80 |',
            '| --- | --- | ---: | ---: | ---: |']
    for arch in ('UNet','UNetSE','UNetMFFSE'):
        for prefix in ('all','karak','hangu','kohistan'):
            g=[r for r in summary if r['architecture']==arch and r['group']==prefix]
            lines.append(f"| {arch} | {prefix} | {np.mean([r['fixed_f1'] for r in g]):.4f} | {np.mean([r['best_f1'] for r in g]):.4f} | {np.mean([r['recall80_precision'] for r in g if r['recall80_precision'] is not None]):.4f} |")
    lines+=['','MFF+SE has a repeatable local ranking advantage in Karak under these descriptive validation operating points, while global PR performance is nearly tied. The local finding is not substituted for the prespecified global architecture-success criterion. Group-specific thresholds are estimated from the same small validation groups and are not independently validated.','']
    (HERE/'pr_analysis.md').write_text('\n'.join(lines),encoding='utf-8')
    state('preliminaries completed','ready for controlled architecture pilots')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['audit','tiny','pr','all'],default='all');a=ap.parse_args()
    for name,func in [('audit',audit),('tiny',tiny_fit),('pr',pr_analysis)]:
        if a.stage in (name,'all'):func()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('failed','preliminaries',error=f'{type(exc).__name__}: {exc}')
        raise
