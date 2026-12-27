"""Shared validation error inspection and descriptive curves for both modalities."""
from pathlib import Path
import csv
import json
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parents[2]


def build_diagnostics(results):
    directory=HERE/'diagnostics';directory.mkdir(exist_ok=True)
    lines=['# RGB / MS architecture diagnostics','','Validation only. Shared errors do not establish annotation mistakes. Unknown-mask edges are excluded from known-class boundary measurements. Threshold 0.5; all sources and preprocessing are frozen. Checkpoint-policy comparisons are validation-only and do not change the primary minimum-loss selection rule.','']
    for modality in ('RGB','MS'):
        maps=[]
        if modality=='MS':
            for path in sorted((EXP/'diagnostics/maps').glob('*_val_best_val_loss.npz')):
                maps.append((path.stem.split('_val_')[0],path,EXP/'diagnostics/curves'/f'{path.stem}_pr.csv'))
        for r in results:
            if r['modality']==modality:
                name=r['run_id'];evaluation=HERE/'jobs'/name/'evaluation'
                maps.append((name,evaluation/'maps'/f'{name}_val_best_val_loss.npz',evaluation/'curves'/f'{name}_val_best_val_loss_pr.csv'))
        if not maps:
            lines.extend([f'## {modality}','','Awaiting completed models.','']);continue
        predictions=[];reference=None
        fig,ax=plt.subplots(figsize=(6,5))
        for name,path,curve in maps:
            with np.load(path) as data:
                if reference is None: target=data['target'].copy();names=data['source_ids'].copy();reference=True
                else: assert np.array_equal(target,data['target']) and np.array_equal(names,data['source_ids'])
                predictions.append(data['probability']>=.5)
            if name.endswith('s42') and curve.exists():
                with curve.open(encoding='utf-8') as f: points=list(csv.DictReader(f))
                ax.plot([float(p['recall']) for p in points],[float(p['precision']) for p in points],label=name)
        ax.set(xlabel='Forest recall',ylabel='Forest precision',xlim=(0,1),ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(directory/f'{modality}_validation_pr.png',dpi=150);plt.close(fig)
        pred=np.stack(predictions);valid=target!=255;forest=target==1
        common_fn=valid&forest&(~pred).all(0);common_fp=valid&~forest&pred.all(0)
        common=common_fn|common_fp;any_error=valid&(pred!=forest[None]).any(0)
        boundary=np.zeros_like(valid)
        for axis in (1,2):
            a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None);a=tuple(a);b=tuple(b)
            edges=valid[a]&valid[b]&(forest[a]!=forest[b]);boundary[a]|=edges;boundary[b]|=edges
        near=np.stack([binary_dilation(x,iterations=3) for x in boundary])
        summary=dict(modality=modality,models=len(maps),validation_sources=len(names),common_fn=int(common_fn.sum()),common_fp=int(common_fp.sum()),
            common_error_fraction_valid=float(common.sum()/valid.sum()),common_error_fraction_any_error=float(common.sum()/max(any_error.sum(),1)),
            common_error_within_3px_boundary=float((common&near).sum()/max(common.sum(),1)),models_included=[m[0] for m in maps])
        (directory/f'{modality}_shared_errors.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        chosen=list(dict.fromkeys([*map(int,np.argsort(-common_fn.sum((1,2)))[:3]),*map(int,np.argsort(-common_fp.sum((1,2)))[:3])]))
        selected=[i for i,m in enumerate(maps) if m[0].endswith('s42')]
        for page,start in enumerate(range(0,len(chosen),3),1):
            subset=chosen[start:start+3]
            fig,axes=plt.subplots(len(subset),3+len(selected),figsize=(3*(3+len(selected)),3.4*len(subset)),squeeze=False)
            for row,i in enumerate(subset):
                image,_=pickle.loads((ROOT/'Data/AI_ForestWatch/Forest-Dataset/pickle_data'/str(names[i])).read_bytes(),encoding='latin1')
                rgb=np.nan_to_num(image[:,:,[3,2,1]].astype(float))
                for c in range(3):
                    lo,hi=np.percentile(rgb[:,:,c],[2,98]);rgb[:,:,c]=np.clip((rgb[:,:,c]-lo)/max(hi-lo,1e-8),0,1)
                truth=np.full((256,256,3),.6);truth[forest[i]]=[0,.6,.1];truth[~valid[i]]=0
                panels=[rgb,truth];titles=['RGB (display stretch)',str(names[i])]
                for k in selected:
                    overlay=truth.copy();overlay[forest[i]&~pred[k,i]]=[.1,.3,1];overlay[~forest[i]&pred[k,i]]=[1,.15,.1];overlay[~valid[i]]=0
                    panels.append(overlay);titles.append(maps[k][0])
                shared=np.full_like(truth,.85);shared[common_fn[i]]=[.1,.3,1];shared[common_fp[i]]=[1,.15,.1];shared[~valid[i]]=0
                panels.append(shared);titles.append(f'Shared across {len(maps)} completed models')
                for ax,panel,title in zip(axes[row],panels,titles):ax.imshow(panel);ax.axis('off');ax.set_title(title,fontsize=8)
            fig.tight_layout();fig.savefig(directory/f'{modality}_shared_errors_{page}.png',dpi=130);plt.close(fig)
        lines.extend([f'## {modality}', '',f"Completed models: {len(maps)}. Common errors cover {100*summary['common_error_fraction_valid']:.2f}% of labelled validation pixels; {100*summary['common_error_within_3px_boundary']:.2f}% lie within three pixels of an adjacent known forest/nonforest boundary. Partial groups are provisional; shared-error counts change as models finish.",'',f'![Validation PR, seed 42](diagnostics/{modality}_validation_pr.png)','',f'![Shared validation errors: blue missed forest; red false forest](diagnostics/{modality}_shared_errors_1.png)','',f'[Detailed counts and included models](diagnostics/{modality}_shared_errors.json)',''])
    (HERE/'DIAGNOSTICS.md').write_text('\n'.join(lines),encoding='utf-8')
