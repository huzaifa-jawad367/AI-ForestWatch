from .common import *
from .metrics import boundary_distance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(cfg,out,only_sources=None):
    figures=out/'figures';figures.mkdir(exist_ok=True);gallery=out/'manual_review_gallery';gallery.mkdir(exist_ok=True)
    records=read(out/'models.json');ids=[r['model_id'] for r in records]
    pairs=csvread(out/'pairwise_overlap.csv')
    for key in ('jaccard','prediction_disagreement'):
        matrix=np.eye(len(ids)) if key=='jaccard' else np.zeros((len(ids),len(ids)))
        for r in pairs:
            i,j=ids.index(r['model_a']),ids.index(r['model_b']);matrix[i,j]=matrix[j,i]=float(r[key])
        fig,ax=plt.subplots(figsize=(16,14));im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis');fig.colorbar(im,ax=ax,fraction=.03)
        labels=[n+(' [exposure UNKNOWN]' if n=='historical-model69' else '') for n in ids]
        ax.set_xticks(range(len(ids)),labels,rotation=90,fontsize=6);ax.set_yticks(range(len(ids)),labels,fontsize=6);ax.set_title('Validation '+key+'; same labelled pixels')
        fig.subplots_adjust(left=.26,bottom=.31,right=.95,top=.95);fig.savefig(figures/f'{key}.png',dpi=150);plt.close(fig)
    queue=csvread(out/'manual_review_queue.csv');source={r['source_id']:r for r in csvread(out/'source_inventory.csv')}
    pages=[]
    for q in queue:
        name=q['source_id'];image,y=load_arrays(source[name]['path']);v=y!=255;forest=y==1
        if only_sources is not None and name not in only_sources:
            filename=f"{int(q['rank']):02d}_{name}.png"
            assert (gallery/filename).exists(),filename
            pages.append((filename,name,q['reasons']));continue
        rgb=np.nan_to_num(image[:,:,[3,2,1]].astype(float))
        footprint=np.isfinite(image[:,:,[3,2,1]]).all(2)&(rgb!=0).any(2)
        for c in range(3):
            values=rgb[:,:,c][footprint]
            lo,hi=np.percentile(values if len(values) else rgb[:,:,c],[2,98]);rgb[:,:,c]=np.clip((rgb[:,:,c]-lo)/max(hi-lo,1e-8),0,1)
        rgb[~footprint]=0
        display_ids=ids
        columns=4;rows_count=int(np.ceil((5+3*len(display_ids))/columns));fig,axes=plt.subplots(rows_count,columns,figsize=(14,3.2*rows_count));axes=axes.ravel()
        truth=np.full((256,256,3),.65);truth[forest]=[0,.65,.1];truth[~v]=[0,0,0]
        panels=[(rgb,'RGB bands 4/3/2; finite nonzero footprint 2–98% display stretch'),(np.dstack((truth,v.astype(float))),'Provided mask: green forest / gray nonforest / transparent unknown')]
        votes=np.zeros(y.shape,np.uint16);error_count=np.zeros(y.shape,np.uint16)
        for model in ids:
            with np.load(out/'cache'/model/(name+'.npz')) as a:
                p=a['p_forest'];pred=p>=.5;votes+=pred;error_count+=(pred!=y)&v
                if model not in display_ids:continue
                overlay=truth.copy();overlay[forest&~pred]=[.1,.3,1];overlay[(y==0)&pred]=[1,.15,.1];overlay[~v]=0
                panels.extend([(np.ma.masked_where(~v,pred),model+(' [historical; exposure UNKNOWN]' if model=='historical-model69' else '')+' prediction'),(np.dstack((overlay,v.astype(float))),'Blue: missed forest / red: false forest / transparent unknown'),(np.ma.masked_where(~v,p),'p(forest), fixed 0–1 color scale')])
        panels.extend([(np.ma.masked_where(~v,votes),'Forest votes across all available models'),(np.ma.masked_where(~v,error_count),'Error count across all available models'),(np.ma.masked_where(~v,boundary_distance(y)),'Euclidean px from 4-connected known-class boundary')])
        for ax,(panel,title) in zip(axes,panels):
            if panel.ndim==2:
                from matplotlib.colors import ListedColormap
                is_prediction=title.endswith(' prediction')
                if is_prediction or 'p(forest)' in title:upper=1
                elif title.startswith(('Forest votes','Error count')):upper=len(ids)
                else:
                    values=np.ma.compressed(panel);values=values[np.isfinite(values)];upper=max(float(values.max()) if len(values) else 1,1)
                im=ax.imshow(panel,vmin=0,vmax=upper,cmap=ListedColormap(['#888888','#008800']) if is_prediction else 'viridis')
            else:im=ax.imshow(panel)
            import textwrap
            ax.set_title(textwrap.fill(title,44),fontsize=7);ax.axis('off')
            if panel.ndim==2:
                bar=fig.colorbar(im,ax=ax,fraction=.035)
                if is_prediction:bar.set_ticks([0,1],labels=['Nonforest','Forest'])
        for ax in axes[len(panels):]:ax.axis('off')
        fig.suptitle(f"{name} | {q['region']} | validation | {int(v.sum())} labelled pixels\n{q['reasons']}\nModel69 is descriptive, not an independently held-out benchmark. Black/transparent = unknown.",fontsize=10)
        fig.tight_layout(rect=(0,0,1,.97));filename=f"{int(q['rank']):02d}_{name}.png";fig.savefig(gallery/filename,dpi=95);plt.close(fig);pages.append((filename,name,q['reasons']))
        status(out,'review_gallery',completed=len(pages),total=len(queue))
    html=['<!doctype html><meta charset="utf-8"><title>Validation manual-review queue</title><h1>30-source failure review</h1><p>Exploratory selection. Model69 training exposure unknown. Agreement is not proof of incorrect labels.</p>']
    import html as escape
    for path,name,reason in pages:html.append(f'<h2>{escape.escape(name)}</h2><p>{escape.escape(reason)}</p><a href="{path}"><img loading="lazy" style="max-width:100%" src="{path}"></a>')
    (gallery/'index.html').write_text('\n'.join(html),encoding='utf-8')
