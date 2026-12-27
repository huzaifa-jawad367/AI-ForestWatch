from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(out):
    figures=out/'figures';curves=csvread(out/'validation_threshold_curves.csv')
    groups={
        'MS seed42':['vanilla-unet-ms-s42','unet-se-ms-s42','unet-mff-se-ms-s42','segformerb3-ms-s42','historical-model69'],
        'RGB seed42':['unet-rgb-s42','unetse-rgb-s42','unetmffse-rgb-s42','segformerb3-rgb-s42']}
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,(title,models) in zip(axes,groups.items()):
        for model in models:
            data=[r for r in curves if r['model_id']==model]
            if not data:continue
            label=model+(' [historical; exposure unknown]' if model=='historical-model69' else '')
            line=ax.plot([float(r['recall_forest']) for r in data],[float(r['precision_forest']) for r in data],label=label)[0]
            point=next(r for r in data if abs(float(r['threshold'])-.5)<1e-10)
            ax.scatter(float(point['recall_forest']),float(point['precision_forest']),color=line.get_color(),s=30)
        ax.set(xlabel='Forest recall',ylabel='Forest precision',xlim=(0,1),ylim=(0,1),title=title+' | circles = fixed threshold 0.5');ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.suptitle('Exploratory validation PR; no threshold selected; Model69 is descriptive only',fontsize=11);fig.tight_layout();fig.savefig(figures/'validation_pr.png',dpi=160);plt.close(fig)
    source_rows=[r for r in csvread(out/'source_inventory.csv') if r['split']=='val'];sources=[r['source_id'] for r in source_rows];region_map={r['source_id']:r['region'] for r in source_rows};reliability=[];regional_curves=[]
    for model in [r['model_id'] for r in read(out/'models.json')]:
        count=np.zeros(10,np.int64);psum=np.zeros(10);ysum=np.zeros(10)
        positive={reg:np.zeros(1000,np.int64) for reg in ('karak','hangu','kohistan')};negative={reg:np.zeros(1000,np.int64) for reg in positive}
        for source in sources:
            with np.load(out/'cache'/model/(source+'.npz')) as a:
                v=a['target']!=255;p=a['p_forest'][v].astype(float);y=a['target'][v];index=np.minimum((p*10).astype(int),9)
                count+=np.bincount(index,minlength=10);psum+=np.bincount(index,weights=p,minlength=10);ysum+=np.bincount(index,weights=y,minlength=10)
                reg=region_map[source]
                if reg in positive:
                    index1000=np.minimum((p*1000).astype(int),999)
                    positive[reg]+=np.bincount(index1000[y==1],minlength=1000);negative[reg]+=np.bincount(index1000[y==0],minlength=1000)
        for i in range(10):reliability.append(dict(model_id=model,bin=i,valid_pixels=int(count[i]),mean_probability=psum[i]/count[i] if count[i] else np.nan,observed_forest_fraction=ysum[i]/count[i] if count[i] else np.nan))
        from .metrics import scores
        for reg in positive:
            for threshold in range(10,1000,10):
                tp=positive[reg][threshold:].sum();fp=negative[reg][threshold:].sum();fn=positive[reg][:threshold].sum();tn=negative[reg][:threshold].sum()
                regional_curves.append(dict(model_id=model,region=reg,source_tiles=sum(r['region']==reg for r in source_rows),threshold=threshold/1000,**scores([tn,fp,fn,tp])))
    table(out/'reliability_bins.csv',reliability)
    table(out/'regional_threshold_curves.csv',regional_curves)
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for ax,reg in zip(axes,('karak','hangu','kohistan')):
        for model in ['vanilla-unet-ms-s42','unet-se-ms-s42','unet-mff-se-ms-s42','segformerb3-rgb-s42','historical-model69']:
            data=[r for r in regional_curves if r['model_id']==model and r['region']==reg]
            line=ax.plot([r['recall_forest'] for r in data],[r['precision_forest'] for r in data],label=model+(' [exposure unknown]' if model=='historical-model69' else ''))[0]
            point=next(r for r in data if r['threshold']==.5);ax.scatter(point['recall_forest'],point['precision_forest'],color=line.get_color(),s=25)
        ax.set(xlabel='Forest recall',ylabel='Forest precision',xlim=(0,1),ylim=(0,1),title=f'{reg}: {data[0]["source_tiles"]} validation sources');ax.grid(alpha=.2);ax.legend(fontsize=5)
    fig.suptitle('Exploratory regional PR; circles = fixed 0.5; no local thresholds selected; small groups',fontsize=10);fig.tight_layout();fig.savefig(figures/'regional_pr.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,(title,models) in zip(axes,groups.items()):
        ax.plot([0,1],[0,1],'k--',alpha=.4)
        for model in models:
            data=[r for r in reliability if r['model_id']==model and r['valid_pixels']>0]
            ax.plot([r['mean_probability'] for r in data],[r['observed_forest_fraction'] for r in data],marker='.',label=model+(' [exposure unknown]' if model=='historical-model69' else ''))
        ax.set(xlabel='Mean predicted p(forest)',ylabel='Observed labelled forest fraction',xlim=(0,1),ylim=(0,1),title=title);ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.suptitle('Pooled validation reliability: descriptive; pixels are not independent trials; no recalibration',fontsize=10);fig.tight_layout();fig.savefig(figures/'reliability.png',dpi=160);plt.close(fig)
    deltas=csvread(out/'paired_tile_deltas.csv');comparisons=list(dict.fromkeys((r['baseline'],r['variant']) for r in deltas));values=[];labels=[]
    for a,b in comparisons:
        raw=np.array([float(r['forest_iou_delta']) for r in deltas if r['baseline']==a and r['variant']==b]);raw=raw[np.isfinite(raw)];values.append(raw);labels.append(b+'\nn='+str(len(raw)))
    fig,ax=plt.subplots(figsize=(11,5));ax.boxplot(values,tick_labels=labels,showfliers=True);ax.axhline(0,color='black',linestyle='--',alpha=.5);ax.set_ylabel('Per-source Forest IoU difference versus matched Vanilla');ax.tick_params(axis='x',labelsize=7);ax.set_title('Descriptive tile deltas; undefined tile IoU omitted; pooled bootstrap uses all confusion counts',fontsize=9);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(figures/'paired_tile_deltas.png',dpi=150);plt.close(fig)
    rows=csvread(out/'per_tile_metrics.csv');lookup={(r['model_id'],r['source_id']):r for r in rows};old='historical-model69';base='vanilla-unet-ms-s42';comparisons=[]
    for source in sources:
        a,b=lookup[(old,source)],lookup[(base,source)]
        comparisons.append(dict(source_id=source,region=a['region'],membership='unknown; possible exposure',valid_pixels=a['valid_pixels'],model69_iou=float(a['iou_forest']),vanilla_iou=float(b['iou_forest']),model69_minus_vanilla_iou=float(a['iou_forest'])-float(b['iou_forest']),model69_recall=float(a['recall_forest']),vanilla_recall=float(b['recall_forest'])))
    table(out/'model69_tile_comparison.csv',comparisons)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();run(ROOT/args.output)
