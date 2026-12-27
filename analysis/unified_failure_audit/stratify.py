"""Prespecified descriptive strata; no fitting or model selection."""
from .common import *
from .metrics import error_overlap
from collections import Counter


def run(out):
    sources=[r for r in csvread(out/'source_inventory.csv') if r['split']=='val']
    metrics=csvread(out/'per_tile_metrics.csv');baseline={r['source_id']:float(r['iou_forest']) for r in metrics if r['model_id']=='vanilla-unet-ms-s42'}
    features={k:np.array([float(r[k]) for r in sources]) for k in ('forest_prevalence','valid_fraction')}
    features['baseline_difficulty']=np.array([1-baseline[r['source_id']] for r in sources])
    bins={};definitions={}
    for key,values in features.items():
        finite=np.isfinite(values);edges=np.quantile(values[finite],[.25,.5,.75]);definitions[key]=edges.tolist()
        bins[key]=[str(int(np.searchsorted(edges,x,side='right'))+1) if np.isfinite(x) else 'undefined' for x in values]
    ids=[r['model_id'] for r in read(out/'models.json')];comparisons=[]
    for seed in (42,123,2024):
        for architecture in ('unet-se-ms','unet-mff-se-ms'):comparisons.append((f'vanilla-unet-ms-s{seed}',f'{architecture}-s{seed}'))
    comparisons.extend(('historical-model69',model) for model in ids if model!='historical-model69')
    sums={}
    for index,source in enumerate(sources):
        predictions={}
        for model in ids:
            with np.load(out/'cache'/model/(source['source_id']+'.npz')) as a:
                assert array_hash(a['target'])==source['mask_sha256'];y=a['target'];predictions[model]=a['pred_0p5']
        for a,b in comparisons:
            overlap=error_overlap(y,predictions[a],predictions[b])
            counts={k:int(overlap[k]) for k in ('errors_a','errors_b','intersection','union','shared_fp','shared_fn')}
            counts.update(source_tiles=1,valid_pixels=int((y!=255).sum()),prediction_disagreement_pixels=int(((predictions[a]!=predictions[b])&(y!=255)).sum()))
            for key in bins:
                group=(a,b,key,bins[key][index]);sums.setdefault(group,Counter()).update(counts)
    result=[]
    for (a,b,key,quartile),c in sums.items():
        result.append(dict(model_a=a,model_b=b,stratification=key,quartile=quartile,**dict(c),jaccard=c['intersection']/c['union'] if c['union'] else 1.,p_error_b_given_a=c['intersection']/max(c['errors_a'],1),prediction_disagreement=c['prediction_disagreement_pixels']/max(c['valid_pixels'],1),historical_caveat='Model69 exposure unknown' if a=='historical-model69' else ''))
    table(out/'stratified_error_overlap.csv',result);write(out/'stratum_definitions.json',dict(edges=definitions,method='validation-source quartiles, right insertion for ties; baseline difficulty = 1 - Vanilla s42 tile Forest IoU; undefined kept separately',interpretation='exploratory descriptive grouping, no geographic independence or causal claim'))
    cluster_rows=[]
    for a,b in comparisons[:6]:
        ra={r['source_id']:r for r in metrics if r['model_id']==a};rb={r['source_id']:r for r in metrics if r['model_id']==b}
        groups=sorted({r['region'] for r in sources})
        if len(groups)<8:continue
        counts=[]
        for model_rows in (ra,rb):
            counts.append(np.array([[sum(int(model_rows[r['source_id']][k]) for r in sources if r['region']==reg) for k in ('tn','fp','fn','tp')] for reg in groups]))
        index=np.random.default_rng(42).integers(0,len(groups),size=(2000,len(groups)))
        from .metrics import scores
        draws=[scores(y)['iou_forest']-scores(x)['iou_forest'] for x,y in zip(counts[0][index].sum(1),counts[1][index].sum(1))]
        lo,hi=np.percentile(draws,[2.5,97.5]);cluster_rows.append(dict(baseline=a,variant=b,clusters=len(groups),ci_low=float(lo),ci_high=float(hi),method='2000 paired filename-prefix cluster resamples; seed42; descriptive sensitivity only; not verified independent geographic clusters'))
    table(out/'prefix_cluster_bootstrap_sensitivity.csv',cluster_rows)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();run(ROOT/args.output)
