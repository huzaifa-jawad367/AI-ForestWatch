from .common import *
from .metrics import *
from collections import Counter
from itertools import combinations
from scipy.ndimage import label,find_objects,binary_erosion,distance_transform_edt


def run(cfg,out):
    assert read(out/'gate_B.json')['status']=='passed'
    records=read(out/'models.json');ids=[r['model_id'] for r in records]
    primary_ids={f'{arch}-s{seed}' for arch in ('vanilla-unet-ms','unet-se-ms','unet-mff-se-ms') for seed in (42,123,2024)}
    groups={'all_available_including_historical':ids,'MS_original9':[x for x in ids if x in primary_ids]}
    for seed in (42,123,2024):groups[f'MS_seed{seed}']=[x for x in groups['MS_original9'] if x.endswith(f's{seed}')]
    groups['RGB_seed42']=[x for x in ids if x.endswith('s42') and next(r for r in records if r['model_id']==x)['modality']=='RGB']
    source_rows=[s for s in csvread(out/'source_inventory.csv') if s['split']=='val']
    pair_counts={};rescues={};patterns=[];oracle=[];shared_rows=[];spatial=[];components=[];ranks=[];region_counts={}
    for group,models in groups.items():
        if len(models)<2:continue
        pattern_counts=Counter();shared_total=union_total=n_total=0;model_errors=np.zeros(len(models),np.int64);oracle_cm=np.zeros(4,np.int64);majority_cm=np.zeros(4,np.int64)
        for s in source_rows:
            preds=[]
            for model in models:
                with np.load(out/'cache'/model/(s['source_id']+'.npz')) as data:
                    assert array_hash(data['target'])==s['mask_sha256']
                    y=data['target'];preds.append(data['pred_0p5'])
            pred=np.stack(preds);v=y!=255;e=v[None]&(pred!=y[None]);common=e.all(0);union=e.any(0);votes=pred.sum(0);n=int(v.sum())
            shared_total+=int(common.sum());union_total+=int(union.sum());n_total+=n;model_errors+=e.sum((1,2))
            code=np.zeros(y.shape,np.uint64)
            for i in range(len(models)):code|=e[i].astype(np.uint64)<<np.uint64(i)
            values,counts=np.unique(code[v],return_counts=True);pattern_counts.update(dict(zip(map(int,values),map(int,counts))))
            perfect=np.where(~common,y,1-y).astype(bool);majority=votes>len(models)/2
            oracle_cm+=confusion(y,perfect);majority_cm+=confusion(y,majority)
            distance=boundary_distance(y)
            for low,high,label_band in [(-1,1,'0-1'),(1,3,'1-3'),(3,5,'3-5'),(5,10,'5-10'),(10,np.inf,'>10')]:
                band=v&(distance>low)&(distance<=high);support=int(band.sum())
                for scope,mask in [('shared_all',common),*[(model,e[i]) for i,model in enumerate(models)],*[(model+'_unique',e[i]&~np.delete(e,i,axis=0).any(0)) for i,model in enumerate(models)]]:
                    errors=mask&band
                    spatial.append(dict(group=group,source_id=s['source_id'],region=s['region'],scope=scope,distance_band=label_band,valid_support=support,errors=int(errors.sum()),false_forest=int((errors&(y==0)).sum()),missed_forest=int((errors&(y==1)).sum()),total_errors=int(mask.sum())))
            common_interior=common&(distance>10)
            if group=='all_available_including_historical':
                lab,num=label(common);unknown_distance=distance_transform_edt(v) if (~v).any() else np.full(v.shape,np.inf)
                for i,box in enumerate(find_objects(lab),1):
                    if box is None:continue
                    mask=lab[box]==i;area=int(mask.sum())
                    if area<8:continue
                    local_distance=distance[box][mask]
                    components.append(dict(source_id=s['source_id'],region=s['region'],component=i,area=area,perimeter_pixels=int((mask&~binary_erosion(mask)).sum()),row_min=box[0].start,row_max=box[0].stop,col_min=box[1].start,col_max=box[1].stop,median_known_boundary_distance=float(np.median(local_distance)),min_unknown_distance=float(unknown_distance[box][mask].min())))
                old=models.index('historical-model69');other=[i for i in range(len(models)) if i!=old]
                ranks.append(dict(source_id=s['source_id'],region=s['region'],valid_pixels=n,shared_errors=int(common.sum()),shared_error_rate=divide(common.sum(),n),shared_fp=int((common&(y==0)).sum()),shared_fn=int((common&(y==1)).sum()),disagreement_rate=divide(((votes>0)&(votes<len(models))&v).sum(),n),shared_interior_errors=int(common_interior.sum()),model69_rescues_all_new=int((~e[old]&e[other].all(0)&v).sum()),model69_only_fails=int((e[old]&~e[other].any(0)).sum()),oracle_rescue_pixels=int((e[models.index('vanilla-unet-ms-s42')]&~common).sum())))
            # All-available group supplies each named pair once, including Model69.
            if group=='all_available_including_historical':
                for i,j in combinations(range(len(models)),2):
                    key=(models[i],models[j]);a=e[i];b=e[j]
                    count=np.array([n,a.sum(),b.sum(),(a&b).sum(),(a|b).sum(),((pred[i]!=pred[j])&v).sum(),(a&b&(y==0)).sum(),(a&b&(y==1)).sum()],np.int64)
                    pair_counts[key]=pair_counts.get(key,np.zeros(8,np.int64))+count
                    reg_key=(*key,s['region']);region_counts[reg_key]=region_counts.get(reg_key,np.zeros(8,np.int64))+count
                for baseline in ('vanilla-unet-ms-s42','historical-model69'):
                    bi=models.index(baseline)
                    for i,model in enumerate(models):
                        if i==bi:continue
                        r=rescue(y,pred[bi],pred[i]);key=(baseline,model)
                        counts={k:int(r[k]) for k in ('rescued','harmed','baseline_errors','baseline_correct','rescued_forest','harmed_forest','rescued_nonforest','harmed_nonforest')}
                        if key not in rescues:rescues[key]=Counter()
                        rescues[key].update(counts)
        for i,model in enumerate(models):shared_rows.append(dict(group=group,model_id=model,shared_errors=shared_total,union_errors=union_total,valid_pixels=n_total,model_errors=int(model_errors[i]),fraction_of_model_errors_shared=divide(shared_total,model_errors[i]),intersection_over_union=divide(shared_total,union_total),intersection_over_valid=divide(shared_total,n_total)))
        for code,count in pattern_counts.most_common():patterns.append(dict(group=group,error_bit_pattern=code,pixels=count,model_bit_order=';'.join(models)))
        for method,c in [('unrealizable_perfect_selector_oracle',oracle_cm),('majority_vote_ties_nonforest',majority_cm)]:oracle.append(dict(group=group,method=method,oracle_coverage=1-shared_total/n_total if method.startswith('unrealizable') else '',**scores(c)))
        status(out,'error_overlap',completed_group=group)
    def format_pair(a,b,c):
        n,ea,eb,inter,union,disagree,fp,fn=map(int,c)
        denominator=np.sqrt(float(ea)*eb*(n-ea)*(n-eb))
        return dict(model_a=a,model_b=b,valid_pixels=n,errors_a=ea,errors_b=eb,intersection=inter,union=union,jaccard=inter/union if union else 1.,overlap_coefficient=divide(inter,min(ea,eb)),p_error_b_given_a=divide(inter,ea),p_error_a_given_b=divide(inter,eb),error_phi_correlation=divide(inter*n-ea*eb,denominator),prediction_disagreement=divide(disagree,n),shared_fp=fp,shared_fn=fn)
    pair_rows=[format_pair(a,b,c) for (a,b),c in pair_counts.items()]
    table(out/'pairwise_overlap.csv',pair_rows);table(out/'model69_error_overlap.csv',[r for r in pair_rows if 'historical-model69' in (r['model_a'],r['model_b'])])
    table(out/'per_region_error.csv',[dict(region=reg,**format_pair(a,b,c)) for (a,b,reg),c in region_counts.items()])
    table(out/'shared_errors.csv',shared_rows);table(out/'correctness_patterns.csv',patterns);table(out/'oracle_diagnostics.csv',oracle);table(out/'boundary_errors.csv',spatial);table(out/'common_error_components.csv',components);table(out/'tile_rankings.csv',ranks)
    table(out/'rescue_harm.csv',[dict(baseline=a,variant=b,**dict(c),rescue_fraction=divide(c['rescued'],c['baseline_errors']),harm_fraction=divide(c['harmed'],c['baseline_correct']),net_error_reduction=c['rescued']-c['harmed']) for (a,b),c in rescues.items()])
    metrics=csvread(out/'global_metrics.csv');historical=next(r for r in metrics if r['model_id']=='historical-model69')
    table(out/'model69_comparison.csv',[dict(**r,historical_model69_iou=historical['iou_forest'],historical_model69_accuracy=historical['accuracy'],historical_membership='unknown; possible exposure; descriptive only') for r in metrics])
    tiles=csvread(out/'per_tile_metrics.csv');cis=[]
    comparisons=[];paired_deltas=[]
    for seed in (42,123,2024):
        for variant in ('unet-se-ms','unet-mff-se-ms'):comparisons.append((f'vanilla-unet-ms-s{seed}',f'{variant}-s{seed}','prespecified primary validation comparison'))
    for a,b,kind in comparisons:
        ra={r['source_id']:r for r in tiles if r['model_id']==a};rb={r['source_id']:r for r in tiles if r['model_id']==b}
        if not ra or not rb:continue
        assert ra.keys()==rb.keys()
        ca=np.array([[int(ra[n][k]) for k in ('tn','fp','fn','tp')] for n in sorted(ra)]);cb=np.array([[int(rb[n][k]) for k in ('tn','fp','fn','tp')] for n in sorted(ra)])
        index=np.random.default_rng(42).integers(0,len(ca),size=(2000,len(ca)))
        aa=ca[index].sum(1);bb=cb[index].sum(1)
        for metric in ('iou_forest','f1_forest','miou'):
            samples=[scores(ib)[metric]-scores(ia)[metric] for ia,ib in zip(aa,bb)]
            lo,hi=np.percentile(samples,[2.5,97.5])
            cis.append(dict(baseline=a,variant=b,metric=metric,analysis=kind,delta=scores(cb.sum(0))[metric]-scores(ca.sum(0))[metric],ci_low=float(lo),ci_high=float(hi),method='paired source-tile bootstrap; 2000 draws; seed 42; percentile 95%'))
        for n,ia,ib in zip(sorted(ra),ca,cb):paired_deltas.append(dict(baseline=a,variant=b,source_id=n,forest_iou_delta=scores(ib)['iou_forest']-scores(ia)['iou_forest'],forest_f1_delta=scores(ib)['f1_forest']-scores(ia)['f1_forest']))
    table(out/'paired_bootstrap.csv',cis)
    table(out/'paired_tile_deltas.csv',paired_deltas)
    variability=[]
    metadata={r['model_id']:r for r in records}
    variability_ids=primary_ids|{r['model_id'] for r in records if r.get('config') and 'rgb_segformer' in r['config']}
    for r in pair_rows:
        if r['model_a'] not in variability_ids or r['model_b'] not in variability_ids:continue
        a,b=metadata[r['model_a']],metadata[r['model_b']]
        if a['historical'] or b['historical']:continue
        same_recipe=a['config']['arch']['args']==b['config']['arch']['args'] and a['config']['optimizer']==b['config']['optimizer'] and a['config']['lr_scheduler']==b['config']['lr_scheduler']
        if a['modality']==b['modality'] and a['architecture']==b['architecture'] and a['seed']!=b['seed'] and same_recipe:
            variability.append(dict(comparison_type='within architecture, across seeds',**r))
        elif a['modality']==b['modality'] and a['seed']==b['seed'] and a['architecture']!=b['architecture']:
            variability.append(dict(comparison_type='between architectures, matched seed',**r))
    table(out/'seed_architecture_variability.csv',variability)
    calibration=[];curves=[]
    for model in ids:
        positive=np.zeros(1000,np.int64);negative=np.zeros(1000,np.int64);sq=ll=0.;total=0
        for s in source_rows:
            with np.load(out/'cache'/model/(s['source_id']+'.npz')) as a:
                y=a['target'];v=y!=255;p=a['p_forest'][v].astype(np.float64);t=y[v]
                bins=np.minimum((p*1000).astype(int),999)
                positive+=np.bincount(bins[t==1],minlength=1000);negative+=np.bincount(bins[t==0],minlength=1000)
                sq+=float(np.square(p-t).sum());clipped=np.clip(p,1e-7,1-1e-7);ll+=float(-(t*np.log(clipped)+(1-t)*np.log(1-clipped)).sum());total+=len(t)
        calibration.append(dict(model_id=model,brier=sq/total,negative_log_likelihood=ll/total,valid_pixels=total,calibration='descriptive only; no fitted recalibration or threshold selection'))
        for threshold in range(10,1000,10):
            tp=positive[threshold:].sum();fp=negative[threshold:].sum();fn=positive[:threshold].sum();tn=negative[:threshold].sum()
            curves.append(dict(model_id=model,threshold=threshold/1000,**scores([tn,fp,fn,tp]),curve_definition='1000 fixed probability bins; caches retain original float32 probabilities'))
    table(out/'calibration.csv',calibration);table(out/'validation_threshold_curves.csv',curves)
