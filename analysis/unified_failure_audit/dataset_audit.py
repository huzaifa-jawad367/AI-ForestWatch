from .common import *
from collections import Counter
from scipy.stats import spearmanr


def run(cfg,out):
    import tifffile
    data=csvread(out/'dataset_audit.csv');metrics=csvread(out/'per_tile_metrics.csv')
    train=[r for r in data if r['split']=='train'];shift=[]
    # Source-tile means; reference fitted on allowed training sources only.
    for reg in sorted({r['region'] for r in data}):
        for split in ('train','val','test'):
            group=[r for r in data if r['region']==reg and r['split']==split]
            if not group:continue
            for band in range(1,19):
                key=f'b{band}_mean';ref=np.array([float(r[key]) for r in train if r.get(key)]);values=np.array([float(r[key]) for r in group if r.get(key)])
                shift.append(dict(region=reg,split=split,band=band,source_tiles=len(group),mean_of_source_means=float(values.mean()),train_reference_mean=float(ref.mean()),standardized_shift=float((values.mean()-ref.mean())/max(ref.std(),1e-12)),statistic='unconditional source-tile band means, including unknown-image regions; descriptive'))
    table(out/'covariate_shift.csv',shift)
    correlations=[]
    for model in sorted({r['model_id'] for r in metrics}):
        group=[r for r in metrics if r['model_id']==model];lookup={r['source_id']:r for r in data}
        for key in ('valid_fraction','forest_prevalence','known_boundary_pixels','forest_components','b5_mean','b4_mean'):
            x=np.array([float(lookup[r['source_id']][key]) for r in group]);y=np.array([float(r['iou_forest']) for r in group]);v=np.isfinite(x)&np.isfinite(y)
            coefficient=spearmanr(x[v],y[v]).statistic if v.sum()>2 and np.std(x[v])>0 and np.std(y[v])>0 else np.nan
            correlations.append(dict(model_id=model,covariate=key,source_tiles=int(v.sum()),spearman_rho=float(coefficient),interpretation='exploratory association; no causal conclusion or p-value selection'))
    table(out/'tile_covariate_associations.csv',correlations)
    old=csvread(out/'small_large_membership.csv');old_counts=Counter((r['small_split'],r['large_split']) for r in old)
    metadata=[]
    for path in (ROOT/'Data').rglob('*.tif'):
        if not any(x in path.stem.lower() for x in ('karak','hangu','kohistan')):continue
        try:
            with tifffile.TiffFile(path) as raster:
                tags={t.name:str(t.value)[:1500] for t in raster.pages[0].tags.values() if t.name in ('ModelPixelScaleTag','ModelTiepointTag','GeoKeyDirectoryTag','GeoAsciiParamsTag','GDAL_NODATA','ImageDescription','DateTime')}
                row=dict(path=str(path),shape=str(raster.series[0].shape),tags=tags)
                if 'fnf' in path.stem.lower():
                    a=raster.asarray();finite=np.isfinite(a);row.update(finite_fraction=float(finite.mean()),finite_values=np.unique(a[finite])[:20].tolist())
                metadata.append(row)
        except Exception as e:metadata.append(dict(path=str(path),error=f'{type(e).__name__}: {e}'))
    write(out/'raster_metadata.json',metadata)
    missing=list((ROOT/'Data').rglob('*_2015.tif'))
    groundtruth=[str(p) for p in missing if any('groundtruth'==part.lower() for part in p.parts)]
    lines=['# Provenance and distribution findings','','## Source semantics and alignment','','Raw source 0 is unknown, 1 nonforest, 2 forest. Cache targets are 255 ignore, 0 nonforest, 1 forest. Pixel comparison uses the same current pickle, mask hash, full-source coordinates and frozen manifest for every model. This verifies computational alignment, not geospatial registration to independent truth.','',f'Historical GroundTruth/*_2015.tif matches located: {len(groundtruth)}. A missing historical raster means original geospatial alignment and dates cannot be verified. Available FNF rasters are not silently substituted as annotation truth. See raster_metadata.json for current tags and finite-value checks.','',
        'Nearest-neighbor shape resizing in historical data generation does not establish correct CRS/affine alignment. Conversely, different available reference-raster origins and failed radiometric matches do not prove that the actual pickle masks are misaligned. No translations, label edits, resampling search, or metric-driven alignment correction was performed.','',
        '## Small versus larger collection membership','','Membership is recomputed from identical float32 first 11 physical bands plus the encoded full mask. Derived index channels are excluded from this content-match definition because old pickles already contain them. Filename matches without equal image/mask content are separately recorded. Counts can differ from prior split variants.','','| Small split | Large split | Exact content matches |','| --- | --- | --- |']
    for (a,b),n in sorted(old_counts.items()):lines.append(f'| {a} | {b} | {n} |')
    lines+=['','Old test sources mapped into large-train are not independent tests of large-trained models. Historical Model69 exposure remains unknown even if a tile occurs in an old split; membership in that split is not evidence it was used to train Model69.','',
        '## Distribution interpretation','','covariate_shift.csv uses source-tile band means relative to training-only reference means/SD. These are interpretable descriptive shift indicators, not evidence of bad labels. Unknown-image coverage can confound unconditional image statistics; inspect valid fraction jointly. tile_covariate_associations.csv contains exploratory source-level correlations without causal or significance claims. Region names are filename prefixes, not independently verified geographic holdouts.','',
        '## Annotation evidence categories','','Confirmed: unknown pixels and coarse source labels exist; their counts and topology are measured. Supported visual anomalies: recognizable text-shaped unknown areas and regular nonforest cutouts warrant inspection against the original annotation. Unresolved: whether any known forest/nonforest label is wrong, exact acquisition and annotation dates, original per-tile affine/CRS and transformation history. A shared model error is not independent ground truth.','']
    (out/'provenance_findings.md').write_text('\n'.join(lines),encoding='utf-8')
    ranked=csvread(out/'tile_rankings.csv');selected={}
    def add(row,reason):
        selected.setdefault(row['source_id'],dict(source_id=row['source_id'],region=row['region'],reasons=[],evidence_to_review='Compare original georeferenced image and annotation dates, CRS/affine, forest definition and human interpretation; a correct aligned label rejects a suspected annotation problem.'))['reasons'].append(reason)
    for key in ('shared_error_rate','disagreement_rate','shared_interior_errors','shared_fp','shared_fn','model69_rescues_all_new','model69_only_fails'):
        for r in sorted(ranked,key=lambda r:float(r[key]),reverse=True)[:2]:add(r,'ranked '+key)
    for reg in ('karak','hangu'):
        for r in sorted([r for r in ranked if r['region']==reg],key=lambda r:float(r['shared_error_rate']),reverse=True)[:3]:add(r,reg+' difficult-source review')
    for r in sorted([r for r in ranked if r['region']=='kohistan'],key=lambda r:float(r['shared_error_rate']))[:3]:add(r,'Kohistan successful control')
    for r in np.random.default_rng(42).permutation(ranked):
        if len(selected)>=30:break
        add(r,'fixed-seed random representative control')
    queue=[]
    for i,r in enumerate(list(selected.values())[:30],1):r['rank']=i;r['reasons']='; '.join(r['reasons']);queue.append(r)
    table(out/'manual_review_queue.csv',queue)
