from .common import *
from .metrics import scores


from Docs.document_paths import source_path

def run(out):
    sources=csvread(out/'source_inventory.csv');metadata={r['source_id']:r for r in sources};audit=csvread(out/'dataset_audit.csv');train=[r for r in audit if r['split']=='train'];lookup={r['source_id']:r for r in audit}
    reference=np.array([[float(r[f'b{b}_mean']) for b in range(1,19)] for r in train]);mean=reference.mean(0);sd=reference.std(0);sd[sd==0]=1
    rankings=csvread(out/'tile_rankings.csv');geometry={'karak_2015_10.pkl':'prior visual flag: text-shaped unknown area (ignored labels)','kohistan_2015_128.pkl':'prior visual flag: regular/circular nonforest cutouts','kohistan_2015_144.pkl':'prior visual flag: regular/circular nonforest cutouts'}
    for row in rankings:
        vector=np.array([float(lookup[row['source_id']][f'b{b}_mean']) for b in range(1,19)])
        row['spectral_shift_proxy']=float(np.mean(np.abs((vector-mean)/sd)))
        row['annotation_geometry_review_flag']=int(row['source_id'] in geometry)
    criteria=('shared_error_rate','oracle_rescue_pixels','disagreement_rate','shared_interior_errors','spectral_shift_proxy','annotation_geometry_review_flag')
    for key in criteria:
        for rank,row in enumerate(sorted(rankings,key=lambda r:float(r[key]),reverse=True),1):row['rank_'+key]=rank
    table(out/'tile_rankings.csv',rankings)
    queue=csvread(out/'manual_review_queue.csv');wanted={r['source_id'] for r in queue};new_sources=[]
    priorities=[]
    for key in ('oracle_rescue_pixels','spectral_shift_proxy'):
        priorities.append((min(rankings,key=lambda r:int(r['rank_'+key]))['source_id'],'ranked '+key+'; unconditional spectral proxy may be confounded by nodata coverage' if key=='spectral_shift_proxy' else 'ranked baseline rescue potential'))
    priorities.extend((name,reason+'; not a demonstrated label error') for name,reason in geometry.items() if name in metadata and metadata[name]['split']=='val')
    for name,reason in priorities:
        if name in wanted:
            row=next(r for r in queue if r['source_id']==name)
            if reason not in row['reasons']:row['reasons']+='; '+reason
            continue
        replace=next((r for r in reversed(queue) if r['reasons']=='fixed-seed random representative control'),None)
        if replace is None:continue
        wanted.remove(replace['source_id']);wanted.add(name);new_sources.append(name)
        replace.update(source_id=name,region=metadata[name]['region'],reasons=reason)
    table(out/'manual_review_queue.csv',queue)
    write(out/'review_curation.json',dict(priority_criteria=list(criteria),new_panel_sources=new_sources,geometry_flags='Prior visual anomalies only; not label-error classifications',spectral_proxy='mean absolute training-reference z score of unconditional per-source 18-channel means; nodata/validity confounded',queue_sources=len(queue)))
    models=read(out/'models.json');memberships=[]
    for model in models:
        for source in sources:
            memberships.append(dict(model_id=model['model_id'],source_id=source['source_id'],membership='unknown' if model['historical'] else 'known_'+source['split'],provenance='historical metadata unavailable; never infer exposure from old-split membership' if model['historical'] else 'recorded frozen source manifest',in_original_369_subset=source['small_subset_exact']))
    table(out/'model_source_membership.csv',memberships)
    metrics=csvread(out/'per_tile_metrics.csv');sensitivity=[]
    for model in models:
        for small in (True,False):
            group=[r for r in metrics if r['model_id']==model['model_id'] and (metadata[r['source_id']]['small_subset_exact']=='True')==small]
            if not group:continue
            counts=np.array([[int(r[k]) for k in ('tn','fp','fn','tp')] for r in group]).sum(0)
            sensitivity.append(dict(model_id=model['model_id'],stratum='original369_collection_match' if small else 'additional_large_collection_source',source_tiles=len(group),exposure_interpretation='collection membership only; does NOT establish Model69 training exposure',**scores(counts)))
    table(out/'model69_possible_exposure_sensitivity.csv',sensitivity)
    # Correct distance-to-unknown semantics when no unknown region exists.
    components=csvread(out/'common_error_components.csv')
    for row in components:
        present=int(metadata[row['source_id']]['valid_pixels'])<256*256;row['unknown_region_present']=present
        if not present:row['min_unknown_distance']=float('inf')
    table(out/'common_error_components.csv',components)
    notes=out/'provenance_findings.md'
    notes.write_text(source_path(notes).read_text(encoding='utf-8').replace('unknown pixels and coarse source labels exist','unknown pixels and provided two-class raster labels exist'),encoding='utf-8')
    return new_sources


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(ROOT/a.output)
