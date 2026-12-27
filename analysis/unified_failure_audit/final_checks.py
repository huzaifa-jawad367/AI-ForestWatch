"""Verify the delivered artifact contract and freeze provenance after all workers stop."""
from .common import *
import re,subprocess


from Docs.document_paths import source_path

def run(out):
    import torch
    models=read(out/'models.json');ids={r['model_id'] for r in models};assert len(ids)==len(models)
    sources=csvread(out/'source_inventory.csv');assert len({r['source_id'] for r in sources})==len(sources)==1162
    manifest=read(EXP/'split_manifest.json');validation={r['source_id']:r for r in sources if r['split']=='val'}
    assert len(validation)==116
    for source in sources:
        assert digest(source['path'])==source['sha256']==manifest['files'][source['source_id']]['sha256']
    for model in models:assert digest(model['checkpoint_path'])==model['checkpoint_sha256']
    cache=read(out/'cache_manifest.json');assert len(cache)==len(models)*116
    assert {(r['model_id'],r['source_id']) for r in cache}=={(model,source) for model in ids for source in validation}
    for row in cache:
        path=out/row['path'];assert digest(path)==row['sha256']
        assert row['mask_sha256']==validation[row['source_id']]['mask_sha256']
        with np.load(path) as a:
            assert a['p_forest'].dtype==np.float32 and a['p_forest'].shape==(256,256)
            assert np.isfinite(a['p_forest']).all() and a['p_forest'].min()>=0 and a['p_forest'].max()<=1
            np.testing.assert_array_equal(a['valid'],a['target']!=255)
            np.testing.assert_array_equal(a['pred_0p5'],a['p_forest']>=.5)
            assert array_hash(a['target'])==row['mask_sha256']
    reproduction=csvread(out/'metrics_reproduction.csv');assert not any(r['status']=='BLOCKED_discrepancy' for r in reproduction)
    assert len([r for r in reproduction if r['status']=='passed'])==(len(models)-1)*6
    assert len(csvread(out/'pairwise_overlap.csv'))==len(models)*(len(models)-1)//2
    assert len(csvread(out/'model69_error_overlap.csv'))==len(models)-1
    assert read(out/'post_run_verification.json')['status']=='passed'
    queue=csvread(out/'manual_review_queue.csv');assert len(queue)==len({r['source_id'] for r in queue})==30
    for row in queue:assert (source_path(out/'manual_review_gallery'/f"{int(row['rank']):02d}_{row['source_id']}.png")).exists()
    # Protocol/augmentation exploration does not become a seed-variability estimate.
    primary={f'{name}-s{seed}' for name in ('vanilla-unet-ms','unet-se-ms','unet-mff-se-ms') for seed in (42,123,2024)}
    allowed=primary|{r['model_id'] for r in models if r.get('config') and 'rgb_segformer' in r['config']}
    variability=[r for r in csvread(out/'seed_architecture_variability.csv') if r['model_a'] in allowed and r['model_b'] in allowed]
    for row in variability:row['comparison_scope']='original MS matrix and RGB/SegFormer matrix only; exploratory augmentation/dropout pilots excluded'
    table(out/'seed_architecture_variability.csv',variability)
    environment=read(out/'environment.json');environment.update(git_branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),git_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()))
    write(out/'environment.json',environment)
    historical=next(r for r in models if r['historical']);state=torch.load(historical['checkpoint_path'],map_location='cpu',weights_only=True)
    write(out/'model69_metadata_recovery.json',dict(path=historical['checkpoint_path'],sha256=historical['checkpoint_sha256'],container_type=type(state).__name__,entries=len(state),all_entries_tensors=all(isinstance(v,torch.Tensor) for v in state.values()),training_membership_recovered=False,preprocessing_uncertainty=True,search='literal model_69/model69/69_topology search outside generated experiments and saved outputs; existing diagnostics provide validated raw inference path; no membership manifest recovered'))
    exposure=csvread(out/'model69_possible_exposure_sensitivity.csv');assert sum(int(r['source_tiles']) for r in exposure if r['model_id']=='historical-model69')==116
    write(out/'training_stop_record.json',dict(status='training_stopped_at_user_request',last_observed_run='unet-rgb-s123',last_observed_global_step=14600,last_observed_sampling_epoch=31.397849462365592,terminated_pids=[33388,34336,21140],statement='Saved checkpoints preserved; later processes in this audit perform inference/analysis only. No training restart authorized. Last observation is not a claim that unsaved updates were checkpointed.'))
    write(out/'DELIVERY_CHECKS.json',dict(status='passed',models=len(models),sources=1162,validation_sources=116,probability_cache_files=len(cache),all_input_checkpoint_and_source_hashes_unchanged=True,all_cached_probabilities_and_masks_valid=True,reproduction_passed=len([r for r in reproduction if r['status']=='passed']),historical_missing_reference_metrics=6,pairwise_comparisons=len(models)*(len(models)-1)//2,review_panels_indexed=30,training_restarted=False))
    from .report import run as report
    cfg=read(out/'config_resolved.yaml');report(cfg,out)
    text=(source_path(out/'REPORT.md')).read_text(encoding='utf-8');broken=[]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if target.startswith(('http:','https:','#')):continue
        if not (source_path(out/target.split('#')[0])).exists():broken.append(target)
    assert not broken,broken
    artifacts=read(out/'artifact_manifest.json');assert not artifacts['missing']
    for row in artifacts['files']:
        assert digest(out/row['path'])==row['sha256'],row['path']
    print(f"DELIVERY VERIFIED: {len(models)} models, {len(cache)} probability caches, 30 indexed panels; no broken report links",flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(ROOT/a.output)
