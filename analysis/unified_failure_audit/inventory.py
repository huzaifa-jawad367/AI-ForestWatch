from .common import *
import pickle


def candidates():
    found=[]
    roots=[EXP/'jobs',EXP/'rgb-segformer/jobs',EXP/'architecture-improvement/runs']
    for root in roots:
        for path in sorted(root.glob('*/config.json')):
            cfg=read(path);name=path.parent.name
            checkpoint=path.parent/'artifacts/models'/cfg['name']/cfg['arch']['type']/name/'checkpoints/best_val_loss.pth'
            found.append((name,path,cfg,checkpoint))
    path=EXP/'diagnostics/followup-dropout02/config.json'
    if path.exists():
        cfg=read(path)
        for checkpoint in path.parent.glob('artifacts/models/*/*/*/checkpoints/best_val_loss.pth'):
            found.append((checkpoint.parent.parent.name,path,cfg,checkpoint))
    return found


def run(cfg,out):
    import torch,subprocess
    from utils.training_protocol import load_checkpoint
    from scipy.ndimage import label
    from .metrics import known_boundary
    from base.datagen import get_indices
    source_manifest=read(EXP/'split_manifest.json')
    small=read(ROOT/'config/protocol_v3/artifacts/small/split.json')
    small_split={name:split for split,s in small['splits'].items() for name in s['file_ids']}
    small_hash={};small_root=ROOT/'Data/train/training_2015_pickled_data_18bands'
    for name in small['files']:
        image,y=load_arrays(small_root/name)
        key=array_hash(np.nan_to_num(image[:,:,:11]).astype(np.float32))+array_hash(y)
        small_hash.setdefault(key,[]).append((name,small_split[name]))
    source_rows=[];data_rows=[];seen_hash={};old_membership=[]
    for split,s in source_manifest['splits'].items():
        for i,name in enumerate(s['file_ids']):
            path=ROOT/source_manifest['data_dir']/name
            actual=digest(path);assert actual==source_manifest['files'][name]['sha256'],name
            image,y=load_arrays(path);valid=y!=255;forest=y==1
            key=array_hash(np.nan_to_num(image[:,:,:11]).astype(np.float32))+array_hash(y)
            matches=small_hash.get(key,[])
            for old,oldsplit in matches:old_membership.append(dict(source_id=name,large_split=split,small_source_id=old,small_split=oldsplit,match='identical float32 first 11 bands and encoded mask'))
            components,count=label(forest);sizes=np.bincount(components.ravel())[1:]
            _,unknown_components=label(~valid)
            row=dict(source_id=name,path=str(path),sha256=actual,image_sha256=array_hash(image),mask_sha256=array_hash(y),region=region(name),region_provenance='filename prefix; not verified geographic holdout',split=split,shape='256x256',raw_channels=image.shape[2],valid_pixels=int(valid.sum()),forest_pixels=int(forest.sum()),nonforest_pixels=int((y==0).sum()),valid_fraction=float(valid.mean()),forest_prevalence=float(forest.sum()/max(valid.sum(),1)),small_subset_exact=bool(matches),small_splits=';'.join(sorted(set(m[1] for m in matches))),same_filename_in_small=name in small['files'],duplicate_source_content_of=seen_hash.get(actual,''),geospatial_metadata='pickle lacks per-source CRS/affine/date')
            seen_hash[actual]=name;source_rows.append(row)
            audit=dict(**row,forest_components=int(count),largest_forest_component=int(sizes.max()) if len(sizes) else 0,unknown_components=int(unknown_components),known_boundary_pixels=int(known_boundary(y).sum()))
            expanded=get_indices(np.nan_to_num(image).copy()) if image.shape[2]<18 else image
            for band in range(18):
                a=expanded[:,:,band];finite=np.isfinite(a);values=a[finite]
                audit.update({f'b{band+1}_finite_fraction':float(finite.mean()),f'b{band+1}_mean':float(values.mean()) if len(values) else None,f'b{band+1}_sd':float(values.std()) if len(values) else None})
                if len(values):
                    for q,value in zip((1,5,50,95,99),np.percentile(values,[1,5,50,95,99])):audit[f'b{band+1}_q{q}']=float(value)
            data_rows.append(audit)
            if i%100==0:status(out,'inventory_sources',split=split,source=i,total=len(s['file_ids']))
    table(out/'source_inventory.csv',source_rows);table(out/'dataset_audit.csv',data_rows);table(out/'small_large_membership.csv',old_membership)
    inventory=[];records=[]
    for name,path,config,checkpoint in candidates():
        available=checkpoint.exists() and not name.endswith('-smoke')
        row=dict(model_id=name,architecture=config['arch']['type'],modality='RGB' if len(config['train_data_loader']['args']['bands'])==3 else 'MS',seed=config['seed'],checkpoint_path=str(checkpoint),checkpoint_relative=str(checkpoint.relative_to(ROOT)),selection='minimum validation focal loss',historical=False,training_split_sha256=config['train_data_loader']['args']['split_manifest_sha256'],normalization_sha256=config['train_data_loader']['args']['normalization_sha256'],channel_order=str(config['train_data_loader']['args']['bands']),class_order='0 nonforest, 1 forest',source_labels='0 unknown, 1 nonforest, 2 forest',output='logits and softmax probabilities',input_size='128x128',eligible=available,reason='' if available else 'checkpoint unavailable',config_sha256=digest(path),preprocessing='recorded train normalization; clip 10',training_membership='known by frozen source manifest',completion='completed' if (path.parent/'result.json').exists() or root_completed(path.parent) else 'interrupted; frozen best available minimum-val-loss checkpoint')
        if available:
            ckpt=load_checkpoint(checkpoint,map_location='cpu');row.update(checkpoint_sha256=digest(checkpoint),epoch=ckpt.get('budget_epoch',ckpt.get('epoch')),step=ckpt.get('global_step'))
            assert row['training_split_sha256']==digest(EXP/'split_manifest.json'),name
            records.append(dict(**row,config=config,config_path=str(path)))
            del ckpt
        if name.endswith('-smoke'):row['reason']='excluded diagnostic smoke run; not a trained comparison model'
        inventory.append(row)
    historical=ROOT/'Data/models/model_69_topologyENC_4_DEC_4_lr1e-06_bands18.pt'
    row=dict(model_id='historical-model69',architecture='historical-UNet',modality='MS',seed='',checkpoint_path=str(historical),checkpoint_relative=str(historical.relative_to(ROOT)),checkpoint_sha256=digest(historical),selection='authors supplied checkpoint; original selection unknown',historical=True,training_membership='unknown; possible prior exposure',training_split_sha256='unknown',normalization_sha256='none historical raw inputs',channel_order=str(list(range(1,19))),class_order='0 nonforest, 1 forest',source_labels='0 unknown, 1 nonforest, 2 forest',output='logits and softmax probabilities',input_size='128x128',eligible=True,preprocessing='historical raw 18 channels; derive indices for 11-band source; no fitted normalization',preprocessing_uncertainty=True,completion='historical artifact')
    inventory.append(row);records.append(dict(**row,config=None,config_path=None))
    table(out/'inventory.csv',inventory);write(out/'models.json',records)
    comparisons=[]
    for a in records:
        for b in records:
            clean=not a['historical'] and not b['historical']
            comparisons.append(dict(model_a=a['model_id'],model_b=b['model_id'],same_pixels=True,same_modality=a['modality']==b['modality'],same_preprocessing=clean and a['modality']==b['modality'],matched_seed=clean and a['seed']==b['seed'],comparison='historical descriptive; membership unknown' if not clean else 'modality/architecture confounded' if a['modality']!=b['modality'] else 'same modality; architecture recipe/seed may differ'))
    table(out/'comparability_matrix.csv',comparisons)
    inventory_text='# Checkpoint and source inventory\n\n'+f'{len(records)} eligible checkpoint artifacts; {len(source_rows)} source tiles. Full numerical model-load preflight pending before Gate A.\n\nSource label mapping verified in utils/labels.py, model/segmentation_metrics.py and base/datagen.py: raw 0 ignored, raw 1 nonforest, raw 2 forest. Softmax channel 1 is forest. This is annotation semantics, not independent validation of annotation correctness.\n\nCheckpoint and source hashes are in inventory.csv and source_inventory.csv. Partial runs are explicitly marked. Models use their own frozen normalization and channels. Model 69 remains eligible with unknown training membership and uncertain historical preprocessing, using the previously validated raw-input path.\n'
    (out/'INVENTORY.md').write_text(inventory_text,encoding='utf-8')
    (out/'model69_provenance.md').write_text('# Historical Model 69 provenance\n\nThe supplied state dictionary is reconstructed with the repository ENC_4_DEC_4 Vanilla UNet, 18 inputs and 2 outputs, matching the earlier strict-load inference path. Raw 18-channel inputs (11 physical bands plus seven derived indices), no fitted normalization, softmax channel 1 = forest. Preprocessing is defensible from the prior evaluator but original training recipe/membership remains unresolved. All evaluation tile memberships are **unknown**, never held out. Prior exposure is possible, not demonstrated. Strict load and reference-metric reproduction are required gates.\n',encoding='utf-8')
    write(out/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),config_sha256=digest(cfg['_config_path'])))
    status(out,'inventory_complete',models=len(records),sources=len(source_rows))


def root_completed(root):
    return root.parent==EXP/'jobs' and any(root.glob('artifacts/models/*/*/*/training_summary.json'))
