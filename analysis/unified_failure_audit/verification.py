"""Post-report audit checks and image-quality measurements; no training."""
from .common import *
from .metrics import *
import unittest


def run(out):
    import torch,importlib.metadata,shutil
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from . import tests
    with (out/'test_logs.txt').open('w',encoding='utf-8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
    assert result.wasSuccessful()
    from .inference import predictions
    record=next(r for r in read(out/'models.json') if r['model_id']=='vanilla-unet-ms-s42')
    sources=csvread(out/'source_inventory.csv');source=next(r for r in sources if r['split']=='val')['source_id']
    a=next(predictions(record,[source]));b=next(predictions(record,[source]))
    np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
    write(out/'determinism_check.json',dict(status='passed',model=record['model_id'],source_id=source,probability_sha256=array_hash(a[2]),repeat_probability_sha256=array_hash(b[2]),exact_float32_equal=True,protocol='two fresh strict-load eval-mode one-source runs, same batch shape'))
    quality=[]
    for row in sources:
        image,y=load_arrays(row['path']);raw=np.nan_to_num(image[:,:,:11]).astype(np.float64);valid=y!=255
        visible=raw[:,:,1:4].mean(2);green=raw[:,:,2];red=raw[:,:,3];nir=raw[:,:,4];swir=raw[:,:,5]
        ndvi=np.divide(nir-red,nir+red,out=np.zeros_like(nir),where=(nir+red)!=0)
        ndsi=np.divide(green-swir,green+swir,out=np.zeros_like(green),where=(green+swir)!=0)
        item=dict(source_id=row['source_id'],region=row['region'],split=row['split'])
        for label,mask in [('valid',valid),('forest',y==1),('nonforest',y==0)]:
            item[f'{label}_support']=int(mask.sum())
            for name,values in [('visible_mean',visible),('ndvi_mean',ndvi),('ndsi_mean',ndsi),('dark_fraction',visible<.05),('bright_fraction',visible>.3),('snowlike_fraction',(ndsi>.4)&(visible>.2))]:item[f'{label}_{name}']=float(values[mask].mean()) if mask.any() else None
        for band in range(9):
            item[f'b{band+1}_zero_fraction']=float((raw[:,:,band]==0).mean());item[f'b{band+1}_outside_0_1_fraction']=float(((raw[:,:,band]<0)|(raw[:,:,band]>1)).mean())
        quality.append(item)
    table(out/'image_quality_proxies.csv',quality)
    (out/'image_quality_notes.md').write_text('Quality proxies are unvalidated heuristics, not QA flags: visible = mean of Landsat blue/green/red bands 2/3/4; dark <0.05, bright >0.3; snowlike = green–SWIR1 normalized difference >0.4 and visible >0.2. These do not establish cloud/snow/shadow or label correctness. Reported separately for known forest/nonforest pixels, excluding unknown labels. Raw-band zeros and outside-[0,1] fractions are descriptive; no masking or data editing was applied.\n',encoding='utf-8')
    valid_rows=[r for r in csvread(out/'per_tile_metrics.csv') if r['model_id']==record['model_id']]
    assert len(valid_rows)==116 and len({r['source_id'] for r in valid_rows})==116
    regions={}
    for r in valid_rows:
        regions.setdefault(r['region'],np.zeros(4,np.int64));regions[r['region']]+=np.array([int(r[k]) for k in ('tn','fp','fn','tp')])
    np.testing.assert_array_equal(sum(regions.values()),np.array([[int(r[k]) for k in ('tn','fp','fn','tp')] for r in valid_rows]).sum(0))
    write(out/'post_run_verification.json',dict(status='passed',tests=result.testsRun,exact_repeat_inference=True,source_tiles=116,whole_region_reaggregation_exact=True,quality_sources=len(quality)))
    source_paths=['base/base_dataset.py','base/datagen.py','utils/labels.py','utils/training_protocol.py','model/model.py','model/models/unet.py','model/models/se_blocks.py','model/models/segformer.py','model/segmentation_metrics.py','Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/run_experiment_B.py','Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/models.py','Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/diagnostics/run_diagnostics.py']
    code=[]
    for name in source_paths:
        path=ROOT/name;target=out/'source_code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        code.append(dict(path=name,sha256=digest(path),snapshot=str(target.relative_to(out))))
    write(out/'source_code_manifest.json',code)
    manifest_hash=digest(out/'source_code_manifest.json')
    inventory=csvread(out/'inventory.csv')
    for row in inventory:row['preprocessing_and_architecture_code_manifest_sha256']=manifest_hash
    table(out/'inventory.csv',inventory)
    for record in read(out/'models.json'):
        if record['historical']:continue
        path=Path(record['config']['train_data_loader']['args']['normalization_path']);expected=record['normalization_sha256'];assert digest(path)==expected
        target=out/'normalization_snapshots'/f'{expected}.json';target.parent.mkdir(exist_ok=True);shutil.copyfile(path,target)
    environment=read(out/'environment.json');environment['packages']={name:importlib.metadata.version(name) for name in ('torch','torchvision','transformers','numpy','scipy','tifffile')};write(out/'environment.json',environment)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(ROOT/a.output)
