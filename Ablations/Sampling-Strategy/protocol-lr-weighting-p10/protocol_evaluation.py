"""Descriptive test reporting after validation-only decisions are frozen."""
import copy
import hashlib
import json
import pickle
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from base import BaseTrainDataset
import evaluate as evaluation
from protocol_trainer import FocalRecorder
from utils.training_protocol import load_normalization, load_checkpoint

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def evaluate_job(job):
    frozen=HERE/'FINAL_RECIPE.json'
    if not frozen.exists():raise ValueError('Recipe must freeze before evaluating tests')
    frozen_hash=hashlib.sha256(frozen.read_bytes()).hexdigest()
    config=read(HERE/'jobs'/job/'config.json')
    folder=HERE/'jobs'/job/'models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42'
    checkpoint=folder/'model_best.pth'
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=evaluation.build_model(config,checkpoint,device)
    state=load_checkpoint(checkpoint,map_location='cpu')
    epoch=state['epoch'];del state
    small=evaluation.build_test_loader(config)
    map_path=ROOT/'Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree/test_datamap.pkl'
    sources,saved=pickle.load(map_path.open('rb'),encoding='latin1')
    paths=list(dict.fromkeys(str((ROOT/Path(p)).resolve()) for p,_,_ in saved))
    args=config['train_data_loader']['args']
    norm=load_normalization(args['normalization_path'],args['normalization_sha256'],args['split_manifest_sha256'],args['bands'])
    initial=[(p,0,0) for p in paths]
    large=BaseTrainDataset(paths,None,8,128,args['bands'],2,True,mode='test',transforms=ToTensor(),
                           frozen_samples=initial,normalization=norm,input_clip=args['input_clip'])
    for p in paths:
        if large.cache[p][1].shape!=(256,256):raise ValueError('Expected 256x256 source tiles')
    large.all_images=[(p,r,c) for p in paths for r in range(0,128,8) for c in range(0,128,8)]
    large.total_images=len(large.all_images)
    quadrants=copy.copy(large)
    quadrants.all_images=[(p,r,c) for p in paths for r in (0,128) for c in (0,128)]
    quadrants.total_images=len(quadrants.all_images)
    loaders=[('small-stride8',small),('117-tiles-stride8',DataLoader(large,batch_size=32,shuffle=False,num_workers=0)),
             ('117-tiles-nonoverlap',DataLoader(quadrants,batch_size=32,shuffle=False,num_workers=0))]
    tests=HERE/'jobs'/job/'tests';tests.mkdir(exist_ok=True)
    for name,loader in loaders:
        focal=FocalRecorder(config['protocol_ablation']['class_weights']);focal.reset('test')
        loss,metrics,report,confusion,additional,_,_=evaluation.evaluate(model,loader,focal,[],device,use_amp=False,
            unknown_label=0,ignore_index=-100,boundary_dilation_ratio=0.02)
        result=dict(job=job,test_set=name,checkpoint=str(checkpoint),checkpoint_epoch=epoch,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            frozen_validation_recipe_sha256=frozen_hash,test_used_for_selection=False,
            test_crops=len(loader.dataset),source_tiles=len(loader.dataset.cache),precision='fp32',
            coordinates_sha256=hashlib.sha256(json.dumps(loader.dataset.all_images).encode()).hexdigest(),
            loss=loss,metrics=metrics,additional_metrics=additional,focal_diagnostics=focal.stats('test'),
            confusion_matrix=confusion.tolist(),classification_report=report,
            class_weights=config['protocol_ablation']['class_weights'])
        (tests/(name+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2),flush=True)
    if hashlib.sha256(frozen.read_bytes()).hexdigest()!=frozen_hash:raise ValueError('Recipe changed during test evaluation')
    build_test_report()


def build_test_report():
    jobs=['lr-3e-4','lr-1e-4','lr-5e-5','weighting-W1']
    lines=['# Descriptive test results after validation-only protocol selection','',
           'These tables reproduce the three sampling protocols in the earlier [RESULTS.md](../max-sampling-p50/test-comparison/RESULTS.md). Tests do not determine LR, weights, or checkpoints.',
           'All models here use their fitted training normalization, FP32, corrected focal loss and masked unknown labels. Loss is each run\'s objective; common unweighted loss is provided for W0/W1 comparison. W0 at the selected LR is the corresponding LR-job column, not a separately trained model.']
    for name in ['small-stride8','117-tiles-stride8','117-tiles-nonoverlap']:
        available=[(j,HERE/'jobs'/j/'tests'/(name+'.json')) for j in jobs]
        values=[(j,read(p)) for j,p in available if p.exists()]
        lines+=['',f'## {name}','', '| Metric | '+' | '.join(j for j,_ in values)+' |',
                '| --- | '+' | '.join('---:' for _ in values)+' |']
        rows=[('Objective focal loss',lambda r:r['loss']),
              ('Common unweighted focal loss',lambda r:r['focal_diagnostics']['common_unweighted_focal_loss']),
              ('Accuracy',lambda r:r['metrics']['accuracy']),('Forest precision',lambda r:r['metrics']['precision']),
              ('Forest recall',lambda r:r['metrics']['recall']),('Forest F1 / Dice',lambda r:r['metrics']['f1_score']),
              ('Forest IoU',lambda r:r['additional_metrics']['iou_per_class']['Forest']),
              ('mIoU',lambda r:r['additional_metrics']['mean_iou']),
              ('Forest Boundary IoU',lambda r:r['additional_metrics']['boundary_iou_per_class']['Forest']),
              ('Mean Boundary IoU',lambda r:r['additional_metrics']['mean_boundary_iou'])]
        for label,func in rows:
            lines.append('| '+label+' | '+' | '.join(f'{func(r):.6f}' for _,r in values)+' |')
        if values:lines+=['',f'Crops: {values[0][1]["test_crops"]:,}; labelled crop-pixels: {values[0][1]["additional_metrics"]["labelled_pixels"]:,}.']
    (HERE/'TEST_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
