"""Evaluate three checkpoints on a non-overlapping 2x2 crop tiling of 117 tiles."""
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from base import BaseTrainDataset
import evaluate as evaluation
import model.loss as losses
import model.model as architectures
from utils.training_protocol import load_normalization, load_checkpoint


from Docs.document_paths import source_path

def raw_tensor(array):
    return ToTensor()(array).float()


def main():
    output = ROOT/'Ablations/Sampling-Strategy/max-sampling-p50/test-comparison'
    map_path = ROOT/'Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree/test_datamap.pkl'
    tile_paths, _ = pickle.load(map_path.open('rb'), encoding='latin1')
    tile_paths = list(dict.fromkeys(str((ROOT/Path(p)).resolve()) for p in tile_paths))
    if len(tile_paths) != 117:
        raise ValueError(f'Expected 117 unique source tiles, found {len(tile_paths)}')
    runs = [
        ('Original stride-8', 'original-stride-8', ROOT/'saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42_complete_2'),
        ('Random-16', 'random-16', ROOT/'Ablations/Sampling-Strategy/max-sampling-p50/runs/random-16/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42'),
    ]
    configs = [json.loads((source_path(folder/'config.json')).read_text()) for _,_,folder in runs]
    for config in configs:
        config['train_data_loader']['args'].setdefault('num_workers',0)
    args = configs[0]['train_data_loader']['args']
    if configs[0]['train_data_loader'] != configs[1]['train_data_loader']:
        raise ValueError('V3 models have different input preprocessing')
    norm = load_normalization(args['normalization_path'],args['normalization_sha256'],
                             args['split_manifest_sha256'],args['bands'])
    coords = [(p,r,c) for p in tile_paths for r in (0,128) for c in (0,128)]
    dataset = BaseTrainDataset(tile_paths,None,128,128,args['bands'],2,True,mode='test',
                               transforms=ToTensor(),frozen_samples=coords,
                               normalization=norm,input_clip=args['input_clip'])
    for p in tile_paths:
        image, mask = dataset.cache[p]
        if image.shape[:2] != (256,256) or mask.shape != (256,256):
            raise ValueError(f'Expected 256x256 source tile: {p}; got {image.shape}, {mask.shape}')
    if len(dataset)!=117*4:
        raise ValueError(f'Expected 468 non-overlapping crops, got {len(dataset)}')
    loader=DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0)
    coordinate_hash=hashlib.sha256(json.dumps(coords).encode()).hexdigest()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint=ROOT/'Data/models/model_69_topologyENC_4_DEC_4_lr1e-06_bands18.pt'
    all_runs=[(label,key,folder,config) for (label,key,folder),config in zip(runs,configs)]
    all_runs.append(('Model 69 (.pt)','historical-model69',None,configs[0]))
    results=[]
    for label,key,folder,config in all_runs:
        if key=='historical-model69':
            dataset.normalization=None
            dataset.transforms=raw_tensor
            model=architectures.UNet(**config['arch']['args'])
            model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
            model=model.to(device)
            model_checkpoint=checkpoint
            epoch=None
            preprocessing='Raw 18 bands/indices, float32, no standardization or clipping (historical loader)'
        else:
            dataset.normalization=norm
            dataset.transforms=ToTensor()
            model_checkpoint=folder/'model_best.pth'
            model=evaluation.build_model(config,model_checkpoint,device)
            epoch=load_checkpoint(model_checkpoint,map_location='cpu')['epoch']
            preprocessing='Fitted v3 training normalization and input clipping'
        print(f'Evaluating {label}: {len(dataset)} non-overlapping crops',flush=True)
        loss,metrics,report,confusion,additional,_,_=evaluation.evaluate(
            model,loader,getattr(losses,config['loss']),[],device,use_amp=False,
            unknown_label=0,ignore_index=-100,boundary_dilation_ratio=0.02)
        result=dict(model=label,checkpoint=str(model_checkpoint),checkpoint_epoch=epoch,
                    checkpoint_sha256=hashlib.sha256(model_checkpoint.read_bytes()).hexdigest(),
                    checkpoint_rule='min val_loss' if epoch is not None else 'unknown; weights-only checkpoint',
                    test_datamap=str(map_path),test_datamap_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
                    source_tiles=len(tile_paths),tile_shape=[256,256],crop_shape=[128,128],
                    crops_per_tile=4,test_crops=len(dataset),test_batches=len(loader),stride=128,
                    coordinates=[[r,c] for _,r,c in coords],coordinates_sha256=coordinate_hash,
                    preprocessing=preprocessing,precision='fp32',loss=loss,metrics=metrics,
                    additional_metrics=additional,confusion_matrix=confusion.tolist(),
                    classification_report=report)
        (output/f'nonoverlap-{key}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2),flush=True)
        results.append(result)
        del model
        if device.type=='cuda': torch.cuda.empty_cache()
    names=['Original stride-8','Random-16','Model 69 (.pt)']
    labels=['Focal loss ↓','Accuracy','Forest precision','Forest recall','Forest F1 / Dice','Forest IoU','mIoU','Forest Boundary IoU','Mean Boundary IoU']
    def metric_values(r):
        a,m=r['additional_metrics'],r['metrics']
        return [r['loss'],m['accuracy'],m['precision'],m['recall'],a['dice_per_class']['Forest'],
                a['iou_per_class']['Forest'],a['mean_iou'],a['boundary_iou_per_class']['Forest'],a['mean_boundary_iou']]
    vals=list(map(metric_values,results))
    path=output/'RESULTS.md'
    text=source_path(path).read_text(encoding='utf-8').split('## Non-overlapping full-tile test')[0].rstrip()
    lines=['','## Non-overlapping full-tile test','',
           f'The same 117 source tiles from `{map_path.relative_to(ROOT).as_posix()}` are each divided into four disjoint 128×128 quadrants: origins (0,0), (0,128), (128,0), (128,128). Total: 468 crops, covering all 256×256 pixels in every tile.',
           'Original stride-8 and Random-16 use their fitted v3 normalization. Model 69 uses raw inputs from its historical loader; its original training split is unknown. All use the same crop coordinates, FP32 evaluation, masked unknown labels, and aggregate metric implementation.','',
           '| Metric | '+' | '.join(names)+' |','| --- | ---: | ---: | ---: |']
    for i,label in enumerate(labels):
        lines.append('| '+label+' | '+' | '.join(f'{v[i]:.6f}' for v in vals)+' |')
    lines+=['',f'Labelled pixels: {results[0]["additional_metrics"]["labelled_pixels"]:,}. Metrics aggregate the four separate crops per tile; crop-edge pixels are excluded from Boundary IoU per the shared metric implementation.',
            'Because this uses non-overlapping quadrants, it differs from the dense stride-8 tables above. Model 69 results are descriptive; its checkpoint has no training provenance, so data leakage cannot be ruled out.']
    path.write_text(text+'\n'+'\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': main()
