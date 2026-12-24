"""Add the historical raw-input UNet to both existing stride-8 test tables."""
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from base import BaseTrainDataset
import evaluate as evaluation
import model.model as architectures
import model.loss as losses


from Docs.document_paths import source_path

def raw_tensor(array):
    return ToTensor()(array).float()


def metric_values(result):
    a, m = result['additional_metrics'], result['metrics']
    return [result['loss'], m['accuracy'], m['precision'], m['recall'],
            a['dice_per_class']['Forest'], a['iou_per_class']['Forest'], a['mean_iou'],
            a['boundary_iou_per_class']['Forest'], a['mean_boundary_iou']]


def main():
    output = ROOT/'Ablations/Sampling-Strategy/max-sampling-p50/test-comparison'
    checkpoint = ROOT/'Data/models/model_69_topologyENC_4_DEC_4_lr1e-06_bands18.pt'
    config = json.loads((source_path(ROOT/'saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42_complete_2/config.json')).read_text())
    args = config['train_data_loader']['args']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = architectures.UNet(**config['arch']['args'])
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model = model.to(device)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    small_loader = evaluation.build_test_loader(config)
    small_loader.dataset.normalization = None
    small_loader.dataset.transforms = raw_tensor
    map_path = ROOT/'Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree/test_datamap.pkl'
    sources, saved_samples = pickle.load(map_path.open('rb'), encoding='latin1')
    seed_samples = [(str((ROOT/Path(p)).resolve()), r, c) for p,r,c in saved_samples]
    large = BaseTrainDataset(sources, None, 8, 128, args['bands'], 2, True, mode='test',
                             transforms=raw_tensor, frozen_samples=seed_samples, normalization=None)
    large.all_images = [(p,r,c) for p in dict.fromkeys(p for p,_,_ in seed_samples)
                        for r in range(0, large.cache[p][1].shape[0]-128, 8)
                        for c in range(0, large.cache[p][1].shape[1]-128, 8)]
    large.total_images = len(large.all_images)
    large_loader = DataLoader(large, batch_size=32, shuffle=False, num_workers=0)
    results = []
    for name, loader, existing_name in [('small',small_loader,'original-stride-8.json'),
                                         ('leakfree-stride8',large_loader,'original-stride-8-leakfree-datamap.json')]:
        print(f'Evaluating model 69 on {name}: {len(loader.dataset)} crops', flush=True)
        loss, metrics, report, confusion, additional, _, _ = evaluation.evaluate(
            model, loader, losses.focal_loss2d, [], device, use_amp=False,
            unknown_label=0, ignore_index=-100, boundary_dilation_ratio=0.02)
        existing = json.loads((source_path(output/existing_name)).read_text())
        if additional['labelled_pixels'] != existing['additional_metrics']['labelled_pixels']:
            raise ValueError('Labelled pixel counts differ from existing table')
        if len(loader.dataset) != existing['test_crops']:
            raise ValueError('Crop counts differ from existing table')
        result = dict(model='model_69_topologyENC_4_DEC_4_lr1e-06_bands18.pt',
                      checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash,
                      checkpoint_epoch=None, original_training_split='unknown',
                      preprocessing='Raw 18 bands/indices; float32, no standardization or clipping, matching historical loader',
                      preprocessing_evidence='old code/dataset.py: get_dataloaders_generated_data and toTensor',
                      loss_function='Corrected focal loss evaluated on logits; unknown labels masked',
                      test_set=name, test_crops=len(loader.dataset), test_batches=len(loader), precision='fp32',
                      crop_coordinates_sha256=hashlib.sha256(json.dumps(loader.dataset.all_images).encode()).hexdigest(),
                      loss=loss, metrics=metrics, additional_metrics=additional,
                      confusion_matrix=confusion.tolist(), classification_report=report)
        (output/f'historical-model69-{name}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        results.append(result)
        print(json.dumps(result,indent=2),flush=True)
    path = output/'RESULTS.md'
    text = source_path(path).read_text(encoding='utf-8')
    text = text.replace('Both retained checkpoints selected by minimum validation loss (epoch 1).',
                        'Original stride-8 and Random-16 checkpoints selected by minimum validation loss (epoch 1).')
    text = text.replace('Both checkpoints are selected by minimum validation loss (epochs 1 and 1).',
                        'Original stride-8 and Random-16 checkpoints are selected by minimum validation loss (epochs 1 and 1).')
    text = text.replace('Training normalization, derived spectral indices, unknown masking and FP32 are preserved.',
                        'Original stride-8 and Random-16 retain their training normalization. Derived spectral indices, unknown masking and FP32 are preserved for all models; model 69 input preprocessing is described below.')
    note_marker = '## Historical model 69 evaluation notes'
    text = text.split(note_marker)[0].rstrip()
    new_lines = []
    table = -1
    metric = 0
    for line in text.splitlines():
        if line.startswith('| Metric |'):
            table += 1
            metric = 0
            parts = [p.strip() for p in line.split('|')[1:-1]]
            if 'Model 69 (.pt)' in parts:
                parts.remove('Model 69 (.pt)')
            parts.insert(3, 'Model 69 (.pt)')
            line = '| ' + ' | '.join(parts) + ' |'
        elif line.startswith('| ---'):
            line = '| --- | ---: | ---: | ---: | ---: |'
        elif line.startswith('| ') and table >= 0:
            parts = [p.strip() for p in line.split('|')[1:-1]]
            if len(parts) == 5:
                del parts[3]
            parts.insert(3, f'{metric_values(results[table])[metric]:.6f}')
            metric += 1
            line = '| ' + ' | '.join(parts) + ' |'
        new_lines.append(line)
    if table != 1:
        raise ValueError('Expected two comparison tables')
    new_lines += ['', note_marker, '',
                  f'Checkpoint: `{checkpoint.relative_to(ROOT).as_posix()}`. Weights load strictly into the 18-band ENC_4_DEC_4 UNet with two output classes.',
                  'Model 69 uses raw bands and spectral indices, as in the historical loader; the two v3 models use their fitted training normalization. All three use identical stride-8 crop coordinates within each table, FP32, masked unknown labels, and the same global metrics and corrected focal loss.',
                  'This weights-only file contains no epoch, training config, split, or checkpoint-selection metadata. The filename does not verify the training epoch. Its results cannot establish performance on independent held-out data because its original training split is unknown.']
    path.write_text('\n'.join(new_lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
