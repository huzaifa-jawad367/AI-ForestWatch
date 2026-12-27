"""Evaluate both retained models with stride-8 crops on datamap test sources."""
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
from utils.training_protocol import load_normalization, load_checkpoint


from Docs.document_paths import source_path

def main():
    output = ROOT / 'Ablations/Sampling-Strategy/max-sampling-p50/test-comparison'
    map_path = ROOT / 'Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree/test_datamap.pkl'
    sources, samples = pickle.load(map_path.open('rb'), encoding='latin1')
    runs = [
        ('original-stride-8', ROOT / 'saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42_complete_2'),
        ('random-16', ROOT / 'Ablations/Sampling-Strategy/max-sampling-p50/runs/random-16/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42'),
    ]
    configs = [json.loads((source_path(folder/'config.json')).read_text()) for _, folder in runs]
    for config in configs:
        config['train_data_loader']['args'].setdefault('num_workers', 0)
    if configs[0]['train_data_loader'] != configs[1]['train_data_loader']:
        raise ValueError('Models have different preprocessing settings')
    args = configs[0]['train_data_loader']['args']
    normalization = load_normalization(args['normalization_path'], args['normalization_sha256'],
                                       args['split_manifest_sha256'], args['bands'])
    frozen = [(str((ROOT/Path(p)).resolve()), r, c) for p, r, c in samples]
    dataset = BaseTrainDataset(sources, None, 8, args['model_input_size'], args['bands'],
                               args['num_classes'], args['one_hot'], mode='test',
                               transforms=ToTensor(), frozen_samples=frozen,
                               normalization=normalization, input_clip=args['input_clip'])
    crop_size = args['model_input_size']
    dense = []
    for p in dict.fromkeys(p for p, _, _ in frozen):
        _, mask = dataset.cache[p]
        # Match the existing fixed grid: upper bound excluded, origins 0..120
        # on a 256x256 tile. Do not add the endpoint at 128.
        for r in range(0, mask.shape[0] - crop_size, 8):
            for c in range(0, mask.shape[1] - crop_size, 8):
                dense.append((p, r, c))
    if not dense:
        raise ValueError('No stride-8 test crops')
    dataset.all_images = dense
    dataset.total_images = len(dense)
    for p, r, c in dense:
        image, mask = dataset.cache[p]
        if r < 0 or c < 0 or r+crop_size > mask.shape[0] or c+crop_size > mask.shape[1]:
            raise ValueError(f'Invalid crop: {p}, {r}, {c}')
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    print(f'Stride-8 evaluation: {len(dataset.cache)} source tiles, {len(dataset)} crops, {len(loader)} batches', flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest = json.loads((source_path(ROOT/args['split_manifest'])).read_text())
    names = {Path(p).name for p in sources}
    overlap = {mode: sorted(names & {Path(p).name for p in manifest['splits'][mode]['file_ids']})
               for mode in ('train', 'val', 'test')}
    results = []
    for (name, folder), config in zip(runs, configs):
        checkpoint = folder/'model_best.pth'
        model = evaluation.build_model(config, checkpoint, device)
        loss, metrics, report, confusion, additional, _, _ = evaluation.evaluate(
            model, loader, getattr(losses, config['loss']), [], device, use_amp=False,
            unknown_label=config['trainer'].get('unknown_label',0),
            ignore_index=config['trainer'].get('ignore_index',-100),
            boundary_dilation_ratio=config['trainer'].get('boundary_dilation_ratio',0.02))
        state = load_checkpoint(checkpoint, map_location='cpu')
        result = dict(strategy=name, checkpoint=str(checkpoint), checkpoint_epoch=state['epoch'],
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      checkpoint_rule='min val_loss', datamap=str(map_path),
                      datamap_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
                      source_tiles=len(dataset.cache), test_crops=len(dataset), test_batches=len(loader),
                      sampling=dict(stride=8, crop_size=crop_size, upper_bound_excluded=True,
                                    coordinates_sha256=hashlib.sha256(json.dumps(dense).encode()).hexdigest()),
                      precision='fp32', training_preprocessing=args,
                      source_filename_overlap_with_training_protocol=overlap,
                      loss=loss, metrics=metrics, additional_metrics=additional,
                      confusion_matrix=confusion.tolist(), classification_report=report)
        (output/f'{name}-leakfree-datamap.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2),flush=True)
        results.append(result)
        del model, state
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    def values(r):
        a,m = r['additional_metrics'],r['metrics']
        return [r['loss'],m['accuracy'],m['precision'],m['recall'],a['dice_per_class']['Forest'],
                a['iou_per_class']['Forest'],a['mean_iou'],a['boundary_iou_per_class']['Forest'],a['mean_boundary_iou']]
    first,second = map(values,results)
    labels=['Focal loss','Accuracy','Forest precision','Forest recall','Forest F1 / Dice',
            'Forest IoU','mIoU','Forest Boundary IoU','Mean Boundary IoU']
    marker='## Additional test: seed42 leakfree datamap'
    report_path=output/'RESULTS.md'
    existing=source_path(report_path).read_text(encoding='utf-8').split(marker)[0].rstrip()
    lines=['',marker,'',f'Datamap: `{map_path.relative_to(ROOT).as_posix()}`.',
           f'The datamap supplies the fixed test source tiles. Evaluation uses {len(dataset):,} dense 128×128 crops at stride 8 over {len(dataset.cache)} source tiles, matching the original fixed-grid convention (origins 0, 8, …, 120; endpoint 128 excluded on 256×256 tiles). Training normalization, derived spectral indices, unknown masking and FP32 are preserved.',
           f'Both checkpoints are selected by minimum validation loss (epochs {results[0]["checkpoint_epoch"]} and {results[1]["checkpoint_epoch"]}).','',
           '| Metric | Original stride-8 | Random-16 | Difference (Random-16 - original) |',
           '| --- | ---: | ---: | ---: |']
    for label,a,b in zip(labels,first,second):
        lines.append(f'| {label} | {a:.6f} | {b:.6f} | {b-a:+.6f} |')
    lines+=['',f'Labelled pixels: {results[0]["additional_metrics"]["labelled_pixels"]:,}.',
            f'Source filename overlap with the original protocol: train {len(overlap["train"])}, validation {len(overlap["val"])}, test {len(overlap["test"])}. Filename checks do not establish geographic independence.',
            'This table replaces the earlier single-crop evaluation. Metrics aggregate overlapping crops rather than stitched source tiles.',
            'This table uses a different source collection from the first table; both now use the same dense stride-8 sampling.']
    report_path.write_text(existing+'\n'+'\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
