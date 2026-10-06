"""Evaluate retained validation-loss checkpoints on the identical frozen test set."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import evaluate as evaluation
import model.loss as losses


def main():
    output = ROOT / 'Ablations/Sampling-Strategy/max-sampling-p50/test-comparison'
    output.mkdir(parents=True, exist_ok=True)
    original = ROOT / 'saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42_complete_2'
    random = ROOT / 'Ablations/Sampling-Strategy/max-sampling-p50/runs/random-16/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42'
    runs = [('original-stride-8', original), ('random-16', random)]
    configs = [json.loads((folder / 'config.json').read_text()) for _, folder in runs]
    for config in configs:
        config['train_data_loader']['args'].setdefault('num_workers', 0)
    assert configs[0]['train_data_loader'] == configs[1]['train_data_loader'], 'Test loader settings differ'
    assert configs[0]['arch'] == configs[1]['arch'], 'Architectures differ'
    assert configs[0]['loss'] == configs[1]['loss'], 'Loss functions differ'
    loader = evaluation.build_test_loader(configs[0])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = []
    for (name, folder), config in zip(runs, configs):
        checkpoint = folder / 'model_best.pth'
        started = time.perf_counter()
        model = evaluation.build_model(config, checkpoint, device)
        loss, metrics, report, confusion, additional, _, _ = evaluation.evaluate(
            model, loader, getattr(losses, config['loss']), [], device,
            use_amp=False, unknown_label=config['trainer'].get('unknown_label', 0),
            ignore_index=config['trainer'].get('ignore_index', -100),
            boundary_dilation_ratio=config['trainer'].get('boundary_dilation_ratio', 0.02),
        )
        from utils.training_protocol import load_checkpoint
        state = load_checkpoint(checkpoint, map_location='cpu')
        result = dict(strategy=name, checkpoint=str(checkpoint),
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      checkpoint_epoch=state['epoch'], checkpoint_rule='min val_loss',
                      test_crops=len(loader.dataset), test_batches=len(loader),
                      loss=loss, metrics=metrics, additional_metrics=additional,
                      confusion_matrix=confusion.tolist(), classification_report=report,
                      runtime_seconds=time.perf_counter()-started,
                      precision='fp32', test_loader=config['train_data_loader'])
        (output / f'{name}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)
        results.append(result)
        del model, state
        torch.cuda.empty_cache()
    def values(r):
        a, m = r['additional_metrics'], r['metrics']
        return [r['loss'], m['accuracy'], m['precision'], m['recall'],
                a['dice_per_class']['Forest'], a['iou_per_class']['Forest'],
                a['mean_iou'], a['boundary_iou_per_class']['Forest'], a['mean_boundary_iou']]
    labels = ['Focal loss', 'Accuracy', 'Forest precision', 'Forest recall',
              'Forest F1 / Dice', 'Forest IoU', 'mIoU', 'Forest Boundary IoU', 'Mean Boundary IoU']
    first, second = map(values, results)
    lines = ['# Random-16 versus original stride-8: test evaluation', '',
             'Both retained checkpoints selected by minimum validation loss (epoch 1).',
             'Identical frozen test split and dense stride-8 sampling; FP32, masked unknown labels, corrected focal loss.', '',
             '| Metric | Original stride-8 | Random-16 | Difference (Random-16 - original) |',
             '| --- | ---: | ---: | ---: |']
    for label, a, b in zip(labels, first, second):
        lines.append(f'| {label} | {a:.6f} | {b:.6f} | {b-a:+.6f} |')
    lines += ['', f'Test crops: {results[0]["test_crops"]:,}; labelled crop-pixels: {results[0]["additional_metrics"]["labelled_pixels"]:,}.',
              'Overlapping test crops count repeated source pixels; these are crop-level aggregate results, not stitched source-tile metrics.',
              'The peak-validation-F1 epoch is not the retained model_best checkpoint.']
    (output / 'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
