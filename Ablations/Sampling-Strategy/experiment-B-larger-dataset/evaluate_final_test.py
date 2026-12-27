"""One-time Experiment B test evaluation after all validation choices are locked."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.metrics import precision_recall_curve, auc

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT.parent / 'experiment-A-early-step'))
sys.path.insert(0, str(OUT))

import data_loader.data_loaders as module_data
import model.model as module_arch
from run_experiment_B import ARCH_LABELS, architecture_factories
from early_step_trainer import per_class_metrics, atomic_json
from utils import encode_segmentation_target
from utils.training_protocol import load_checkpoint, sha256_file


def region_prefix(filename: str) -> str:
    parts = Path(filename).stem.split('_')
    if len(parts) > 1 and f'{parts[0]}_{parts[1]}' in {'upper_dir', 'lower_dir', 'tor_ghar'}:
        return f'{parts[0]}_{parts[1]}'
    return parts[0]


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def evaluate_one(architecture: str, seed: int, selected_ids: set[str]):
    run_id = f'{ARCH_LABELS[architecture]}-s{seed}'
    run_root = OUT / 'jobs' / run_id
    config = json.loads((run_root / 'config.json').read_text(encoding='utf-8'))
    model_dir = (run_root / 'artifacts' / 'models' /
                 f'ExperimentB_ForestDataset1162_{architecture}_MS_v3' /
                 architecture / run_id)
    ckpt_path = model_dir / 'checkpoints' / 'best_val_loss.pth'
    if not ckpt_path.is_file():
        raise FileNotFoundError(f'Missing validation-selected checkpoint: {ckpt_path}')
    checkpoint_sha = sha256_file(ckpt_path)
    checkpoint = load_checkpoint(ckpt_path, map_location='cpu')
    if checkpoint.get('selection_metric') != 'best_val_loss':
        raise ValueError(f'Wrong checkpoint selection policy in {ckpt_path}')
    if float(checkpoint.get('selection_threshold', -1)) != 0.5:
        raise ValueError(f'Unexpected threshold in {ckpt_path}')

    loader_args = dict(config['train_data_loader']['args'])
    test_loader = module_data.Landsat8TrainDataLoader(**loader_args, mode='test')
    dataset = test_loader.dataset
    paths = list(dataset.data_list)
    size = int(dataset.model_input_size)
    samples = [(path, row, col) for path in paths for row in (0, size) for col in (0, size)]
    dataset.all_images, dataset.total_images = samples, len(samples)

    architecture_factories()
    model = getattr(module_arch, architecture)(**config['arch']['args'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    weights = torch.tensor(config['protocol_ablation']['class_weights'], dtype=torch.float32, device=device)
    total_weighted = total_den = 0.0
    confusion = np.zeros((2, 2), dtype=np.int64)
    per_tile = {Path(path).name: {'confusion': np.zeros((2, 2), dtype=np.int64),
                  'valid': 0, 'ignored': 0, 'loss_sum': 0.0, 'weight_sum': 0.0,
                  'forest_pixels': 0, 'nonforest_pixels': 0} for path in paths}
    probs_by_tile = {}
    labels_all, scores_all = [], []
    with torch.inference_mode():
        for batch_index, (data, raw_target) in enumerate(test_loader):
            data = data.to(device, non_blocking=True)
            raw_target = raw_target.to(device, non_blocking=True)
            logits, prob = model(data)
            target, labelled = encode_segmentation_target(raw_target, mask_unknown_labels=True,
                unknown_label=0, ignore_index=-100, num_classes=2)
            valid = target != -100
            safe = target.masked_fill(~valid, 0)
            logp = F.log_softmax(logits, dim=1)
            chosen = logp.gather(1, safe.unsqueeze(1)).squeeze(1)
            raw_focal = -((1.0 - chosen.exp()) ** 2) * chosen
            pixel_weights = weights[safe] * valid
            weighted = raw_focal * pixel_weights
            total_weighted += float(weighted.sum().item())
            total_den += float(pixel_weights.sum().item())
            pred = (prob[:, 1] >= 0.50).long()
            start = batch_index * test_loader.batch_size
            for j in range(len(data)):
                name = Path(samples[start + j][0]).name
                item = per_tile[name]
                m = valid[j]
                y, p = target[j][m], pred[j][m]
                counts = torch.bincount(y * 2 + p, minlength=4).reshape(2, 2).cpu().numpy()
                item['confusion'] += counts
                confusion += counts
                item['valid'] += int(m.sum().item())
                item['ignored'] += int((~m).sum().item())
                item['forest_pixels'] += int((y == 1).sum().item())
                item['nonforest_pixels'] += int((y == 0).sum().item())
                item['loss_sum'] += float(weighted[j].sum().item())
                item['weight_sum'] += float(pixel_weights[j].sum().item())
                valid_scores = prob[j, 1][m].detach().cpu().numpy().astype(np.float32)
                valid_labels = y.detach().cpu().numpy().astype(np.uint8)
                labels_all.append(valid_labels)
                scores_all.append(valid_scores)
                if name in selected_ids:
                    if name not in probs_by_tile:
                        probs_by_tile[name] = {'prob': np.zeros((256, 256), dtype=np.float32),
                                               'target': np.zeros((256, 256), dtype=np.uint8),
                                               'valid': np.zeros((256, 256), dtype=bool)}
                    quadrant = samples[start + j][1:]
                    row, col = quadrant
                    tile = probs_by_tile[name]
                    tile['prob'][row:row+size, col:col+size] = prob[j, 1].detach().cpu().numpy()
                    tile['target'][row:row+size, col:col+size] = safe[j].detach().cpu().numpy()
                    tile['valid'][row:row+size, col:col+size] = valid[j].detach().cpu().numpy()

    counts = [confusion[0, 0], confusion[0, 1], confusion[1, 0], confusion[1, 1]]
    metrics = per_class_metrics(counts)
    metrics.update({'test_loss': total_weighted / max(total_den, 1e-30),
                    'threshold': 0.50, 'valid_pixels': int(confusion.sum()),
                    'ignored_pixels': sum(x['ignored'] for x in per_tile.values()),
                    'source_count': len(paths), 'aggregation': 'global pooled confusion; unique source pixel once',
                    'confusion_matrix': confusion.tolist()})
    output = OUT / 'final-test'
    output.mkdir(exist_ok=True)
    per_tile_path = output / f'{run_id}_per_tile.csv'
    tile_rows = []
    for name, item in per_tile.items():
        tile_metrics = per_class_metrics([item['confusion'][0, 0], item['confusion'][0, 1],
                                          item['confusion'][1, 0], item['confusion'][1, 1]])
        tile_rows.append({'run_id': run_id, 'source_id': name,
            'filename_prefix': region_prefix(name), 'valid_pixels': item['valid'],
            'ignored_pixels': item['ignored'], 'forest_pixels': item['forest_pixels'],
            'nonforest_pixels': item['nonforest_pixels'], 'test_loss': item['loss_sum'] / max(item['weight_sum'], 1e-30),
            **tile_metrics})
    with per_tile_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(tile_rows[0])); writer.writeheader(); writer.writerows(tile_rows)
    prefix_groups = defaultdict(lambda: {'confusion': np.zeros((2, 2), dtype=np.int64),
                                         'sources': 0, 'valid': 0, 'ignored': 0})
    for row in tile_rows:
        group = prefix_groups[row['filename_prefix']]
        group['sources'] += 1
        group['valid'] += int(row['valid_pixels'])
        group['ignored'] += int(row['ignored_pixels'])
        group['confusion'] += np.asarray([[int(row['forest_tn']), int(row['forest_fp'])],
                                          [int(row['forest_fn']), int(row['forest_tp'])]])
    prefix_rows = []
    for prefix, group in sorted(prefix_groups.items()):
        cm = group['confusion']
        prefix_rows.append({'run_id': run_id, 'filename_prefix': prefix,
            'source_count': group['sources'], 'valid_pixels': group['valid'],
            'ignored_pixels': group['ignored'],
            **per_class_metrics([cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]])})
    prefix_path = output / f'{run_id}_by_filename_prefix.csv'
    with prefix_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(prefix_rows[0])); writer.writeheader(); writer.writerows(prefix_rows)

    labels = np.concatenate(labels_all)
    scores = np.concatenate(scores_all)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    pr_path = output / f'{run_id}_test_pr_curve_descriptive.csv'
    with pr_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['recall', 'precision', 'threshold'])
        for i, (r, p) in enumerate(zip(recall, precision)):
            w.writerow([float(r), float(p), float(thresholds[i]) if i < len(thresholds) else ''])
    metrics['test_pr_auc_descriptive'] = float(auc(recall, precision))
    metrics['run_id'] = run_id
    metrics['architecture'] = architecture
    metrics['seed'] = seed
    metrics['checkpoint_sha256'] = checkpoint_sha
    metrics['selection_criterion'] = 'minimum_validation_loss'
    metrics['selection_step'] = int(checkpoint['global_step'])
    metrics['selection_budget_epoch'] = float(checkpoint['budget_epoch'])
    metrics['split_hash'] = config['train_data_loader']['args']['split_manifest_sha256']
    metrics['test_status'] = 'completed_with_historical_small_test_source_overlap'
    metrics['test_per_tile_csv'] = str(per_tile_path.relative_to(ROOT))
    metrics['test_by_filename_prefix_csv'] = str(prefix_path.relative_to(ROOT))
    metrics['test_pr_curve_csv'] = str(pr_path.relative_to(ROOT))

    macro_fields = ['precision_forest', 'recall_forest', 'f1_forest', 'iou_forest',
                    'precision_nonforest', 'recall_nonforest', 'f1_nonforest', 'iou_nonforest',
                    'miou', 'accuracy']
    macro = {'run_id': run_id, 'source_count': len(tile_rows)}
    for field in macro_fields:
        values = [float(row[field]) for row in tile_rows if math.isfinite(float(row[field]))]
        macro[f'{field}_tile_macro_mean'] = float(np.mean(values)) if values else float('nan')
        macro[f'{field}_tile_macro_median'] = float(np.median(values)) if values else float('nan')
        macro[f'{field}_tile_macro_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else float('nan')
    metrics.update(macro)
    save_qualitative(run_id, selected_ids, probs_by_tile)
    manifest_path = run_root / 'run_manifest.json'
    if manifest_path.exists():
        run_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        run_manifest.update({'test_status': metrics['test_status'],
            'test_checkpoint_sha256': checkpoint_sha, 'test_selection': 'best_val_loss',
            'test_threshold': 0.5, 'test_metrics_path': str((output / 'experiment_B_final_test_results.csv').relative_to(ROOT))})
        atomic_json(manifest_path, run_manifest)
    return metrics, tile_rows


def save_qualitative(run_id: str, selected_ids: set[str], data: dict):
    if not selected_ids:
        return
    from PIL import ImageColor
    visual_root = OUT / 'qualitative' / run_id
    visual_root.mkdir(parents=True, exist_ok=True)
    raw_root = ROOT / 'Data/AI_ForestWatch/Forest-Dataset/pickle_data'
    for name in sorted(selected_ids):
        if name not in data:
            continue
        image, _ = __import__('pickle').loads((raw_root / name).read_bytes(), encoding='latin1')
        # Three stored visible bands, independently stretched for display only.
        rgb = image[:, :, [2, 1, 0]].astype(np.float32)
        layers = []
        for i in range(3):
            lo, hi = np.percentile(rgb[:, :, i], [2, 98])
            layers.append(np.clip((rgb[:, :, i] - lo) / max(float(hi - lo), 1e-6), 0, 1))
        rgb_u8 = (np.stack(layers, axis=-1) * 255).astype(np.uint8)
        tile = data[name]
        truth = tile['target'] == 1
        pred = tile['prob'] >= 0.50
        valid = tile['valid']
        gt_rgba = np.zeros((256, 256, 4), dtype=np.uint8)
        gt_rgba[valid & truth] = [30, 160, 50, 255]
        gt_rgba[valid & ~truth] = [170, 170, 170, 255]
        pred_rgba = np.zeros((256, 256, 4), dtype=np.uint8)
        pred_rgba[valid & pred] = [30, 160, 50, 255]
        pred_rgba[valid & ~pred] = [170, 170, 170, 255]
        err_rgba = np.zeros((256, 256, 4), dtype=np.uint8)
        err_rgba[valid & (truth & pred)] = [40, 180, 60, 255]
        err_rgba[valid & (~truth & ~pred)] = [150, 150, 150, 255]
        err_rgba[valid & (~truth & pred)] = [230, 45, 40, 255]
        err_rgba[valid & (truth & ~pred)] = [40, 100, 230, 255]
        Image.fromarray(err_rgba, mode='RGBA').save(visual_root / f'{Path(name).stem}_error_overlay.png')
        panels = [rgb_u8, gt_rgba, pred_rgba, err_rgba]
        labels = ['RGB stretch', 'Ground truth', 'Prediction', 'FP red / FN blue; ignore transparent']
        canvas = Image.new('RGB', (256 * 4, 280), 'white')
        draw = ImageDraw.Draw(canvas)
        for i, (panel, label) in enumerate(zip(panels, labels)):
            im = Image.fromarray(panel)
            if im.mode == 'RGBA':
                canvas.paste(im, (i * 256, 24), im.getchannel('A'))
            else:
                canvas.paste(im, (i * 256, 24))
            draw.text((i * 256 + 4, 4), label, fill='black')
        canvas.save(visual_root / f'{Path(name).stem}.png')


def main():
    queue = json.loads((OUT / 'queued_jobs.json').read_text(encoding='utf-8'))
    incomplete = [j['run_id'] for j in queue['jobs'] if j['status'] != 'completed']
    if incomplete:
        raise RuntimeError('Test firewall: all nine training runs must complete before test evaluation. Incomplete: ' + ', '.join(incomplete))
    small = json.loads((ROOT / 'config/protocol_v3/artifacts/small/split.json').read_text(encoding='utf-8'))
    old_test_ids = set(small['splits']['test']['file_ids'])
    manifest = json.loads((OUT / 'split_manifest.json').read_text(encoding='utf-8'))
    test_ids = set(manifest['splits']['test']['file_ids'])
    # Deterministic, predeclared qualitative set: first lexicographic tile per
    # filename prefix/region in the test manifest, independent of predictions.
    groups = defaultdict(list)
    for name in sorted(test_ids):
        groups[region_prefix(name)].append(name)
    qualitative_ids = {rows[0] for rows in groups.values()}
    primary_rows, all_tiles, all_prefixes = [], [], []
    for architecture in ('UNet', 'UNetSE', 'UNetMFFSE'):
        for seed in SEEDS:
            result, tiles = evaluate_one(architecture, seed, qualitative_ids)
            result['historical_small_test_overlap'] = result['source_count'] and len(test_ids & old_test_ids)
            result['test_sources_in_prior_small_test'] = len(test_ids & old_test_ids)
            primary_rows.append(result)
            all_tiles.extend(tiles)
            prefix_path = OUT / 'final-test' / f"{result['run_id']}_by_filename_prefix.csv"
            all_prefixes.extend(read_csv(prefix_path))
    out = OUT / 'final-test'
    fields = list(primary_rows[0])
    with (out / 'experiment_B_final_test_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(primary_rows)
    with (out / 'experiment_B_test_per_tile.csv').open('w', newline='', encoding='utf-8') as f:
        fields = list(all_tiles[0]); writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(all_tiles)
    with (out / 'experiment_B_test_by_filename_prefix.csv').open('w', newline='', encoding='utf-8') as f:
        fields = list(all_prefixes[0]); writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(all_prefixes)
    (out / 'test_protocol_lock.json').write_text(json.dumps({
        'checkpoint_policy': 'minimum_validation_loss', 'threshold': 0.50,
        'training_jobs_completed_before_test': [j['run_id'] for j in queue['jobs']],
        'test_manifest_sha256': sha256_file(OUT / 'split_manifest.json'),
        'test_source_count': len(test_ids), 'test_unique_pixel_aggregation': True,
        'previous_small_test_source_overlap': sorted(test_ids & old_test_ids),
        'threshold_selection_on_test': False, 'checkpoint_selection_on_test': False,
        'test_used_for_hyperparameter_or_architecture_selection': False,
    }, indent=2), encoding='utf-8')
    atomic_json(OUT / 'qualitative_manifest.json', {
        'selection_rule': 'first lexicographic test tile for each filename-prefix region; fixed before predictions',
        'selected_test_tile_ids': sorted(qualitative_ids), 'generated_models': [r['run_id'] for r in primary_rows],
        'display_bands': [3, 2, 1], 'display_stretch': 'per-tile 2nd to 98th percentile',
    })
    print(f'Completed final test reporting for {len(primary_rows)} checkpoints; '
          f'{len(test_ids & old_test_ids)} of {len(test_ids)} test sources were previously present in the small test split.')


if __name__ == '__main__':
    from run_experiment_B import SEEDS
    main()
