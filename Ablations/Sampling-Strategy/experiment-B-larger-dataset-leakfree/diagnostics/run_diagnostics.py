"""Serial, reproducible post-run diagnostics on the frozen Experiment B split."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[2]
sys.path[:0] = [str(ROOT), str(EXP), str(EXP.parent / 'experiment-A-early-step')]

from base import BaseTrainDataset
import model.model as architectures
from run_experiment_B import architecture_factories
from early_step_trainer import focal_parts, per_class_metrics, atomic_json
from utils import encode_segmentation_target
from utils.training_protocol import load_checkpoint, load_normalization, load_manifest, sha256_file

POLICIES = ('best_val_loss', 'best_val_forest_iou', 'best_val_miou')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
MARKER = '\n## Architecture diagnostics and targeted follow-up'


from Docs.document_paths import source_path

def jobs():
    return json.loads((source_path(EXP / 'queued_jobs.json')).read_text(encoding='utf-8'))['jobs']


def config(job):
    return json.loads((source_path(EXP / 'jobs' / job['run_id'] / 'config.json')).read_text())


def model_dir(job):
    return EXP / 'jobs' / job['run_id'] / 'artifacts' / 'models' / f"ExperimentB_ForestDataset1162_{job['architecture']}_MS_v3" / job['architecture'] / job['run_id']


def read_csv(path):
    return list(csv.DictReader(Path(path).open(encoding='utf-8', newline='')))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def loader(split, raw=False):
    args = config(jobs()[0])['train_data_loader']['args']
    manifest = load_manifest(args['split_manifest'], args['split_manifest_sha256'], args['data_dir'], 128)
    paths = [str(Path(args['data_dir']) / p) for p in manifest['splits'][split]['file_ids']]
    coords = [(p, r, c) for p in paths for r in (0, 128) for c in (0, 128)]
    norm = None if raw else load_normalization(args['normalization_path'], args['normalization_sha256'], args['split_manifest_sha256'], args['bands'])
    dataset = BaseTrainDataset(paths, None, 128, 128, args['bands'], 2, True, mode='test',
                               transforms=ToTensor(), frozen_samples=coords, normalization=norm, input_clip=10.0)
    return DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)


def load_model(job, path, legacy=False):
    architecture_factories()
    cfg = config(job)
    if legacy:
        model = architectures.UNet(topology='ENC_4_DEC_4', input_channels=18, num_classes=2, dropout_p=0.6)
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        checkpoint = {'epoch': None, 'global_step': None}
    else:
        model = getattr(architectures, job['architecture'])(**cfg['arch']['args'])
        checkpoint = load_checkpoint(path, map_location='cpu')
        model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.to(DEVICE).eval(), checkpoint


def evaluate(job, path, data_loader, split, policy, *, legacy=False, save_maps=False):
    started = time.perf_counter()
    model, checkpoint = load_model(job, path, legacy)
    weights = torch.tensor(config(job)['protocol_ablation']['class_weights'], device=DEVICE)
    ds = data_loader.dataset
    n = len(ds.data_list)
    # uint8 target: 0/1 supervised classes, 255 unknown. Entire source pixels once.
    targets = np.full((n, 256, 256), 255, dtype=np.uint8) if save_maps else None
    scores = np.zeros((n, 256, 256), dtype=np.float32) if save_maps else None
    cm = np.zeros((2, 2), dtype=np.int64)
    tile_cm = np.zeros((n, 2, 2), dtype=np.int64)
    weighted_sum = den = plain_sum = 0.0
    contrib = np.zeros(2, dtype=np.float64)
    ignored = 0
    # Binned validation PR curve: fixed bins, no use of test for threshold selection.
    positive_hist = np.zeros(1001, dtype=np.int64)
    negative_hist = np.zeros(1001, dtype=np.int64)
    with torch.inference_mode():
        for batch_idx, (x, raw) in enumerate(data_loader):
            x, raw = x.to(DEVICE, dtype=torch.float32), raw.to(DEVICE)
            logits, prob = model(x)
            y, _ = encode_segmentation_target(raw, mask_unknown_labels=True, unknown_label=0, ignore_index=-100, num_classes=2)
            valid = y != -100
            ws, wd, ps, count, focal, _ = focal_parts(logits, y, weights)
            weighted_sum += ws.item(); den += wd.item(); plain_sum += ps.item()
            pred = (prob[:, 1] >= 0.5).long()
            for cls in (0, 1):
                mask = valid & (y == cls)
                contrib[cls] += (focal[mask].double() * weights[cls]).sum().item()
                hist = torch.bincount((prob[:, 1][mask] * 1000).long().clamp(0, 1000), minlength=1001).cpu().numpy()
                (positive_hist if cls else negative_hist)[:] += hist
            ignored += (~valid).sum().item()
            for j in range(len(x)):
                index = batch_idx * data_loader.batch_size + j
                tile_index, quadrant = divmod(index, 4)
                m = valid[j]
                c = torch.bincount(y[j][m] * 2 + pred[j][m], minlength=4).reshape(2, 2).cpu().numpy()
                cm += c; tile_cm[tile_index] += c
                if save_maps:
                    r, col = ((0, 0), (0, 128), (128, 0), (128, 128))[quadrant]
                    targets[tile_index, r:r+128, col:col+128] = y[j].masked_fill(~m, 255).cpu().numpy().astype(np.uint8)
                    scores[tile_index, r:r+128, col:col+128] = prob[j, 1].cpu().numpy()
    metric = per_class_metrics(cm.reshape(-1).tolist())
    result = dict(run_id='historical-model69' if legacy else job['run_id'], architecture='historical-UNet' if legacy else job['architecture'],
                  seed='' if legacy else job['seed'], split=split, policy=policy,
                  epoch=checkpoint.get('budget_epoch', checkpoint.get('epoch')), step=checkpoint.get('global_step'),
                  checkpoint_sha256=sha256_file(path), threshold=0.5,
                  loss=weighted_sum/max(den, 1e-30), unweighted_focal_loss=plain_sum/max(cm.sum(), 1),
                  focal_contribution_nonforest=contrib[0]/max(den, 1e-30), focal_contribution_forest=contrib[1]/max(den, 1e-30),
                  source_tiles=n, crops=len(ds), valid_pixels=int(cm.sum()), ignored_pixels=int(ignored),
                  tn=int(cm[0, 0]), fp=int(cm[0, 1]), fn=int(cm[1, 0]), tp=int(cm[1, 1]),
                  runtime_seconds=time.perf_counter()-started, **metric)
    stem = f"{result['run_id']}_{split}_{policy}"
    write_csv(HERE / 'per-tile' / f'{stem}.csv', [dict(source_id=Path(p).name, **per_class_metrics(c.reshape(-1).tolist())) for p, c in zip(ds.data_list, tile_cm)])
    tp_hist = positive_hist[::-1].cumsum()[::-1]
    fp_hist = negative_hist[::-1].cumsum()[::-1]
    write_csv(HERE / 'curves' / f'{stem}_pr.csv', [dict(threshold=i/1000, precision=float(tp_hist[i]/max(tp_hist[i]+fp_hist[i], 1)), recall=float(tp_hist[i]/max(positive_hist.sum(), 1))) for i in range(1001)])
    if save_maps:
        (HERE / 'maps').mkdir(exist_ok=True)
        np.savez_compressed(HERE / 'maps' / f'{stem}.npz', target=targets, probability=scores, source_ids=np.array([Path(p).name for p in ds.data_list]))
    del model, checkpoint
    gc.collect(); torch.cuda.empty_cache()
    print(f"Done {stem}: loss={result['loss']:.6f} F1={result['f1_forest']:.4f} IoU={result['iou_forest']:.4f}", flush=True)
    return result


def legacy_stage():
    data_loader = loader('test', raw=True)
    result = evaluate(jobs()[0], ROOT / 'Data/models/model_69_topologyENC_4_DEC_4_lr1e-06_bands18.pt', data_loader, 'test', 'historical_raw', legacy=True)
    result['training_split_provenance'] = 'unknown; overlap with Experiment B evaluation sources cannot be excluded'
    result['preprocessing'] = 'historical raw 18 channels float32; no fitted standardization or clipping'
    result['loss_note'] = 'common Experiment B W1 focal evaluation objective; not original historical training loss'
    atomic_json(HERE / 'legacy_comparison.json', result)
    write_csv(HERE / 'legacy_comparison.csv', [result])


def train_stage():
    data_loader = loader('train')
    rows = []
    for job in jobs():
        for policy, path in [('best_val_loss', model_dir(job) / 'checkpoints/best_val_loss.pth'), ('last', model_dir(job) / 'model_last.pth')]:
            row = evaluate(job, path, data_loader, 'train', policy)
            vals = read_csv(model_dir(job) / 'validation_metrics.csv')
            match = next(r for r in vals if int(r['global_step']) == int(row['step']))
            for key in ('val_loss', 'precision_forest', 'recall_forest', 'f1_forest', 'iou_forest', 'mean_iou'):
                row['validation_' + key.removeprefix('val_')] = float(match[key])
            row['gap_f1'] = row['f1_forest'] - row['validation_f1_forest']
            row['gap_iou'] = row['iou_forest'] - row['validation_iou_forest']
            row['gap_loss'] = row['validation_loss'] - row['loss']
            rows.append(row)
            write_csv(HERE / 'train_eval.csv', rows)


def policies_stage():
    data_loader = loader('val')
    rows = []
    for job in jobs():
        for policy in POLICIES:
            row = evaluate(job, model_dir(job) / 'checkpoints' / f'{policy}.pth', data_loader, 'val', policy, save_maps=(policy == 'best_val_loss'))
            rows.append(row)
            write_csv(HERE / 'checkpoint_policy_validation.csv', rows)


def visual_stage():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.ndimage import binary_dilation
    maps = []
    for job in jobs():
        data = np.load(HERE / 'maps' / f"{job['run_id']}_val_best_val_loss.npz")
        if not maps:
            y, names = data['target'], data['source_ids']
        elif not np.array_equal(names, data['source_ids']) or not np.array_equal(y, data['target']):
            raise ValueError('Validation populations differ between maps')
        maps.append(data['probability'] >= 0.5)
    pred = np.stack(maps)
    valid, forest = y != 255, y == 1
    common_fn = valid & forest & (~pred).all(axis=0)
    common_fp = valid & ~forest & pred.all(axis=0)
    any_error = valid & (pred != forest[None]).any(axis=0)
    common_error = common_fn | common_fp
    # Strict label boundary: adjacent valid pixels of opposite known classes.
    boundary = np.zeros_like(valid)
    for axis in (1, 2):
        a = [slice(None)] * 3; b = a.copy(); a[axis] = slice(None, -1); b[axis] = slice(1, None)
        a, b = tuple(a), tuple(b)
        edge = valid[a] & valid[b] & (forest[a] != forest[b])
        boundary[a] |= edge; boundary[b] |= edge
    near = np.stack([binary_dilation(t, iterations=3) for t in boundary])
    ranked_fn = np.argsort(-common_fn.sum((1, 2)))[:3]
    ranked_fp = np.argsort(-common_fp.sum((1, 2)))[:3]
    chosen = list(dict.fromkeys([*map(int, ranked_fn), *map(int, ranked_fp)]))
    tiles = [dict(source_id=str(name), common_fn=int(common_fn[i].sum()), common_fp=int(common_fp[i].sum()),
                  common_error_fraction=float(common_error[i].sum()/max(valid[i].sum(), 1))) for i, name in enumerate(names)]
    write_csv(HERE / 'shared_validation_errors_per_tile.csv', tiles)
    selected_seed42 = [next(i for i, j in enumerate(jobs()) if j['architecture'] == arch and j['seed'] == 42) for arch in ('UNet', 'UNetSE', 'UNetMFFSE')]
    visual_dir = HERE / 'visuals'; visual_dir.mkdir(exist_ok=True)
    for page, start in enumerate(range(0, len(chosen), 3), 1):
        subset = chosen[start:start+3]
        fig, axes = plt.subplots(len(subset), 6, figsize=(18, 3.6*len(subset)), squeeze=False)
        for row, i in enumerate(subset):
            image, _ = pickle.loads((ROOT / 'Data/AI_ForestWatch/Forest-Dataset/pickle_data' / str(names[i])).read_bytes(), encoding='latin1')
            rgb = np.nan_to_num(image[:, :, [3, 2, 1]].astype(float))
            for channel in range(3):
                lo, hi = np.percentile(rgb[:, :, channel], [2, 98]); rgb[:, :, channel] = np.clip((rgb[:, :, channel]-lo)/max(hi-lo, 1e-8), 0, 1)
            truth_rgb = np.full((256, 256, 3), .55); truth_rgb[forest[i]] = [0, .6, .1]; truth_rgb[~valid[i]] = [0, 0, 0]
            overlays = []
            for k in selected_seed42:
                overlay = np.full((256, 256, 3), .55)
                overlay[forest[i] & pred[k, i]] = [0, .6, .1]
                overlay[forest[i] & ~pred[k, i]] = [.1, .3, 1]
                overlay[~forest[i] & pred[k, i]] = [1, .15, .1]
                overlay[~valid[i]] = [0, 0, 0]
                overlays.append(overlay)
            common_rgb = np.full((256, 256, 3), .85); common_rgb[common_fn[i]] = [.1, .3, 1]; common_rgb[common_fp[i]] = [1, .15, .1]; common_rgb[~valid[i]] = [0, 0, 0]
            for col, (array, title) in enumerate(zip([rgb, truth_rgb, *overlays, common_rgb], ['RGB bands 4/3/2', 'Ground truth', 'UNet s42 errors', 'SE s42 errors', 'MFF+SE s42 errors', 'Errors shared by all 9'])):
                axes[row, col].imshow(array); axes[row, col].axis('off'); axes[row, col].set_title(title, fontsize=9)
            axes[row, 0].set_ylabel(str(names[i]), fontsize=8)
            axes[row, 0].text(0, -0.06, str(names[i]), transform=axes[row, 0].transAxes, fontsize=8)
        fig.suptitle('Validation diagnostics: blue = missed forest; red = false forest; green = correct forest; gray = nonforest; black = unknown', fontsize=11)
        fig.tight_layout(); fig.savefig(visual_dir / f'shared_errors_{page}.png', dpi=135); plt.close(fig)
    summary = dict(models=len(maps), validation_sources=len(names), valid_pixels=int(valid.sum()),
                   common_false_negative_pixels=int(common_fn.sum()), common_false_positive_pixels=int(common_fp.sum()),
                   common_error_fraction_of_valid=float(common_error.sum()/valid.sum()),
                   common_error_fraction_of_any_model_error=float(common_error.sum()/max(any_error.sum(), 1)),
                   common_error_within_3px_of_known_class_boundary=float((common_error & near).sum()/max(common_error.sum(), 1)),
                   selected_sources=[str(names[i]) for i in chosen], selection_rule='top 3 common FN counts, then top 3 common FP counts; validation only; deduplicated',
                   label_quality_causality='not established by shared model errors or visual inspection')
    atomic_json(HERE / 'shared_errors.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def f(value):
    try:
        return f'{float(value):.4f}'
    except (TypeError, ValueError):
        return str(value)


def refresh_report():
    lines = [MARKER.strip(), '',
             'The current variants are slightly behind Vanilla UNet under the frozen recipe; this does not establish an architectural or dataset performance ceiling. Across three seeds, mean test Forest IoU is 0.5278 for UNet, 0.5220 for SE, and 0.5206 for MFF+SE. Test results are descriptive and are not used to choose the follow-up.', '',
             'Implementation findings: MFF compresses every fused skip to 64 channels, whereas Vanilla skips have 64/128/256/512 channels. SE-only uses encoder SE; MFF+SE uses encoder and decoder SE. Consequently, their comparison does not isolate fusion alone. All use dropout 0.6 at several stages. Whether that regularization limits fitting is a hypothesis, not an established cause. Online augmented training metrics cannot directly establish an evaluation-mode train–validation gap.', '',
             'All diagnostics below preserve the frozen 929/116/117 split and use four nonoverlapping 128x128 quadrants per source tile, threshold 0.50, unknown-label masking, FP32, and pooled valid pixels. Training and validation diagnostics use each model\'s training preprocessing. No dataset files or checkpoints are edited.', '']
    legacy_path = HERE / 'legacy_comparison.json'
    if source_path(legacy_path).exists():
        legacy = json.loads(source_path(legacy_path).read_text())
        test = read_csv(EXP / 'final-test/experiment_B_final_test_results.csv')
        lines += ['### Historical model comparison', '',
                  'Model 69 is evaluated on the same 117 complete test tiles (468 crops), retaining raw 18-channel float32 input with no standardization/clipping. Its training source membership is unknown, so contamination cannot be excluded; this is a descriptive reference, not a controlled architecture comparison. All losses below use the common Experiment B W1 focal evaluation objective. Historical training loss and epoch cannot be recovered from a bare state dict.', '',
                  '| Model | Forest P | Forest R | Forest F1 | Forest IoU | Nonforest P | Nonforest R | Nonforest F1 | Nonforest IoU | mIoU | Accuracy | Loss |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        keys = ['precision_forest', 'recall_forest', 'f1_forest', 'iou_forest', 'precision_nonforest', 'recall_nonforest', 'f1_nonforest', 'iou_nonforest', 'miou', 'accuracy']
        lines.append('| Historical model 69 | ' + ' | '.join(f(legacy[k]) for k in keys + ['loss']) + ' |')
        for arch in ('UNet', 'UNetSE', 'UNetMFFSE'):
            rows = [r for r in test if r['architecture'] == arch]
            lines.append(f'| {arch}, mean of 3 seeds | ' + ' | '.join(f(np.mean([float(r[k]) for r in rows])) for k in keys + ['test_loss']) + ' |')
        lines += ['', f"Model 69 checkpoint SHA-256: `{legacy['checkpoint_sha256']}`. Detailed metrics, common unweighted focal loss, and confusion counts: [legacy_comparison.csv](diagnostics/legacy_comparison.csv).", '']
    if (source_path(HERE / 'train_eval.csv')).exists():
        rows = read_csv(HERE / 'train_eval.csv')
        lines += ['### Training performance with dropout and augmentation disabled', '',
                  'All 929 training sources (3,716 quadrants) are evaluated with `model.eval()` and deterministic input. Both selected and final checkpoints are evaluated. Validation columns use the recorded full validation at the exact same optimizer step. Positive F1/IoU gap means train exceeds validation; positive loss gap means validation loss exceeds train.', '',
                  '| Run | Checkpoint | Epoch | Train loss | Val loss | Train Forest F1 | Val Forest F1 | F1 gap | Train Forest IoU | Val Forest IoU | IoU gap |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in rows:
            lines.append(f"| {r['run_id']} | {r['policy']} | " + ' | '.join(f(r[k]) for k in ['epoch', 'loss', 'validation_loss', 'f1_forest', 'validation_f1_forest', 'gap_f1', 'iou_forest', 'validation_iou_forest', 'gap_iou']) + ' |')
        lines += ['', 'Per-class precision, recall, IoU, common unweighted loss, and focal contributions: [train_eval.csv](diagnostics/train_eval.csv).', '']
    if (source_path(HERE / 'checkpoint_policy_validation.csv')).exists():
        rows = read_csv(HERE / 'checkpoint_policy_validation.csv')
        lines += ['### Saved checkpoint policies on validation', '',
                  'All three already-saved policies are reloaded and evaluated on all 116 validation sources (464 quadrants). These comparisons do not change the original minimum-loss selection rule, and no alternative-policy test evaluation is used for selection.', '',
                  '| Run | Policy | Epoch | Step | Val loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in rows:
            lines.append(f"| {r['run_id']} | {r['policy']} | " + ' | '.join(f(r[k]) for k in ['epoch', 'step', 'loss', 'precision_forest', 'recall_forest', 'f1_forest', 'iou_forest', 'miou']) + ' |')
        lines += ['', 'Full metrics and fixed-bin validation precision–recall curves: [checkpoint_policy_validation.csv](diagnostics/checkpoint_policy_validation.csv), [curves](diagnostics/curves).', '']
    if (source_path(HERE / 'shared_errors.json')).exists():
        s = json.loads((source_path(HERE / 'shared_errors.json')).read_text())
        lines += ['### Shared validation errors', '',
                  f"Across all nine selected checkpoints, {s['common_false_negative_pixels']:,} forest pixels are missed by every model and {s['common_false_positive_pixels']:,} nonforest pixels are called forest by every model. These common errors cover {s['common_error_fraction_of_valid']:.2%} of labelled validation pixels and {s['common_error_fraction_of_any_model_error']:.2%} of pixels that any model misclassifies. Of the common errors, {s['common_error_within_3px_of_known_class_boundary']:.2%} lie within three pixels of an adjacent known forest/nonforest boundary (unknown-mask edges excluded).", '',
                  'Examples are selected by largest shared FN/FP pixel counts on validation, not randomly; they illustrate failure modes rather than prevalence. Shared mistakes alone cannot establish label errors or a learning ceiling.', '',
                  '![Shared validation errors, page 1](diagnostics/visuals/shared_errors_1.png)', '',
                  '![Shared validation errors, page 2](diagnostics/visuals/shared_errors_2.png)', '',
                  'Blue = false negative forest; red = false positive forest; green = correct forest; gray = nonforest; black = unknown. Individual overlays show seed 42; the final column shows errors shared across all nine runs. RGB uses stored Landsat bands 4/3/2 with per-tile display stretch.', '']
    notes = HERE / 'inspection_notes.md'
    if source_path(notes).exists():
        lines += [source_path(notes).read_text(encoding='utf-8'), '']
    followup = HERE / 'followup_report.md'
    if source_path(followup).exists():
        lines += [source_path(followup).read_text(encoding='utf-8'), '']
    if (source_path(EXP / 'rgb-segformer' / 'REPORT.md')).exists():
        lines += ['', '## RGB reproduction and SegFormer B3', '',
                  '[Open the RGB/MS experiment report](../rgb-segformer/REPORT.md).', '']
    report = '\n'.join(lines) + '\n'
    (HERE / 'REPORT.md').write_text(report, encoding='utf-8')
    path = EXP / 'experiment_B_summary.md'
    original = source_path(path).read_text(encoding='utf-8').split(MARKER)[0].rstrip()
    investigation = EXP / 'architecture-improvement' / 'REPORT.md'
    extra = ('\n## Architecture improvement investigation\n\n'
             '[Open the serial audit, fitting diagnostics, and iterative MFF+SE experiments](architecture-improvement/REPORT.md).\n') if source_path(investigation).exists() else ''
    rgb_link = ('\n## RGB reproduction and SegFormer B3\n\n[Open the RGB/MS comparison](rgb-segformer/REPORT.md).\n') if (source_path(EXP/'rgb-segformer/REPORT.md')).exists() else ''
    path.write_text(original + '\n\n' + report + extra + rgb_link, encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['legacy', 'train', 'policies', 'visuals', 'all', 'report'], required=True)
    args = ap.parse_args()
    stages = dict(legacy=legacy_stage, train=train_stage, policies=policies_stage, visuals=visual_stage)
    for name, function in stages.items():
        if args.stage in (name, 'all'):
            atomic_json(HERE / 'status.json', dict(status='running', stage=name))
            print('Starting stage:', name, flush=True)
            function()
            refresh_report()
            gc.collect(); torch.cuda.empty_cache()
    refresh_report()
    atomic_json(HERE / 'status.json', dict(status='completed', stage=args.stage))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        atomic_json(HERE / 'status.json', dict(status='failed', error=f'{type(exc).__name__}: {exc}'))
        raise
