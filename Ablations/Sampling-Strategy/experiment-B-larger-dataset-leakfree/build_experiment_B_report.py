from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


from Docs.document_paths import source_path

def read_csv(path):
    return list(csv.DictReader(path.open(newline='', encoding='utf-8'))) if source_path(path).exists() else []


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, n=4):
    try:
        x = float(value)
        return f'{x:.{n}f}' if math.isfinite(x) else '—'
    except (TypeError, ValueError):
        return '—'


def main():
    queue = json.loads((source_path(OUT / 'queued_jobs.json')).read_text(encoding='utf-8'))
    validations, selection, run_rows = [], [], []
    for job in queue['jobs']:
        run_id = job['run_id']
        manifest_path = OUT / 'jobs' / run_id / 'run_manifest.json'
        if not source_path(manifest_path).exists():
            run_rows.append({'run_id': run_id, 'architecture': job['architecture'],
                             'seed': job['seed'], 'status': job['status']})
            continue
        manifest = json.loads(source_path(manifest_path).read_text(encoding='utf-8'))
        summary = manifest.get('training_summary', {})
        model_dir = OUT / 'jobs' / run_id / 'artifacts' / 'models' / f"ExperimentB_ForestDataset1162_{job['architecture']}_MS_v3" / job['architecture'] / run_id
        val_rows = read_csv(model_dir / 'validation_metrics.csv')
        for row in val_rows:
            row.update({'run_id': run_id, 'architecture': job['architecture'],
                        'seed': job['seed'], 'status': manifest['status']})
            gaps = {
                'generalization_gap_loss_val_minus_train': ('val_loss', 'train_loss', 1),
                'generalization_gap_forest_f1_train_minus_val': ('train_minibatch_f1_forest', 'f1_forest', 1),
                'generalization_gap_forest_iou_train_minus_val': ('train_minibatch_iou_forest', 'iou_forest', 1),
                'generalization_gap_miou_train_minus_val': ('train_minibatch_mean_iou', 'mean_iou', 1),
                'generalization_gap_forest_precision_train_minus_val': ('train_minibatch_precision_forest', 'precision_forest', 1),
                'generalization_gap_forest_recall_train_minus_val': ('train_minibatch_recall_forest', 'recall_forest', 1),
            }
            for key, (left, right, sign) in gaps.items():
                try:
                    row[key] = sign * (float(row[left]) - float(row[right]))
                except (KeyError, TypeError, ValueError):
                    row[key] = ''
            validations.append(row)
        for crit, info in summary.get('best_checkpoints', {}).items():
            if info:
                selection.append({'run_id': run_id, 'architecture': job['architecture'],
                    'seed': job['seed'], 'criterion': crit,
                    'selected_step': info.get('global_step'),
                    'selected_budget_epoch': info.get('budget_epoch'),
                    'criterion_value': info.get('value'), 'checkpoint_path': info.get('path'),
                    'checkpoint_sha256': info.get('sha256'), 'threshold': 0.50,
                    'primary': crit == 'best_val_loss'})
        best_loss_info = summary.get('best_checkpoints', {}).get('best_val_loss') or {}
        best_row = next((r for r in val_rows if int(float(r['global_step'])) == int(best_loss_info.get('global_step', -1))), {})
        def gap(left, right, reverse=False):
            try:
                a, b = float(best_row[left]), float(best_row[right])
                return b - a if reverse else a - b
            except (KeyError, TypeError, ValueError):
                return None
        run_rows.append({'run_id': run_id, 'architecture': job['architecture'],
            'seed': job['seed'], 'status': manifest['status'],
            'optimizer_steps': summary.get('total_optimizer_steps'),
            'budget_epoch': summary.get('budget_epoch'),
            'crop_exposures': summary.get('crops_seen'),
            'unique_sources_seen': summary.get('unique_training_sources_seen'),
            'best_loss_step': (summary.get('best_checkpoints', {}).get('best_val_loss') or {}).get('global_step'),
            'best_loss_epoch': (summary.get('best_checkpoints', {}).get('best_val_loss') or {}).get('budget_epoch'),
            'best_loss': (summary.get('best_checkpoints', {}).get('best_val_loss') or {}).get('value'),
            'best_loss_checkpoint_val_minus_train_loss': gap('val_loss', 'train_loss'),
            'best_loss_checkpoint_train_minus_val_forest_f1': gap('train_minibatch_f1_forest', 'f1_forest'),
            'best_loss_checkpoint_train_minus_val_forest_iou': gap('train_minibatch_iou_forest', 'iou_forest'),
            'runtime_seconds': summary.get('runtime_seconds'),
            'stop_reason': summary.get('stop_reason'), 'test_status': manifest.get('test_status')})

    write_csv(OUT / 'experiment_B_validation_results.csv', validations)
    write_csv(OUT / 'checkpoint_selection.csv', selection)
    write_csv(OUT / 'run_status.csv', run_rows)

    final_test_path = OUT / 'final-test' / 'experiment_B_final_test_results.csv'
    test_rows = read_csv(final_test_path)
    if test_rows:
        # paired global deltas on the fixed test tile population; descriptive only.
        by_key = {(r['architecture'], int(r['seed'])): r for r in test_rows}
        deltas = []
        metric_fields = ['precision_forest', 'recall_forest', 'f1_forest', 'iou_forest',
                         'precision_nonforest', 'recall_nonforest', 'f1_nonforest',
                         'iou_nonforest', 'miou', 'accuracy', 'test_loss']
        for seed in (42, 123, 2024):
            base = by_key.get(('UNet', seed))
            for arch in ('UNetSE', 'UNetMFFSE'):
                model = by_key.get((arch, seed))
                if not base or not model:
                    continue
                for metric in metric_fields:
                    deltas.append({'seed': seed, 'comparison': f'{arch}-minus-UNet',
                                   'metric': metric,
                                   'vanilla': base[metric], 'architecture': model[metric],
                                   'delta': float(model[metric]) - float(base[metric]),
                                   'paired_test_source_count': 117})
        delta_summary = []
        for comparison in ('UNetSE-minus-UNet', 'UNetMFFSE-minus-UNet'):
            for metric in metric_fields:
                values = [float(r['delta']) for r in deltas
                          if r['comparison'] == comparison and r['metric'] == metric]
                if values:
                    delta_summary.append({'comparison': comparison, 'metric': metric,
                        'seed_count': len(values), 'mean_delta': float(np.mean(values)),
                        'sd_across_seeds': float(np.std(values, ddof=1)) if len(values) > 1 else None,
                        'values_by_seed': ';'.join(f"{d['seed']}:{fmt(d['delta'])}" for d in deltas
                           if d['comparison'] == comparison and d['metric'] == metric)})
        write_csv(OUT / 'experiment_B_seed_comparison.csv', deltas)
        write_csv(OUT / 'experiment_B_seed_comparison_summary.csv', delta_summary)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        curve_dir = OUT / 'curves'
        curve_dir.mkdir(exist_ok=True)
        for metric, ylabel, filename in (
            ('val_loss', 'Weighted focal loss', 'loss_curves.png'),
            ('iou_forest', 'Forest IoU', 'forest_iou_curves.png'),
            ('mean_iou', 'Mean IoU', 'miou_curves.png'),
        ):
            if not validations:
                continue
            fig, ax = plt.subplots(figsize=(10, 6))
            for run_id in sorted({row['run_id'] for row in validations}):
                rows = [row for row in validations if row['run_id'] == run_id]
                rows.sort(key=lambda r: float(r['budget_epoch']))
                key = metric if metric in rows[0] else ('miou' if metric == 'mean_iou' else metric)
                ax.plot([float(r['budget_epoch']) for r in rows],
                        [float(r[key]) for r in rows], label=run_id, linewidth=1.2)
            ax.set_xlabel('Budget epoch (465 optimizer updates)')
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.25)
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(curve_dir / filename, dpi=160)
            plt.close(fig)
        if test_rows:
            fig, ax = plt.subplots(figsize=(9, 7))
            for row in test_rows:
                pr_file = ROOT / row['test_pr_curve_csv']
                points = read_csv(pr_file)
                ax.plot([float(p['recall']) for p in points],
                        [float(p['precision']) for p in points],
                        label=f"{row['architecture']} s{row['seed']}")
            ax.set_xlabel('Forest recall')
            ax.set_ylabel('Forest precision')
            ax.set_title('Held-out test PR curves (descriptive only; no threshold selection)')
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
            fig.tight_layout()
            (OUT / 'final-test').mkdir(exist_ok=True)
            fig.savefig(OUT / 'final-test' / 'test_pr_curves_descriptive.png', dpi=160)
            plt.close(fig)
    except Exception as exc:
        (OUT / 'curve_generation_error.txt').write_text(str(exc), encoding='utf-8')

    all_done = len(queue['jobs']) == 9 and all(j['status'] == 'completed' for j in queue['jobs'])
    test_done = bool(test_rows)
    lines = [
        '# Experiment B — larger-dataset architecture comparison', '',
        f"Status: {'completed' if all_done and test_done else 'in progress'}.", '',
        '## Preflight and scope', '',
        'The experiment uses the 1,162 source-tile inventory and deterministic seed-42 source split: 929 train, 116 validation, and 117 test. The split and train-only normalization hashes and detailed data audit are in [experiment_B_preflight.md](experiment_B_preflight.md). The split has zero source overlap; no geographic holdout is claimed.', '',
        'All 369 source tiles from the earlier small dataset are exact array matches within the large inventory (same 11 raw bands and masks). Of the old small test tiles, 28 map to large training, five to large validation, and four to large test. The large test therefore is not an untouched confirmatory collection for those four sources; this is disclosed and all test scores remain descriptive. See `preflight_audit.json`.', '',
        '## Frozen training protocol', '',
        "All models use 18 channels, Random-16 crops, A1 paired flips, W1 corrected focal loss (gamma 2, class weights [10.0, 16.015226643744583]), AdamW at 3e-4 with weight decay 1e-4, batch size 32, dropout 0.6, gradient clipping 0.5, FP32, cosine T_max 60 / eta_min 1e-6, maximum 60 budget epochs, and patience 10. The primary checkpoint is minimum full-validation focal loss at threshold 0.50. A budget epoch is 465 optimizer updates (14,864 planned crops / batch 32 rounded up); each run's exact step and crop exposure counts are in `run_status.csv`.", '',
        '## Run status', '',
        '| Architecture | Seed | Role | Status | Steps | Stopped epoch | Best val-loss epoch | Best val-loss step | Best val loss | Loss gap (val−train) | Forest F1 gap (train−val) | Forest IoU gap (train−val) | Runtime (s) |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in run_rows:
        lines.append(f"| {row['architecture']} | {row['seed']} | {'pilot' if row['seed']==42 else 'replication'} | {row['status']} | {row.get('optimizer_steps','—')} | {fmt(row.get('budget_epoch'))} | {fmt(row.get('best_loss_epoch'))} | {row.get('best_loss_step','—')} | {fmt(row.get('best_loss'))} | {fmt(row.get('best_loss_checkpoint_val_minus_train_loss'))} | {fmt(row.get('best_loss_checkpoint_train_minus_val_forest_f1'))} | {fmt(row.get('best_loss_checkpoint_train_minus_val_forest_iou'))} | {fmt(row.get('runtime_seconds'),1)} |")
    if test_rows:
        lines += ['', '## Final test, primary validation-loss checkpoint', '',
                  'Each row uses the best validation-loss checkpoint and fixed threshold 0.50. Global metrics pool unique labelled pixels across all 117 test tiles. Macro summaries average tile metrics; undefined class scores are excluded. Test PR curves are descriptive only.', '',
                  '| Architecture | Seed | Test loss | Forest P | Forest R | Forest F1 | Forest IoU | Nonforest P | Nonforest R | Nonforest F1 | Nonforest IoU | mIoU | Accuracy |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in test_rows:
            lines.append(f"| {r['architecture']} | {r['seed']} | {fmt(r['test_loss'])} | {fmt(r['precision_forest'])} | {fmt(r['recall_forest'])} | {fmt(r['f1_forest'])} | {fmt(r['iou_forest'])} | {fmt(r['precision_nonforest'])} | {fmt(r['recall_nonforest'])} | {fmt(r['f1_nonforest'])} | {fmt(r['iou_nonforest'])} | {fmt(r['miou'])} | {fmt(r['accuracy'])} |")
    comparison = OUT / 'experiment_B_seed_comparison_summary.csv'
    if source_path(comparison).exists():
        comp = read_csv(comparison)
        lines += ['', '## Paired architecture deltas', '',
                  'Deltas are architecture minus vanilla on the same fixed 117 test tiles, reported by seed and summarized as descriptive mean ± SD; this is not a significance test.', '',
                  '| Comparison | Metric | Mean delta | SD across seeds | Seed deltas |',
                  '| --- | --- | ---: | ---: | --- |']
        for r in comp:
            lines.append(f"| {r['comparison']} | {r['metric']} | {fmt(r['mean_delta'])} | {fmt(r['sd_across_seeds'])} | {r['values_by_seed']} |")
    lines += ['', '## Artifacts', '',
        '- `experiment_B_validation_results.csv`: full-validation curve and train minibatch metrics.',
        '- `checkpoint_selection.csv`: best validation loss, Forest IoU, and mIoU checkpoint paths/hashes.',
        '- `experiment_B_final_test_results.csv` and `experiment_B_test_per_tile.csv`: pooled and source-level test results.',
        '- `experiment_B_test_by_filename_prefix.csv`: supplementary grouped metrics by the district-like filename prefix; not a geographic holdout analysis.',
        '- `experiment_B_seed_comparison.csv` and `experiment_B_seed_comparison_summary.csv`: same-tile paired seed deltas.',
        '- `curves/`: validation loss, Forest IoU and mIoU curves.',
        '- `resource_metrics.csv`: parameter counts, profiler MAC estimates, latency and GPU memory.',
        '- `qualitative_manifest.json` and `qualitative/`: shared preselected per-prefix test examples across models.',
        '- Each run directory contains resolved config, manifest, logs, optimizer steps, validation rows, checkpoints and TensorBoard events.', '',
        '## Interpretation', '',
        ('The pilots are exploratory; no architecture conclusion is drawn until both prespecified replication seeds finish. ' if not all_done else 'The mean and seed-to-seed spread above describe the observed comparison; differences are not evidence of statistical significance by themselves. '),
        ('The result does not isolate dataset-size causality because the split, test population and source distribution differ from the smaller experiment. A nested train-size ablation on a fixed validation/test split remains a separate study.'), '',
    ]
    diagnostics_report = OUT / 'diagnostics' / 'REPORT.md'
    if source_path(diagnostics_report).exists():
        lines += ['', source_path(diagnostics_report).read_text(encoding='utf-8')]
    if (source_path(OUT / 'architecture-improvement' / 'REPORT.md')).exists():
        lines += ['', '## Architecture improvement investigation', '',
                  '[Open the serial audit, fitting diagnostics, and iterative MFF+SE experiments](architecture-improvement/REPORT.md).', '']
    if (source_path(OUT / 'rgb-segformer' / 'REPORT.md')).exists():
        lines += ['', '## RGB reproduction and SegFormer B3', '',
                  '[Open RGB and MS architecture comparisons, training status, and diagnostics](rgb-segformer/REPORT.md).', '']
    (OUT / 'experiment_B_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"Updated report: {len(run_rows)} runs, {len(validations)} validation records, {len(test_rows)} test rows; completed={all_done}.")


if __name__ == '__main__':
    main()
