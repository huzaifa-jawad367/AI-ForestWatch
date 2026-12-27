"""One controlled dropout follow-up, isolated from the completed nine-run suite."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(EXP), str(EXP.parent), str(EXP.parent / 'experiment-A-early-step')]

import torch
import run_experiment_B as experiment
import run_diagnostics as diagnostics
from parse_config import ConfigParser
from sampling import make_loader
from early_step_trainer import atomic_json
import train


class FollowupTrainer(experiment.ExperimentBTrainer):
    def _log_validation(self, row, train_summary):
        super()._log_validation(row, train_summary)
        for key, value in row.items():
            if (key == 'accuracy' or key.startswith(('precision_', 'recall_', 'f1_', 'iou_', 'dice_', 'mean_'))) and isinstance(value, (int, float)) and math.isfinite(float(value)):
                self.tb_writer.add_scalar('val/' + key, value, self.global_step)
        for metric in ('f1_forest', 'iou_forest', 'mean_iou', 'precision_forest', 'recall_forest'):
            training = train_summary.get('train_minibatch_' + metric)
            if training is not None:
                self.tb_writer.add_scalar('gap/train_minus_val_' + metric, training - row[metric], self.global_step)
        self.tb_writer.flush()


def completed_report(followup_root, baseline_job, run_id, cfg, model_path):
    followup_job = dict(run_id=run_id, architecture=baseline_job['architecture'], seed=42)
    # Evaluation reads the exact isolated resolved config and strict checkpoint graph.
    original_config_reader = diagnostics.config
    diagnostics.config = lambda job: cfg if job['run_id'] == run_id else original_config_reader(job)
    rows = []
    for split in ('train', 'val'):
        data_loader = diagnostics.loader(split)
        rows.append(diagnostics.evaluate(followup_job, model_path / 'checkpoints/best_val_loss.pth', data_loader, split, 'best_val_loss'))
        del data_loader
    diagnostics.write_csv(followup_root / 'eval_mode_results.csv', rows)
    summary = json.loads((model_path / 'training_summary.json').read_text())
    summary['test_status'] = 'not_run_by_design_validation_only_followup'
    atomic_json(model_path / 'training_summary.json', summary)
    baseline_train = next(r for r in diagnostics.read_csv(HERE / 'train_eval.csv') if r['run_id'] == baseline_job['run_id'] and r['policy'] == 'best_val_loss')
    baseline_val = next(r for r in diagnostics.read_csv(HERE / 'checkpoint_policy_validation.csv') if r['run_id'] == baseline_job['run_id'] and r['policy'] == 'best_val_loss')
    lines = ['### Targeted follow-up: dropout 0.6 versus 0.2', '',
             f"Status: completed. One exploratory {baseline_job['architecture']} seed-42 run, trained from the same initialization procedure. Only dropout changes from 0.6 to 0.2; the frozen split, Random-16/A1, W1 loss, batch 32, LR 3e-4, optimizer, scheduler, weight decay, clipping, precision, patience 10, and maximum 60 epochs are retained. Primary selection remains minimum validation loss. No test inference is run for this follow-up.", '',
             f"Stopped at epoch {summary['budget_epoch']:.0f}, step {summary['total_optimizer_steps']:,}, reason `{summary['stop_reason']}`. Selected epoch {summary['best_checkpoints']['best_val_loss']['budget_epoch']:.0f}. Recorded runtime: {summary['runtime_seconds']/60:.1f} minutes.", '',
             '| Configuration | Split | Loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for label, r in [('Dropout 0.6 (baseline)', baseline_train), ('Dropout 0.6 (baseline)', baseline_val), ('Dropout 0.2', rows[0]), ('Dropout 0.2', rows[1])]:
        lines.append(f"| {label} | {r['split']} | " + ' | '.join(diagnostics.f(r[k]) for k in ('loss', 'precision_forest', 'recall_forest', 'f1_forest', 'iou_forest', 'miou')) + ' |')
    delta_loss = float(rows[1]['loss']) - float(baseline_val['loss'])
    delta_iou = float(rows[1]['iou_forest']) - float(baseline_val['iou_forest'])
    delta_recall = float(rows[1]['recall_forest']) - float(baseline_val['recall_forest'])
    lines += ['', f"At the minimum-loss checkpoint, dropout 0.2 changes validation loss by {delta_loss:+.6f}, Forest IoU by {delta_iou:+.4f}, and Forest recall by {delta_recall:+.4f}. This is one seed and does not establish a global recipe or an architecture ranking.", '',
              '![Controlled dropout validation curves](diagnostics/followup-dropout02/validation_curves.png)', '',
              'Artifacts: [prespecified plan](diagnostics/followup-dropout02/plan.json), [evaluation metrics](diagnostics/followup-dropout02/eval_mode_results.csv), [run directory](diagnostics/followup-dropout02). TensorBoard validation metrics are explicitly logged for this follow-up.', '']
    (HERE / 'followup_report.md').write_text('\n'.join(lines), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for path, label in [(diagnostics.model_dir(baseline_job) / 'validation_metrics.csv', 'dropout 0.6'), (model_path / 'validation_metrics.csv', 'dropout 0.2')]:
        data = diagnostics.read_csv(path)
        for ax, metric in zip(axes, ('val_loss', 'iou_forest', 'f1_forest')):
            ax.plot([float(r['budget_epoch']) for r in data], [float(r[metric]) for r in data], label=label)
            ax.set_xlabel('Random-16 sampling epoch'); ax.set_ylabel(metric); ax.grid(alpha=.25); ax.legend(loc='lower right')
    fig.tight_layout(); fig.savefig(followup_root / 'validation_curves.png', dpi=160); plt.close(fig)
    diagnostics.refresh_report()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--architecture', choices=('UNet', 'UNetSE', 'UNetMFFSE'), required=True)
    ap.add_argument('--reason', required=True)
    args = ap.parse_args()
    root = HERE / 'followup-dropout02'
    root.mkdir(exist_ok=True)
    if (root / 'plan.json').exists():
        raise RuntimeError('Follow-up already exists; refusing to overwrite a run')
    baseline = next(j for j in diagnostics.jobs() if j['architecture'] == args.architecture and j['seed'] == 42)
    run_id = baseline['run_id'] + '-dropout02'
    cfg = experiment.make_config(args.architecture, 42, run_id, experiment.MAX_STEPS, experiment.VALIDATION_STEPS)
    cfg['arch']['args']['dropout_p'] = 0.2
    cfg['trainer']['save_dir'] = str(root / 'artifacts')
    cfg['sampling_ablation']['history_path'] = str(root / 'sampling_epochs.jsonl')
    cfg['experiment_A']['experiment_id'] = 'B-diagnostics-single-dropout-followup'
    cfg['experiment_B']['experiment_id'] = 'B-diagnostics-single-dropout-followup'
    experiment.pin_config_hash(cfg)
    atomic_json(root / 'config.json', cfg)
    atomic_json(root / 'plan.json', dict(status='running', baseline_run=baseline['run_id'], run_id=run_id,
        architecture=args.architecture, seed=42, changed_training_hyperparameters={'dropout_p': {'baseline': 0.6, 'followup': 0.2}},
        rationale=args.reason, checkpoint_rule='minimum full validation W1 focal loss', test_used_for_selection=False,
        maximum_epochs=60, patience=10, run_from_scratch=True, config_sha256=cfg['experiment_A']['resolved_config_sha256']))
    (HERE / 'followup_report.md').write_text('### Targeted follow-up: dropout 0.6 versus 0.2\n\nStatus: running. One ' + args.architecture + ' seed-42 run; only dropout changes to 0.2. Maximum 60 Random-16 epochs, patience 10, minimum validation-loss selection. No test inference.\n\nRationale: ' + args.reason + '\n\n[Locked plan](diagnostics/followup-dropout02/plan.json); [training artifacts](diagnostics/followup-dropout02/artifacts).\n', encoding='utf-8')
    diagnostics.refresh_report()
    original_loader = experiment._ORIGINAL_LOADER
    def followup_loader(*a, mode='train', **kw):
        source = original_loader(*a, mode=mode, **kw)
        return make_loader(source, 'random-16', 42, root / 'sampling_epochs.jsonl') if mode == 'train' else source
    experiment.module_data.Landsat8TrainDataLoader = followup_loader
    experiment.architecture_factories()
    train.Trainer = FollowupTrainer
    parser = ConfigParser(cfg, run_id=run_id)
    train.main(parser)
    experiment.module_data.Landsat8TrainDataLoader = original_loader
    completed_report(root, baseline, run_id, cfg, Path(parser.models_dir))
    plan = json.loads((root / 'plan.json').read_text())
    plan['status'] = 'completed'
    atomic_json(root / 'plan.json', plan)
    atomic_json(HERE / 'followup_status.json', dict(status='completed', run_id=run_id))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        atomic_json(HERE / 'followup_status.json', dict(status='failed', error=f'{type(exc).__name__}: {exc}'))
        raise
