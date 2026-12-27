"""Experiment B runner; uses the pinned v3 split and existing A1 data path."""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT.parent))
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parent / 'experiment-A-early-step'))

from parse_config import ConfigParser
import data_loader.data_loaders as module_data
import model.model as module_arch
import train
from sampling import make_loader
from early_step_trainer import EarlyStepTrainer, append_csv, atomic_json, focal_parts
from utils.training_protocol import sha256_file


ARCH_CONFIGS = {
    'UNet': ROOT / 'config/protocol_v3/UNet_MS.json',
    'UNetSE': ROOT / 'config/protocol_v3/UNetSE_MS.json',
    'UNetMFFSE': ROOT / 'config/protocol_v3/UNetMFFSE_MS_normalized_masked_dropout06_seed42.json',
}
ARCH_LABELS = {'UNet': 'vanilla-unet-ms', 'UNetSE': 'unet-se-ms', 'UNetMFFSE': 'unet-mff-se-ms'}
SEEDS = (42, 123, 2024)
WEIGHTS = [10.0, 16.015226643744583]
WEIGHT_HASH = '466174b0c046d4c4abbfc9e1d677a52385e7a70efe07499bcf232968fd45b49d'
BUDGET_UPDATES_PER_EPOCH = 465  # ceil(929 * 16 / 32)
MAX_EPOCHS = 60
MAX_STEPS = BUDGET_UPDATES_PER_EPOCH * MAX_EPOCHS
VALIDATION_STEPS = list(range(BUDGET_UPDATES_PER_EPOCH, MAX_STEPS + 1, BUDGET_UPDATES_PER_EPOCH))

_ORIGINAL_LOADER = module_data.Landsat8TrainDataLoader
_ACTIVE_SEED = 42
_ACTIVE_RUN = 'unset'


def git_value(*args):
    try:
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return 'unavailable'


def sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def pin_config_hash(config: dict) -> None:
    digestable = copy.deepcopy(config)
    digestable['experiment_A'].pop('resolved_config_sha256', None)
    config['experiment_A']['resolved_config_sha256'] = sha_bytes(
        json.dumps(digestable, sort_keys=True, separators=(',', ':')).encode())


def architecture_factories():
    """Make dropout=.6 explicit for all three model families in this run."""
    from model.models.unet import UNet as UNetModel

    def vanilla(input_channels, num_classes, topology='ENC_4_DEC_4', dropout_p=0.6,
                input_mean=None, input_std=None, input_clip=10.0):
        return UNetModel(topology=topology, input_channels=input_channels,
                         num_classes=num_classes, input_mean=input_mean,
                         input_std=input_std, input_clip=input_clip,
                         dropout_p=dropout_p)

    def se(input_channels, num_classes, topology='ENC_4_DEC_4', se_reduction=16,
           se_flags=None, dropout_p=0.6, input_mean=None, input_std=None, input_clip=10.0):
        return UNetModel(topology=topology, input_channels=input_channels,
                         num_classes=num_classes, use_se=True, se_reduction=se_reduction,
                         se_flags=se_flags, input_mean=input_mean, input_std=input_std,
                         input_clip=input_clip, dropout_p=dropout_p)

    module_arch.UNet = vanilla
    module_arch.UNetSE = se


def make_config(architecture: str, seed: int, run_id: str, max_steps: int,
                schedule: list[int]) -> dict:
    config = json.loads(ARCH_CONFIGS[architecture].read_text(encoding='utf-8'))
    config['name'] = f'ExperimentB_ForestDataset1162_{architecture}_MS_v3'
    config['seed'] = seed
    config['n_gpu'] = 1
    args = config['train_data_loader']['args']
    args.update({
        'data_dir': str(ROOT / 'Data/AI_ForestWatch/Forest-Dataset/pickle_data'),
        'data_split_lists_path': str(ROOT / 'Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree'),
        'batch_size': 32, 'model_input_size': 128,
        'bands': list(range(1, 19)), 'num_classes': 2, 'one_hot': True,
        'split_manifest': str(OUT / 'split_manifest.json'),
        'split_manifest_sha256': sha256_file(OUT / 'split_manifest.json'),
        'normalization_path': str(OUT / 'normalization.json'),
        'normalization_sha256': sha256_file(OUT / 'normalization.json'),
        'input_clip': 10.0, 'num_workers': 0,
    })
    if architecture == 'UNet':
        config['arch']['args']['dropout_p'] = 0.6
    elif architecture == 'UNetSE':
        config['arch']['args']['dropout_p'] = 0.6
    else:
        config['arch']['args']['dropout_p'] = 0.6
    config['optimizer'] = {'type': 'AdamW', 'args': {'lr': 3e-4, 'weight_decay': 1e-4}}
    config['lr_scheduler'] = {'type': 'CosineAnnealingLR',
                              'args': {'T_max': 60, 'eta_min': 1e-6}}
    config['trainer'].update({
        'epochs': MAX_EPOCHS, 'save_dir': str(OUT / 'artifacts'),
        'pretrained_model': None, 'save_period': 10000, 'verbosity': 2,
        'monitor': 'min val_loss', 'early_stop': 10, 'grad_clip_max_norm': 0.5,
        'mode': 'train', 'amp': False, 'precision': 'fp32',
        'mask_unknown_labels': True, 'unknown_label': 0, 'ignore_index': -100,
    })
    config['protocol_id'] = 'ai_forestwatch_3seed_fp32_v3'
    config['protocol_ablation'] = {
        'experiment': 'Experiment B larger-dataset architecture comparison',
        'weighting': 'W1', 'gamma': 2, 'class_weights': WEIGHTS,
        'class_weights_sha256': WEIGHT_HASH,
    }
    config['sampling_ablation'] = {
        'strategy': 'random-16', 'crops_per_tile_per_sampling_epoch': 16,
        'source_tile_count': 929, 'crops_per_sampling_epoch': 929 * 16,
        'batch_size': 32, 'optimizer_updates_per_budget_epoch': BUDGET_UPDATES_PER_EPOCH,
        'crop_batches_per_budget_epoch': BUDGET_UPDATES_PER_EPOCH,
        'seed': seed, 'history_path': str(OUT / 'jobs' / run_id / 'sampling_epochs.jsonl'),
    }
    config['experiment_A'] = {
        'experiment_id': 'B-larger-dataset-architecture-comparison-v1',
        'run_id': run_id, 'validation_steps': schedule,
        'updates_per_budget_epoch': BUDGET_UPDATES_PER_EPOCH,
        'max_optimizer_steps': max_steps, 'strategy': 'random-16',
        'random_crops_per_source_per_sampling_epoch': 16,
        'validation_population_sha256': args['split_manifest_sha256'],
        'validation_tile_policy': 'four nonoverlapping 128x128 quadrants per complete 256x256 tile',
        'selection_threshold': 0.50,
        'primary_selection_criterion': 'minimum full-validation corrected W1 focal loss',
        'git': {'commit': git_value('rev-parse', 'HEAD'),
                'branch': git_value('branch', '--show-current'),
                'dirty': bool(git_value('status', '--porcelain'))},
    }
    config['experiment_B'] = {
        'experiment_id': 'B-larger-dataset-architecture-comparison-v1',
        'architecture': architecture, 'seed': seed, 'run_id': run_id,
        'pilot_seed': 42, 'replication_seeds': [123, 2024],
        'max_budget_epochs': MAX_EPOCHS,
        'early_stopping_patience': 10,
        'validation_steps': schedule,
        'stop_on_minimum_validation_loss': True,
        'primary_selection_criterion': 'minimum full-validation corrected W1 focal loss',
        'threshold': 0.50, 'test_status': 'not_run_until_validation_checkpoint_locked',
    }
    pin_config_hash(config)
    return config


class ExperimentBTrainer(EarlyStepTrainer):
    """Epoch-budgeted trainer with validation-loss patience and resumable checks."""
    def __init__(self, *args, **kwargs):
        self.bad_val_epochs = 0
        self.stop_reason = None
        super().__init__(*args, **kwargs)
        if self.config.resume is not None and self.validation_rows_path.exists():
            with self.validation_rows_path.open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            best = float('inf')
            for row in rows:
                value = float(row['val_loss'])
                if value < best:
                    best = value
                    self.bad_val_epochs = 0
                else:
                    self.bad_val_epochs += 1
        self.patience = int(self.config['trainer']['early_stop'])
        self.min_delta = 0.0

    def train(self):
        saved_rng = self._capture_rng_state() if self.config.resume is not None else None
        iterator = iter(self.data_loader)
        if saved_rng is not None:
            self._restore_rng_state(saved_rng)
        window = self._metrics_window()
        scheduled = set(self.schedule)
        self.model.train()
        scheduled.discard(self.global_step)
        while self.global_step < self.max_updates:
            wait_started = time.perf_counter()
            data, target = next(iterator)
            wait = time.perf_counter() - wait_started
            compute_started = time.perf_counter()
            data = data.to(self.device, non_blocking=True)
            target = target.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            logits, prob = self.model(data)
            loss_target, labelled = self._prepare_target(target, prob.shape[1])
            metric_target, _ = self._prepare_metric_target(target, prob.shape[1])
            loss = self.criterion(logits, loss_target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at step {self.global_step + 1}')
            weighted_sum, weight_den, plain_sum, count, raw, _ = focal_parts(logits, loss_target, self.weights)
            if int(labelled.sum().item()) == 0:
                raise RuntimeError('Random-16 yielded a crop batch without any supervised labels')
            loss.backward()
            preclip = float(torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip_max_norm, error_if_nonfinite=True).item())
            self.optimizer.step()
            self.global_step += 1
            self.crops_seen += int(data.shape[0])
            window['confusion'].update(prob.detach(), metric_target)
            self._record_batch(window, loss, weight_den, plain_sum, count, raw,
                               loss_target, preclip, wait, time.perf_counter() - compute_started)
            elapsed = self._elapsed()
            append_row = {
                'run_id': self.output_dir.name, 'global_step': self.global_step,
                'budget_epoch': self._budget_epoch(), 'epoch': int(math.ceil(self.global_step / self.budget_updates)),
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'batch_loss_weighted_focal': float(loss.detach().item()),
                'batch_common_unweighted_focal': float(plain_sum.detach().item()) / max(int(count.item()), 1),
                'preclip_grad_norm': preclip, 'clip_threshold': self.grad_clip_max_norm,
                'clipped': preclip > self.grad_clip_max_norm,
                'crops_this_step': int(data.shape[0]), 'crops_seen': self.crops_seen,
                'source_exposures_cumulative': sum(self.exposure_tracker.exposures.values()),
                'unique_training_sources_seen': sum(v > 0 for v in self.exposure_tracker.exposures.values()),
                'data_loader_wait_seconds': wait,
                'step_wall_seconds': time.perf_counter() - compute_started,
                'elapsed_seconds': elapsed, 'scheduler_epoch_position': self.lr_scheduler.last_epoch,
            }
            append_csv(self.output_dir / 'optimizer_steps.csv', append_row, list(append_row))
            if self.global_step in scheduled:
                previous_best = self.best['best_val_loss']['value'] if self.best['best_val_loss'] else None
                window = self._finish_validation(window)
                current_best = self.best['best_val_loss']['value']
                if previous_best is None or current_best < previous_best - self.min_delta:
                    self.bad_val_epochs = 0
                else:
                    self.bad_val_epochs += 1
                scheduled.remove(self.global_step)
                window = self._metrics_window()
                if self.bad_val_epochs >= self.patience:
                    self.stop_reason = f'early_stopping_patience_{self.patience}'
                    break
            elif self.global_step % 100 == 0:
                atomic_json(self.output_dir / 'progress.json', {
                    'status': 'running', 'global_step': self.global_step,
                    'max_optimizer_steps': self.max_updates, 'budget_epoch': self._budget_epoch(),
                    'crops_seen': self.crops_seen,
                    'source_exposures_cumulative': sum(self.exposure_tracker.exposures.values()),
                    'unique_training_sources_seen': sum(v > 0 for v in self.exposure_tracker.exposures.values()),
                    'elapsed_seconds': self._elapsed(),
                    'current_lr': self.optimizer.param_groups[0]['lr'],
                    'bad_validation_epochs': self.bad_val_epochs,
                })
        if self.global_step == self.max_updates and self.global_step not in set(self.schedule):
            self._finish_validation(window)
        self._write_final_summary()
        self.close_tensorboard()

    def _write_final_summary(self):
        super()._write_final_summary()
        path = self.output_dir / 'training_summary.json'
        summary = json.loads(path.read_text(encoding='utf-8'))
        summary.update({'max_budget_epochs': MAX_EPOCHS,
                        'updates_per_budget_epoch': self.budget_updates,
                        'bad_validation_epochs_at_stop': self.bad_val_epochs,
                        'stop_reason': self.stop_reason or 'max_epoch_budget_reached',
                        'validation_source_count': len(self.validation_data_loader.dataset.data_list),
                        'test_status': 'not_run_pending_all_architecture_seed_checkpoints'})
        atomic_json(path, summary)


def random16_loader(*args, mode='train', **kwargs):
    original = _ORIGINAL_LOADER(*args, mode=mode, **kwargs)
    if mode != 'train':
        return original
    history = OUT / 'jobs' / _ACTIVE_RUN / 'sampling_epochs.jsonl'
    history.parent.mkdir(parents=True, exist_ok=True)
    return make_loader(original, 'random-16', seed=_ACTIVE_SEED, history=history)


def prepare_queue():
    (OUT / 'configs').mkdir(parents=True, exist_ok=True)
    (OUT / 'jobs').mkdir(parents=True, exist_ok=True)
    jobs = []
    for architecture in ('UNet', 'UNetSE', 'UNetMFFSE'):
        for seed in SEEDS:
            run_id = f'{ARCH_LABELS[architecture]}-s{seed}'
            preflight = seed == 42
            config = make_config(architecture, seed, run_id,
                                 2 if preflight else MAX_STEPS,
                                 [1, 2] if preflight else VALIDATION_STEPS)
            if preflight:
                config['experiment_B']['max_budget_epochs'] = 1
                config['experiment_B']['early_stopping_patience'] = None
            config_path = OUT / 'configs' / f'{run_id}.json'
            config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
            status = 'preflight_pending' if preflight else 'queued_replication'
            jobs.append({'run_id': run_id, 'architecture': architecture, 'seed': seed,
                         'role': 'pilot' if seed == 42 else 'prespecified_replication',
                         'status': status, 'config': str(config_path.relative_to(ROOT)),
                         'launch_command': f'.venv/Scripts/python.exe {str((OUT / "run_experiment_B.py").relative_to(ROOT)).replace(chr(92), "/")} --architecture {architecture} --seed {seed}',
                         'resume_template': f'.venv/Scripts/python.exe {str((OUT / "run_experiment_B.py").relative_to(ROOT)).replace(chr(92), "/")} --architecture {architecture} --seed {seed} --resume <path-to-model_last.pth>',
                         'max_epochs': MAX_EPOCHS, 'early_stopping_patience': 10})
    atomic_json(OUT / 'queued_jobs.json', {'experiment_id': 'B-larger-dataset-architecture-comparison-v1',
        'queue_order': 'all seed-42 pilots in architecture order first; then seeds 123 and 2024 for each architecture in architecture order',
        'jobs': jobs})


def mark_smokes_passed():
    results = []
    for architecture in ('UNet', 'UNetSE', 'UNetMFFSE'):
        run_id = f'{ARCH_LABELS[architecture]}-s42-smoke'
        model_dir = (OUT / 'jobs' / run_id / 'artifacts' / 'models' /
                     f'ExperimentB_ForestDataset1162_{architecture}_MS_v3' /
                     architecture / run_id)
        summary = json.loads((model_dir / 'training_summary.json').read_text(encoding='utf-8'))
        steps = list(csv.DictReader((model_dir / 'optimizer_steps.csv').open(encoding='utf-8')))
        vals = list(csv.DictReader((model_dir / 'validation_metrics.csv').open(encoding='utf-8')))
        checkpoint = model_dir / 'model_last.pth'
        ok = (summary.get('total_optimizer_steps') == 2 and len(steps) == 2 and
              len(vals) == 2 and checkpoint.is_file() and vals[-1].get('val_source_tiles') == '116')
        if not ok:
            raise RuntimeError(f'Smoke/resume acceptance failed for {architecture}: {summary}')
        results.append({'architecture': architecture, 'run_id': run_id, 'status': 'passed',
                        'train_steps': 2, 'full_validation_passes': 2,
                        'validation_sources': 116,
                        'last_checkpoint': str(checkpoint.relative_to(ROOT)),
                        'optimizer_state_present': bool(torch.load(checkpoint, map_location='cpu',
                                                                   weights_only=False).get('optimizer'))})
        config = json.loads((OUT / 'jobs' / run_id / 'config.json').read_text(encoding='utf-8'))
        atomic_json(OUT / 'jobs' / run_id / 'run_manifest.json', {
            'experiment_id': 'B-larger-dataset-architecture-comparison-v1',
            'run_id': run_id, 'architecture': architecture, 'seed': 42,
            'role': 'smoke', 'status': 'smoke_passed',
            'resolved_config_sha256': config['experiment_A']['resolved_config_sha256'],
            'split_sha256': config['train_data_loader']['args']['split_manifest_sha256'],
            'normalization_sha256': config['train_data_loader']['args']['normalization_sha256'],
            'training_summary': summary, 'checkpoint_reload_and_resume': True,
            'validation_sources': 116, 'test_status': 'not_run',
            'python': platform.python_version(), 'pytorch': torch.__version__,
            'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        })
    atomic_json(OUT / 'smoke_test_results.json', {'status': 'passed', 'runs': results})
    queue = json.loads((OUT / 'queued_jobs.json').read_text(encoding='utf-8'))
    for job in queue['jobs']:
        if job['seed'] == 42:
            job['status'] = 'pilot_ready'
    atomic_json(OUT / 'queued_jobs.json', queue)


def set_queue_status(run_id: str, status: str, **fields):
    path = OUT / 'queued_jobs.json'
    if not path.exists():
        return
    queue = json.loads(path.read_text(encoding='utf-8'))
    for job in queue['jobs']:
        if job['run_id'] == run_id:
            job.update({'status': status, **fields})
            break
    atomic_json(path, queue)


def run_one(architecture: str, seed: int, smoke: bool = False, resume: str | None = None):
    global _ACTIVE_SEED, _ACTIVE_RUN
    _ACTIVE_SEED = seed
    run_id = f'{ARCH_LABELS[architecture]}-s{seed}' + ('-smoke' if smoke else '')
    _ACTIVE_RUN = run_id
    schedule = ([1, 2] if resume else [1]) if smoke else VALIDATION_STEPS
    max_steps = (2 if resume else 1) if smoke else MAX_STEPS
    config = make_config(architecture, seed, run_id, max_steps, schedule)
    if smoke:
        config['experiment_B']['max_budget_epochs'] = 1
        config['experiment_B']['early_stopping_patience'] = 999
        config['trainer']['early_stop'] = 999
    run_root = OUT / 'jobs' / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    if not smoke:
        set_queue_status(run_id, 'running', started_utc=datetime.now(timezone.utc).isoformat())
    config['trainer']['save_dir'] = str(run_root / 'artifacts')
    pin_config_hash(config)
    cfgpath = run_root / 'config.json'
    cfgpath.write_text(json.dumps(config, indent=2), encoding='utf-8')
    if resume:
        run_id = Path(resume).resolve().parent.name
        _ACTIVE_RUN = run_id
    module_data.Landsat8TrainDataLoader = random16_loader
    architecture_factories()
    train.Trainer = ExperimentBTrainer
    parser = ConfigParser(config, resume=resume, run_id=run_id)
    manifest_path = run_root / 'run_manifest.json'
    run_manifest = {
        'experiment_id': 'B-larger-dataset-architecture-comparison-v1',
        'run_id': run_id, 'architecture': architecture, 'seed': seed,
        'role': ('smoke' if smoke else ('pilot' if seed == 42 else 'prespecified_replication')),
        'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'repo_sha': git_value('rev-parse', 'HEAD'), 'branch': git_value('branch', '--show-current'),
        'dirty_worktree': bool(git_value('status', '--porcelain')),
        'resolved_config_sha256': config['experiment_A']['resolved_config_sha256'],
        'split_sha256': config['train_data_loader']['args']['split_manifest_sha256'],
        'normalization_sha256': config['train_data_loader']['args']['normalization_sha256'],
        'train_val_test_sources': {'train': 929, 'val': 116, 'test': 117},
        'sampling': config['sampling_ablation'],
        'optimizer': config['optimizer'], 'scheduler': config['lr_scheduler'],
        'class_weights': WEIGHTS, 'focal_gamma': 2,
        'dropout': 0.6, 'gradient_clip': 0.5, 'precision': 'fp32',
        'max_budget_epochs': MAX_EPOCHS, 'early_stopping_patience': 10,
        'checkpoint_policy': config['experiment_B']['primary_selection_criterion'],
        'threshold': 0.5, 'test_status': 'not_run',
        'python': platform.python_version(), 'pytorch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    }
    atomic_json(manifest_path, run_manifest)
    try:
        train.main(parser)
        summary_path = Path(parser.models_dir) / 'training_summary.json'
        if summary_path.exists():
            run_manifest['training_summary_path'] = str(summary_path.relative_to(ROOT))
            run_manifest['status'] = 'smoke_passed' if smoke else 'completed'
            run_manifest['training_summary'] = json.loads(summary_path.read_text(encoding='utf-8'))
            if not smoke:
                set_queue_status(run_id, 'completed', ended_utc=run_manifest['ended_utc'] if 'ended_utc' in run_manifest else datetime.now(timezone.utc).isoformat(),
                                 summary_path=str(summary_path.relative_to(ROOT)))
        run_manifest['ended_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(manifest_path, run_manifest)
    except Exception as exc:
        run_manifest.update({'status': 'failed', 'ended_utc': datetime.now(timezone.utc).isoformat(),
                             'error': f'{type(exc).__name__}: {exc}'})
        atomic_json(manifest_path, run_manifest)
        if not smoke:
            set_queue_status(run_id, 'failed', error=run_manifest['error'])
        raise
    finally:
        module_data.Landsat8TrainDataLoader = _ORIGINAL_LOADER
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-queue', action='store_true')
    parser.add_argument('--smoke-all', action='store_true')
    parser.add_argument('--run-pilots', action='store_true')
    parser.add_argument('--run-replications', action='store_true')
    parser.add_argument('--architecture', choices=tuple(ARCH_CONFIGS))
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume')
    args = parser.parse_args()
    if args.prepare_queue:
        prepare_queue()
    elif args.smoke_all:
        for arch in ('UNet', 'UNetSE', 'UNetMFFSE'):
            run_one(arch, 42, smoke=True)
            checkpoint = OUT / 'jobs' / f'{ARCH_LABELS[arch]}-s42-smoke' / 'artifacts' / 'models' / f'ExperimentB_ForestDataset1162_{arch}_MS_v3' / arch / f'{ARCH_LABELS[arch]}-s42-smoke' / 'model_last.pth'
            run_one(arch, 42, smoke=True, resume=str(checkpoint))
        mark_smokes_passed()
    elif args.run_pilots:
        for arch in ('UNet', 'UNetSE', 'UNetMFFSE'):
            run_one(arch, 42)
    elif args.run_replications:
        for arch in ('UNet', 'UNetSE', 'UNetMFFSE'):
            for seed in (123, 2024):
                run_one(arch, seed)
    elif args.architecture and args.seed:
        run_one(args.architecture, args.seed, args.smoke, args.resume)
    else:
        parser.error('select an action')


if __name__ == '__main__':
    main()
