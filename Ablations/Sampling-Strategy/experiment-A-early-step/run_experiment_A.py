"""Reproducible launcher for the two fixed-update Experiment A runs."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parent))

from parse_config import ConfigParser
import data_loader.data_loaders as module_data
import train
from sampling import make_loader
from early_step_trainer import EarlyStepTrainer


VALIDATION_STEPS = [100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2360, 3000, 4000, 5000]
WEIGHTING_ROOT = ROOT / 'Ablations/Sampling-Strategy/protocol-lr-weighting-p10'
ARCH_ROOT = ROOT / 'Ablations/Sampling-Strategy/architecture-ms-final'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return 'unavailable'


_OriginalLoader = module_data.Landsat8TrainDataLoader
_active_run_id = None


def random16_loader(*args, mode='train', **kwargs):
    original = _OriginalLoader(*args, mode=mode, **kwargs)
    if mode != 'train':
        return original
    history = OUT / _active_run_id / 'sampling_epochs.jsonl'
    history.parent.mkdir(parents=True, exist_ok=True)
    return make_loader(original, 'random-16', seed=42, history=history)


def base_config(arch: str) -> tuple[dict, str, str]:
    if arch == 'UNet':
        config_path = WEIGHTING_ROOT / 'selected_config.json'
        config = json.loads(config_path.read_text(encoding='utf-8'))
        # Prior frozen W1 initialization/checkpoint from the exact same model recipe.
        prior_dir = (WEIGHTING_ROOT / 'jobs/weighting-W1/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42')
        expected_init = json.loads((prior_dir / 'initialization.json').read_text())['state_sha256']
        prior_checkpoint = prior_dir / 'model_best.pth'
        run_key = 'vanilla-unet-ms-s42'
    else:
        config_path = ROOT / 'Ablations/Sampling-Strategy/architecture-ms-final/jobs/mffse-s42/config.json'
        config = json.loads(config_path.read_text(encoding='utf-8'))
        prior_dir = (ARCH_ROOT / 'jobs/mffse-s42/models/Landsat8_UNetMFFSE_MS_v3/UNetMFFSE/s42')
        expected_init = json.loads((prior_dir / 'initialization.json').read_text())['state_sha256']
        prior_checkpoint = prior_dir / 'model_best.pth'
        run_key = 'unet-mff-se-ms-s42'
    config['seed'] = 42
    config['n_gpu'] = 1
    config['optimizer'] = {'type': 'AdamW', 'args': {'lr': 0.0003, 'weight_decay': 0.0001}}
    config['lr_scheduler'] = {'type': 'CosineAnnealingLR', 'args': {'T_max': 60, 'eta_min': 1e-6}}
    config['train_data_loader']['type'] = 'Landsat8TrainDataLoader'
    config['train_data_loader']['args']['batch_size'] = 32
    config['train_data_loader']['args']['num_workers'] = 0
    config['trainer'].update({'epochs': 60, 'pretrained_model': None, 'save_period': 10000,
        'monitor': 'min val_loss', 'early_stop': 10, 'grad_clip_max_norm': 0.5, 'mode': 'train',
        'amp': False, 'precision': 'fp32', 'mask_unknown_labels': True,
        'unknown_label': 0, 'ignore_index': -100})
    config['trainer'].pop('initial_state_path', None)
    config['trainer'].pop('initial_state_sha256', None)
    config['protocol_ablation'] = {'job': 'experiment-A-random16', 'weighting': 'W1', 'gamma': 2,
        'class_weights': [10.0, 16.015226643744583],
        'class_weights_sha256': '466174b0c046d4c4abbfc9e1d677a52385e7a70efe07499bcf232968fd45b49d'}
    return config, expected_init, str(prior_checkpoint)


def build_run(arch: str, preflight: bool = False) -> None:
    config, expected_init, prior_checkpoint = base_config(arch)
    run_key = 'vanilla-unet-ms-s42' if arch == 'UNet' else 'unet-mff-se-ms-s42'
    if preflight:
        run_key += '-preflight6'
    run_root = OUT / run_key
    run_root.mkdir(parents=True, exist_ok=True)
    config['name'] = f"ExperimentA_{config['name']}"
    config['trainer']['save_dir'] = str(run_root / 'artifacts')
    validation_steps = [1] if preflight else VALIDATION_STEPS
    max_optimizer_steps = 1 if preflight else 5000
    config['experiment_A'] = {
        'experiment_id': 'A-early-step-validation-v1', 'run_id': run_key,
        'validation_steps': validation_steps, 'max_optimizer_steps': max_optimizer_steps,
        'updates_per_budget_epoch': 2360, 'strategy': 'random-16',
        'random_crops_per_source_per_sampling_epoch': 16,
        'expected_initial_state_sha256': expected_init,
        'prior_checkpoint': prior_checkpoint,
        'validation_population_sha256': config['train_data_loader']['args']['split_manifest_sha256'],
        'validation_tile_policy': 'four nonoverlapping 128x128 quadrants per complete 256x256 tile',
        'selection_threshold': 0.50, 'primary_selection_criterion': 'minimum full-validation corrected W1 focal loss',
        'git': {'commit': git_value('rev-parse', 'HEAD'), 'branch': git_value('branch', '--show-current'),
                'dirty': bool(git_value('status', '--porcelain'))},
    }
    config['sampling_ablation'] = {'strategy': 'random-16', 'crops_per_tile_per_sampling_epoch': 16,
        'updates_per_budget_epoch': 2360, 'max_optimizer_steps': max_optimizer_steps,
        'reference_crops_per_budget_epoch': 75520, 'output_root': str(run_root),
        'seed': 42, 'sampling_epochs_per_budget_epoch': 16}
    resolved = json.dumps(config, sort_keys=True, separators=(',', ':')).encode()
    config['experiment_A']['resolved_config_sha256'] = hashlib.sha256(resolved).hexdigest()
    # ConfigParser owns standard log/model directory creation and writes resolved config.
    config_file = run_root / 'config.json'
    config_file.write_text(json.dumps(config, indent=2), encoding='utf-8')
    (run_root / 'command.txt').write_text(
        f'python Ablations/Sampling-Strategy/experiment-A-early-step/run_experiment_A.py --arch {arch}\n',
        encoding='utf-8')
    (run_root / 'run_manifest.json').write_text(json.dumps({
        'experiment_id': 'A-early-step-validation-v1', 'architecture': arch, 'seed': 42,
        'status': 'running', 'config_sha256': hashlib.sha256(resolved).hexdigest(),
        'source_config': str(config_file), 'prior_checkpoint': prior_checkpoint,
        'prior_checkpoint_sha256': sha256(Path(prior_checkpoint)),
        'split_sha256': config['train_data_loader']['args']['split_manifest_sha256'],
        'normalization_sha256': config['train_data_loader']['args']['normalization_sha256'],
        'git': config['experiment_A']['git'], 'python': platform.python_version(),
        'pytorch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'validation_steps': validation_steps, 'max_optimizer_steps': max_optimizer_steps,
        'W1_weights': config['protocol_ablation']['class_weights'], 'initial_lr': 0.0003,
        'scheduler': config['lr_scheduler'], 'class_weights': config['protocol_ablation']['class_weights'],
        'selection': 'validation-only; independent minimum loss, maximum Forest IoU, maximum mIoU; threshold 0.50',
        'test_status': 'not_run_pending_validation_lock'
    }, indent=2), encoding='utf-8')
    parser = ConfigParser(config, run_id=run_key)
    global _active_run_id
    _active_run_id = run_key
    module_data.Landsat8TrainDataLoader = random16_loader
    train.Trainer = EarlyStepTrainer
    train.main(parser)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', choices=['UNet', 'UNetMFFSE'], required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    build_run(args.arch, args.preflight)
