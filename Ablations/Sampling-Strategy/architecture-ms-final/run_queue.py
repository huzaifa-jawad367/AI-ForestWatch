"""Run the requested MS architecture matrix in isolated sequential processes."""
import argparse
import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLING = HERE.parent
ROOT = SAMPLING.parent.parent
PROTOCOL = SAMPLING / 'protocol-lr-weighting-p10'
sys.path[:0] = [str(ROOT), str(SAMPLING), str(PROTOCOL)]
from report import atomic_json

JOBS = [('mff-s42', 'UNetMFF', 42), ('se-s42', 'UNetSE', 42),
        ('mffse-s42', 'UNetMFFSE', 42), ('mffse-s123', 'UNetMFFSE', 123),
        ('mffse-s2024', 'UNetMFFSE', 2024)]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_dir(job):
    c = read(HERE / 'jobs' / job / 'config.json')
    return HERE / 'jobs' / job / 'models' / c['name'] / c['arch']['type'] / f"s{c['seed']}"


def prepare():
    from utils.training_protocol import validate_training_config
    recipe = read(PROTOCOL / 'FINAL_RECIPE.json')
    reference = read(PROTOCOL / 'selected_config.json')
    plan = {'queue': [j for j, _, _ in JOBS], 'jobs': JOBS,
            'frozen_recipe_sha256': digest(PROTOCOL / 'FINAL_RECIPE.json'),
            'max_epochs': 60, 'patience': 10, 'seeds': [42, 123, 2024],
            'seed_note': 'No three-seed set documented; explicitly selected 42, 123, 2024.',
            'checkpoint_rule': 'min val_loss', 'test_used_for_selection': False,
            'recipe': recipe}
    if (HERE / 'plan.json').exists() and read(HERE / 'plan.json') != json.loads(json.dumps(plan)):
        raise ValueError('Existing plan differs; refusing to change a running suite')
    atomic_json(HERE / 'plan.json', plan)
    for job, arch, seed in JOBS:
        source = read(ROOT / 'config' / 'protocol_v3' / f'{arch}_MS.json')
        c = copy.deepcopy(reference)
        c['name'] = source['name']
        c['arch'] = source['arch']
        c['arch']['args']['dropout_p'] = recipe['dropout']
        c['seed'] = seed
        c['trainer'].update(epochs=60, early_stop=10, save_dir=str(HERE / 'jobs' / job), pretrained_model=None)
        for key in ('initial_state_path', 'initial_state_sha256'):
            c['trainer'].pop(key, None)
        c['protocol_ablation']['job'] = job
        c['sampling_ablation'].update(seed=seed, output_root=str(HERE / 'jobs' / job))
        c['architecture_suite'] = {'job': job, 'recipe_sha256': plan['frozen_recipe_sha256']}
        validate_training_config(c)
        path = HERE / 'jobs' / job / 'config.json'
        if path.exists() and read(path) != c:
            raise ValueError(f'Existing config differs: {job}')
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, c)
    reports()


def install_factories():
    """Expose the underlying architectures' explicit dropout argument locally."""
    import model.model as module
    def mff(**kwargs):
        return module.UNetModel(use_mff=True, use_se=False, **kwargs)
    def se(**kwargs):
        return module.UNetModel(use_mff=False, use_se=True, **kwargs)
    module.UNetMFF = mff
    module.UNetSE = se


def train_job(job):
    import train
    import budget_trainer
    import trainer.trainer as trainer_module
    from parse_config import ConfigParser
    from sampling import make_loader
    from protocol_trainer import ProtocolTrainer
    from utils.training_protocol import validate_training_config, load_checkpoint, assert_resume_compatible
    c = read(HERE / 'jobs' / job / 'config.json')
    validate_training_config(c)
    if digest(PROTOCOL / 'FINAL_RECIPE.json') != c['architecture_suite']['recipe_sha256']:
        raise ValueError('Frozen recipe changed')
    resume = model_dir(job) / 'model_last.pth'
    if resume.exists():
        checkpoint = load_checkpoint(resume)
        assert_resume_compatible(c, checkpoint['config'])
        for key in ('protocol_ablation', 'architecture_suite'):
            if c[key] != checkpoint['config'][key]:
                raise ValueError(f'Resume mismatch: {key}')
        del checkpoint
    else:
        resume = None
    parsed = ConfigParser(c, resume=resume, run_id=f"s{c['seed']}")
    install_factories()
    original_loader = train.module_data.Landsat8TrainDataLoader
    def loader(*args, **kwargs):
        original = original_loader(*args, **kwargs)
        if kwargs.get('mode', 'train') == 'train':
            return make_loader(original, 'baseline', c['seed'], parsed.models_dir / 'sampling_history.jsonl')
        return original
    train.module_data.Landsat8TrainDataLoader = loader
    train.Trainer = ProtocolTrainer
    budget_trainer.build_reports = lambda _: reports()
    original_tqdm = trainer_module.tqdm
    trainer_module.tqdm = lambda *a, **kw: original_tqdm(*a, **dict(kw, disable=True))
    train.main(parsed)


def reports():
    fields = ['job', 'status', 'best_epoch', 'best_step', 'val_loss', 'val_precision_forest',
              'val_recall_forest', 'val_f1_forest', 'val_iou_forest', 'val_mean_iou',
              'val_boundary_iou_forest', 'gap_f1_forest', 'total_steps', 'runtime_seconds']
    rows = []
    histories = {}
    for job, _, _ in JOBS:
        status_file = HERE / 'jobs' / job / 'status.json'
        row = {'job': job, 'status': read(status_file)['status'] if status_file.exists() else 'queued'}
        config = HERE / 'jobs' / job / 'config.json'
        if config.exists():
            folder = model_dir(job)
            if (folder / 'summary.json').exists():
                s = read(folder / 'summary.json')
                best = s.get('best') or {}
                row.update({k: best.get(k) for k in fields if k.startswith(('val_', 'gap_'))})
                row.update(best_epoch=best.get('budget_epoch'), best_step=best.get('total_optimizer_steps'),
                           total_steps=(s.get('last') or {}).get('total_optimizer_steps'), runtime_seconds=s.get('runtime_seconds'))
            if (folder / 'metrics.jsonl').exists():
                histories[job] = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines() if line]
        rows.append(row)
    with (HERE / 'comparison.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Final-protocol MS architecture queue', '',
             'Sequential training: UNet-MFF seed 42; UNet-SE seed 42; UNet-MFF-SE seeds 42, 123, 2024.', '',
             'Frozen recipe: LR 3e-4, W1 focal gamma 2 (weights 10 / 16.015226643744583), batch 32, dropout 0.6, gradient clip 0.5, FP32, dense stride 8, A1 paired flips. Frozen source split and normalization. Patience 10; maximum 60 epochs; checkpoint selected by minimum validation loss.', '',
             '| ' + ' | '.join(fields) + ' |', '| ' + ' | '.join('---' for _ in fields) + ' |']
    for row in rows:
        lines.append('| ' + ' | '.join('—' if row.get(k) is None else f'{row[k]:.6f}' if isinstance(row[k], float) else str(row[k]) for k in fields) + ' |')
    if histories:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, metric in zip(axes.flat, ['loss', 'f1_forest', 'iou_forest', 'mean_iou']):
            for job, history in histories.items():
                for phase, style in [('train', '--'), ('val', '-')]:
                    if all(f'{phase}_{metric}' in r for r in history):
                        ax.plot([r['total_optimizer_steps'] for r in history], [r[f'{phase}_{metric}'] for r in history], style, label=f'{job} {phase}')
            ax.set_title(metric)
            ax.set_xlabel('Optimizer steps')
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(HERE / 'convergence.png')
        plt.close(fig)
        lines += ['', '![Convergence curves](convergence.png)']
    (HERE / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def suite():
    prepare()
    for job, _, _ in JOBS:
        status_path = HERE / 'jobs' / job / 'status.json'
        if status_path.exists() and read(status_path)['status'] == 'completed':
            continue
        atomic_json(HERE / 'suite_status.json', {'status': 'running', 'active_job': job, 'pid': os.getpid()})
        atomic_json(status_path, {'status': 'running', 'started': time.time()})
        reports()
        with (HERE / 'jobs' / job / 'console.txt').open('a', encoding='utf-8') as output:
            worker = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--train', job], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
            atomic_json(status_path, {'status': 'running', 'worker_pid': worker.pid})
            code = worker.wait()
        atomic_json(status_path, {'status': 'completed' if code == 0 else 'failed', 'exit_code': code})
        reports()
        if code:
            atomic_json(HERE / 'suite_status.json', {'status': 'failed', 'active_job': job, 'exit_code': code})
            raise SystemExit(code)
    atomic_json(HERE / 'suite_status.json', {'status': 'completed', 'jobs': [j for j, _, _ in JOBS]})
    reports()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--train', choices=[j for j, _, _ in JOBS])
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.train:
        train_job(args.train)
    elif args.prepare_only:
        prepare()
    elif args.report_only:
        reports()
    else:
        suite()
