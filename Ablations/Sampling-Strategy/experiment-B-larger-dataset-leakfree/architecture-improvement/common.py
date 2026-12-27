from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[2]
sys.path[:0] = [str(HERE), str(EXP), str(EXP.parent), str(EXP.parent / 'experiment-A-early-step'), str(EXP / 'diagnostics'), str(ROOT)]

import numpy as np
import torch
from early_step_trainer import atomic_json, focal_parts, per_class_metrics
from utils.training_protocol import load_manifest, load_normalization, sha256_file


from Docs.document_paths import source_path

def read_json(path):
    return json.loads(source_path(Path(path)).read_text(encoding='utf-8-sig'))


def rows(path):
    return list(csv.DictReader(Path(path).open(encoding='utf-8-sig', newline='')))


def write_rows(path, data):
    if not data:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), extrasaction='ignore')
        w.writeheader(); w.writerows(data)


def region(name):
    return re.sub(r'_\d{4}_.*$', '', Path(name).name)


def baseline_config(arch='UNet', seed=42):
    label = {'UNet':'vanilla-unet-ms', 'UNetSE':'unet-se-ms', 'UNetMFFSE':'unet-mff-se-ms'}[arch]
    return read_json(EXP / 'jobs' / f'{label}-s{seed}' / 'config.json')


def protocol():
    cfg = baseline_config()
    a = cfg['train_data_loader']['args']
    manifest = load_manifest(a['split_manifest'], a['split_manifest_sha256'], a['data_dir'], 128)
    norm = load_normalization(a['normalization_path'], a['normalization_sha256'], a['split_manifest_sha256'], a['bands'])
    return cfg, manifest, norm


def fix_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def fmt(x, digits=4):
    try:
        return f'{float(x):.{digits}f}'
    except (ValueError, TypeError):
        return str(x)


def render_report():
    base = HERE / 'report_intro.md'
    if not source_path(base).exists():
        base.write_text((source_path(HERE / 'REPORT.md')).read_text(encoding='utf-8'), encoding='utf-8')
    text = source_path(base).read_text(encoding='utf-8').split('## Decision rules')[0]
    state = read_json(HERE / 'suite_status.json') if (source_path(HERE / 'suite_status.json')).exists() else {'status':'preparing'}
    # Keep the protocol/decision rules verbatim; only the status line changes.
    text = source_path(base).read_text(encoding='utf-8')
    text = re.sub(r'^Status:.*$', 'Status: ' + state['status'] + '. Current stage: ' + state.get('stage', 'preparing') + '.', text, count=1, flags=re.M)
    for name in ('audit.md', 'tiny_fit.md', 'pr_analysis.md', 'iterations.md'):
        p = HERE / name
        if source_path(p).exists():
            text += '\n\n' + source_path(p).read_text(encoding='utf-8')
    trial_path = HERE / 'trial_results.csv'
    if source_path(trial_path).exists():
        data = rows(trial_path)
        text += '\n\n## Full-training iteration results\n\nAll checkpoints below use minimum validation focal loss. Architecture success is assessed at threshold 0.50.\n\n'
        text += '| Trial | Seed | Best epoch | Stopped epoch | Val loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU | IoU delta vs paired Vanilla | Runtime min |\n'
        text += '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
        for r in data:
            text += '| ' + r['trial'] + ' | ' + str(r['seed']) + ' | ' + ' | '.join(fmt(r.get(k)) for k in ('best_epoch','stopped_epoch','val_loss','precision_forest','recall_forest','f1_forest','iou_forest','mean_iou','iou_delta','runtime_minutes')) + ' |\n'
    for name in ('comparison.md', 'conclusion.md'):
        p = HERE / name
        if source_path(p).exists():
            text += '\n\n' + source_path(p).read_text(encoding='utf-8')
    (HERE / 'REPORT.md').write_text(text.rstrip()+'\n', encoding='utf-8')


def state(status, stage, **extra):
    from datetime import datetime, timezone
    atomic_json(HERE / 'suite_status.json', dict(status=status, stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **extra))
    render_report()
