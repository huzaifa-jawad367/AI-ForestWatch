"""Fixed-checkpoint test reporting; no fitting or test-based selection."""
import gc
import json
import sys
from pathlib import Path

import torch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tune as t
sys.path.insert(0, str(t.EXP / 'diagnostics'))
import run_diagnostics as d
from utils.training_protocol import sha256_file, load_checkpoint

OUT = HERE / 'test-comparison'


def report(results):
    columns = [('accuracy', 'Accuracy'), ('precision_forest', 'Forest P'),
        ('recall_forest', 'Forest R'), ('f1_forest', 'Forest F1/Dice'),
        ('iou_forest', 'Forest IoU'), ('precision_nonforest', 'Nonforest P'),
        ('recall_nonforest', 'Nonforest R'), ('f1_nonforest', 'Nonforest F1/Dice'),
        ('iou_nonforest', 'Nonforest IoU'), ('miou', 'mIoU')]
    lines = ['# SegFormer optimization: frozen test comparison', '',
        'All scores below are **test** scores. Each checkpoint was selected by minimum common W1 validation focal loss, never by test performance. Threshold is fixed at 0.5. No retraining or threshold optimization is performed.', '',
        'Frozen larger leak-free split: `Data/AI_ForestWatch/Forest-Dataset/temp_split_seed42_leakfree`. Evaluation covers all 117 test source tiles once, using four nonoverlapping 128×128 crops per 256×256 tile (468 crops). Unknown labels are excluded. Each model uses its recorded channel selection and normalization; the ImageNet candidate uses ImageNet normalization. Percentages are pooled over valid pixels; F1 and Dice coincide.', '',
        'The RGB reference reached 60 epochs. Other screened configurations reached 20 epochs. The queue stopped after the reference continuation at a scheduler consistency assertion; the planned MS continuation has not run. Training budgets are therefore labelled explicitly. Test results are descriptive and do not choose the tuning winner.', '',
        '| Configuration | Channels | Trained epochs | Selected epoch | ' + ' | '.join(v for _, v in columns) + ' | Test W1 focal |',
        '| --- | --- | --- | --- | ' + ' | '.join(['---'] * len(columns)) + ' | --- |']
    for r in sorted(results, key=lambda r: r['run_id']):
        lines.append('| ' + ' | '.join([r['run_id'], r['modality'], f"{r['trained_epochs']:g}",
            f"{float(r['epoch']):g}"] + [f'{100*r[k]:.2f}' for k, _ in columns] + [f"{r['loss']:.6f}"]) + ' |')
    lines += ['', '[Full metrics, checkpoint hashes and counts](test_metrics.csv) · [Locked evaluation inputs](evaluation_plan.json)', '']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    t.csvwrite(OUT / 'test_metrics.csv', results)


def main():
    OUT.mkdir(exist_ok=True)
    jobs = []
    for path in sorted((HERE / 'jobs').glob('*/models/*/CustomSegformer/*/checkpoints/best_val_loss.pth')):
        job = path.relative_to(HERE / 'jobs').parts[0]
        cfg = t.p.read(HERE / 'jobs' / job / 'config.json')
        history = t.history(job)
        if not history or float(history[-1]['budget_epoch']) < 20:
            continue
        jobs.append(dict(job=job, checkpoint=str(path), checkpoint_sha256=sha256_file(path),
            config_sha256=sha256_file(HERE / 'jobs' / job / 'config.json'),
            trained_epochs=float(history[-1]['budget_epoch']),
            split_manifest_sha256=cfg['train_data_loader']['args']['split_manifest_sha256']))
    plan = dict(split='test', threshold=0.5, selection='minimum validation common W1 focal loss',
        sampling='four nonoverlapping quadrants per source', test_used_for_selection=False, jobs=jobs)
    plan_path = OUT / 'evaluation_plan.json'
    if plan_path.exists():
        assert t.p.read(plan_path) == plan, 'Evaluation inputs changed'
    else:
        t.write(plan_path, plan)
    results = []
    for item in jobs:
        job = item['job']
        cache = OUT / f'{job}.json'
        if cache.exists():
            r = t.p.read(cache)
            assert r['checkpoint_sha256'] == item['checkpoint_sha256'] and r['config_sha256'] == item['config_sha256']
        else:
            cfg = t.p.read(HERE / 'jobs' / job / 'config.json')
            spec = cfg['segformer_tuning']['spec']
            d.config = lambda _, cfg=cfg: cfg
            data = d.loader('test')
            if spec['input_norm'] == 'imagenet':
                data.dataset.normalization = (np.array([.485,.456,.406], dtype=np.float32),
                    np.array([.229,.224,.225], dtype=np.float32))
            assert len(data.dataset.data_list) == 117 and len(data.dataset) == 468
            def load_model(_, path, legacy=False):
                checkpoint = load_checkpoint(path, map_location='cpu')
                assert checkpoint['selection_metric'] == 'best_val_loss'
                assert checkpoint['selection_threshold'] == .5
                model = t.build(spec)
                model.load_state_dict(checkpoint['state_dict'], strict=True)
                return model.to(d.DEVICE).eval(), checkpoint
            d.load_model = load_model
            d.HERE = OUT
            r = d.evaluate(dict(run_id=job, architecture='CustomSegformer', seed=42),
                Path(item['checkpoint']), data, 'test', 'best_val_loss')
            r.update(modality=spec['modality'], trained_epochs=item['trained_epochs'],
                config_sha256=item['config_sha256'], split_manifest_sha256=item['split_manifest_sha256'],
                test_used_for_selection=False)
            t.write(cache, r)
            del data
            gc.collect()
        results.append(r)
        assert len({v['valid_pixels'] for v in results}) == 1
        report(results)
        t.write(OUT / 'status.json', dict(stage='evaluating', completed=len(results), total=len(jobs), active_job=job))
    t.write(OUT / 'status.json', dict(stage='completed', completed=len(results), total=len(jobs)))


if __name__ == '__main__':
    main()
