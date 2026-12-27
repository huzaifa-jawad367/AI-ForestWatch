"""User-requested held-out reporting; never consumed by the training selector."""
import gc
from common import *
from models import build_model
import run_diagnostics as d
import model.model as architectures


def main():
    torch.set_num_threads(2)
    d.DEVICE = torch.device('cpu')
    output = HERE / 'test-report'
    output.mkdir(exist_ok=True)
    d.HERE = output
    architectures.ResearchUNet = build_model
    original_config = d.config
    baseline = next(j for j in d.jobs() if j['architecture'] == 'UNet' and int(j['seed']) == 42)
    candidates = [(baseline, original_config(baseline), d.model_dir(baseline) / 'checkpoints/best_val_loss.pth')]
    # Snapshot completed trials only. No test score feeds back into suite.py.
    for result in rows(HERE / 'trial_results.csv'):
        name = f"{result['trial']}-s{result['seed']}"
        job = dict(run_id=name, architecture='ResearchUNet', seed=int(result['seed']))
        candidates.append((job, read_json(HERE / 'runs' / name / 'config.json'), Path(result['checkpoint_path'])))
    configs = {j['run_id']: cfg for j, cfg, _ in candidates}
    d.config = lambda job: configs.get(job['run_id']) or original_config(job)
    loader = d.loader('test')
    assert len(loader.dataset.data_list) == 117 and len(loader.dataset) == 468
    results = []
    for job, cfg, checkpoint in candidates:
        cached = output / (job['run_id'] + '.json')
        if cached.exists():
            result = read_json(cached)
            assert result['checkpoint_sha256'] == d.sha256_file(checkpoint)
        else:
            result = d.evaluate(job, checkpoint, loader, 'test', 'best_val_loss')
            atomic_json(cached, result)
        results.append(result)
        write_rows(output / 'metrics.csv', results)
        lines = ['# Frozen test comparison', '',
                 'User-requested reporting only. These results must not guide further model, augmentation, threshold, or checkpoint selection.', '',
                 '117 frozen test source tiles; 468 non-overlapping 128×128 crops covering complete tiles. Frozen training normalization; unknown labels excluded; threshold 0.5; minimum-validation-loss checkpoints. CPU FP32 evaluation.', '',
                 '| Model | Seed | Accuracy (%) | Forest precision | Forest recall | Forest F1 | Forest IoU | mIoU |',
                 '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in results:
            lines.append(f"| {r['run_id']} | {r['seed']} | {100*r['accuracy']:.2f} | {r['precision_forest']:.4f} | {r['recall_forest']:.4f} | {r['f1_forest']:.4f} | {r['iou_forest']:.4f} | {r['miou']:.4f} |")
        (output / 'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        gc.collect()
    atomic_json(output / 'status.json', dict(status='completed', models=len(results), test_used_for_selection=False))


if __name__ == '__main__':
    main()
