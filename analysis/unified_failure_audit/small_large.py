"""Descriptive comparison of saved small- and large-collection results."""
from .common import *


def comparison(out):
    if (out/'small_test_all_checkpoints.csv').exists():
        rows=csvread(out/'small_test_all_checkpoints.csv')
        block=['### Small-dataset results: all audit checkpoints','',
               '**Eval had leakage.** All checkpoints below are evaluated on the same 37 original small-test source tiles, using four nonoverlapping 128×128 crops per complete 256×256 tile (148 crops), fixed threshold 0.5, each checkpoint’s recorded preprocessing, and pooled valid-pixel metrics. Scores are percentages. F1 equals Dice.','',
               '| Checkpoint | Channels | Accuracy | Forest precision | Forest recall | Forest F1 / Dice | Forest IoU | Non-forest precision | Non-forest recall | Non-forest F1 / Dice | Non-forest IoU | mIoU |',
               '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in rows:
            keys=['accuracy','precision_forest','recall_forest','f1_forest','iou_forest','precision_nonforest','recall_nonforest','f1_nonforest','iou_nonforest','miou']
            block.append(f"| {r['model_id']} | {r['modality']} | "+' | '.join(f'{100*float(r[k]):.2f}' for k in keys)+' |')
        block+=['','[Metrics and checkpoint hashes](small_test_all_checkpoints.csv) · [Exact evaluation population](small_test_population.json).','']
        if (out/'small_test_stride8_all_checkpoints.csv').exists():
            block+=['### Small-dataset stride-8 results: all audit checkpoints','',
                    '**Eval had leakage.** Same 37 small-test sources and checkpoints. Original stride-8 grid: 256 crops per source, 9,472 crops total, starts 0 through 120 on each axis. Threshold 0.5; metrics pool overlapping crop pixels, without stitching. Pixels are counted repeatedly and the final eight rows/columns are outside this historical grid, so these scores need not match complete-tile evaluation. All values are percentages.','',
                    '| Checkpoint | Channels | Accuracy | Forest precision | Forest recall | Forest F1 / Dice | Forest IoU | Non-forest precision | Non-forest recall | Non-forest F1 / Dice | Non-forest IoU | mIoU |',
                    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
            for r in csvread(out/'small_test_stride8_all_checkpoints.csv'):
                block.append(f"| {r['model_id']} | {r['modality']} | "+' | '.join(f'{100*float(r[k]):.2f}' for k in keys)+' |')
            block+=['','[Stride-8 metrics and checkpoint hashes](small_test_stride8_all_checkpoints.csv) · [Exact protocol](small_test_stride8_protocol.json).','']
        return block
    small_root=ROOT/'Ablations/Sampling-Strategy'
    small=csvread(small_root/'architecture-ms-final/comparison.csv')
    protocol=csvread(small_root/'protocol-lr-weighting-p10/comparison.csv')
    vanilla=next(r for r in protocol if r['job']=='weighting-W1')
    small=[dict(vanilla,job='vanilla-s42')]+small
    large={r['model_id']:r for r in csvread(out/'global_metrics.csv')}
    mapping={'vanilla-s42':'vanilla-unet-ms-s42','se-s42':'unet-se-ms-s42',
             'mffse-s42':'unet-mff-se-ms-s42','mffse-s123':'unet-mff-se-ms-s123',
             'mffse-s2024':'unet-mff-se-ms-s2024'}
    rows=[]
    block=['### Smaller versus larger dataset: saved architecture results','',
           '**Earlier cross-collection eval had leakage.** These saved scores are descriptive; they are not a controlled estimate of the effect of dataset size.','',
           'Small collection: 369 source tiles (295 train / 37 validation / 37 test). Larger collection: 1,162 source tiles (929 / 116 / 117). The table compares minimum-validation-loss checkpoints on each collection’s own validation set. Small runs used dense stride-8 crop evaluation and training; the larger runs used Random-16 training and four nonoverlapping evaluation crops per source. All rows are 18-channel MS. Different validation populations and sampling prevent attributing the score change to dataset size alone.','',
           '| Architecture / seed | Collection | Forest precision | Forest recall | Forest F1 | Forest IoU | mIoU |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for s in small:
        job=s['job']
        for collection,r in [('Small',s),('Larger',large.get(mapping.get(job,'')))]:
            if r is None:
                block.append(f'| {job} | Larger | not run | — | — | — | — |')
                continue
            keys=['precision_forest','recall_forest','f1_forest','iou_forest','miou']
            values=[float(r[('val_mean_iou' if k=='miou' else 'val_'+k) if collection=='Small' else k]) for k in keys]
            rows.append(dict(architecture_seed=job,collection=collection,**dict(zip(keys,values))))
            block.append(f'| {job} | {collection} | '+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    table(out/'small_large_architecture_comparison.csv',rows)
    block+=['',
        '**Observed pattern:** the larger-collection runs have higher Forest recall, F1 and IoU for every available matched architecture/seed above. For seed 42, Vanilla Forest IoU increases from about 40.75% to 54.67%; SE from 40.50% to 54.32%; MFF+SE from 33.97% to 54.29%. However, MFF+SE still does not outperform Vanilla on the larger validation set. More training coverage is consistent with the improvement, but this comparison does not isolate its causal contribution.','',
        'Small-trained MFF-only is included for completeness; there is no matching stock MFF-only larger run in this comparison. Exploratory full-width MFF variants are not substituted.','',
        'Sources: [small architecture CSV](../../../Ablations/Sampling-Strategy/architecture-ms-final/comparison.csv), [small Vanilla W1 CSV](../../../Ablations/Sampling-Strategy/protocol-lr-weighting-p10/comparison.csv), [larger validation metrics](global_metrics.csv), [comparison CSV](small_large_architecture_comparison.csv).','',
        '#### Saved test comparison on the 117-source evaluation','',
        '| Training collection / Vanilla seed 42 | Accuracy | Forest precision | Forest recall | Forest F1 | Forest IoU | mIoU |',
        '| --- | --- | --- | --- | --- | --- | --- |',
        '| Small, W1 | 77.41% | 58.09% | 79.65% | 67.18% | 50.58% | 60.60% |']
    test=next(r for r in csvread(EXP/'final-test/experiment_B_final_test_results.csv') if r['run_id']=='vanilla-unet-ms-s42')
    block.append('| Larger, W1 | '+' | '.join(f'{100*float(test[k]):.2f}%' for k in ['accuracy','precision_forest','recall_forest','f1_forest','iou_forest','miou'])+' |')
    block+=['',
        'Both saved evaluations use 468 nonoverlapping 128×128 crops covering 117 complete 256×256 sources (5,633,002 valid pixels). Earlier cross-collection eval had leakage, so treat this as descriptive rather than an independent generalization claim. No checkpoints or hyperparameters were selected using these test scores, and no new test inference was run for this addition.','',
        'Sources: [small-trained saved test results, 117-tiles-nonoverlap](../../../Ablations/Sampling-Strategy/protocol-lr-weighting-p10/TEST_RESULTS.md#117-tiles-nonoverlap), [larger-trained saved test CSV](../../../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/final-test/experiment_B_final_test_results.csv).','']
    return block
