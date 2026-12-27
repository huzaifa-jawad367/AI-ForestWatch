"""Build the evidence-based overview, original-run reconstruction and figure atlas."""
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
DOCS=ROOT/'Docs'

def main():
    manifest=json.loads((DOCS/'document_manifest.json').read_text(encoding='utf-8'))
    entries=manifest['documents']
    original=ROOT/'saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42_complete_2/training_log.txt'
    text=original.read_text(encoding='utf-8-sig')
    epochs=[]
    for match in re.finditer(r'^Epoch (\d+) Summary\n(.*?)(?=^Epoch \d+ Summary|\Z)',text,re.M|re.S):
        row={'epoch':int(match[1])}
        for key,value in re.findall(r'^\s+([a-zA-Z0-9_]+)\s*:\s*([-+0-9.eE]+)\s*$',match[2],re.M):
            try:row[key]=float(value)
            except ValueError:pass
        if 'val_loss' in row:epochs.append(row)
    assert len(epochs)==60
    data=DOCS/'assets/initial-memorization';data.mkdir(parents=True,exist_ok=True)
    keys=['epoch','loss','val_loss','f1_forest','val_f1_forest','iou_forest','val_iou_forest','accuracy','val_accuracy']
    with (data/'original_run_metrics.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,keys,extrasaction='ignore');writer.writeheader();writer.writerows(epochs)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13.5,3.8))
    for ax,(a,b,title) in zip(axes,[('loss','val_loss','Focal loss'),('f1_forest','val_f1_forest','Forest F1'),('iou_forest','val_iou_forest','Forest IoU')]):
        ax.plot([v['epoch'] for v in epochs],[v[a] for v in epochs],label='Train: online crops')
        ax.plot([v['epoch'] for v in epochs],[v[b] for v in epochs],label='Validation: historical sampling')
        ax.set(xlabel='Logged epoch (2,360 updates)',ylabel=title);ax.grid(alpha=.25)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(data/'original_run_curves.png',dpi=160);plt.close(fig)
    best=min(epochs,key=lambda v:v['val_loss'])
    overview=['# 1. Experiment history and current assessment','',
        '**Documentation consolidated: 2026-10-28.** Start here, then read the numbered chapters in order. This collection begins with the original small-dataset memorization problem and follows the decisions through sampling, protocol selection, the larger split, architecture diagnostics, the pipeline audit and SegFormer tuning.','',
        '## Where we stand','',
        '- The original 60-epoch small-data run showed improving training metrics while validation loss worsened. One dense epoch already represented 2,360 updates and 75,520 overlapping crop exposures; “epoch 1” was not one view of each source.',
        '- Reducing crop density did not remove the late train–validation gap. Random-16 was a useful sampling choice, not a demonstrated cure for memorization.',
        '- Moderate Forest weighting improved recall on the small validation set, with a precision and nonforest-recall cost. Lower LRs did not win that protocol search.',
        '- On the larger frozen split, useful checkpoints occurred much later than epoch 1. Vanilla remained competitive with SE/MFF+SE. These experiments do not establish that the dataset or any architecture has reached an irreducible ceiling.',
        '- The pipeline audit found comparison confounds and a weak deepest MFF output route, but no demonstrated loss/label/gradient bug explaining the plateau. Later paired training showed that MFF+SE reached useful IoU sooner without attaining a higher observed peak, and deep encoder information still mattered through other routes.',
        '- SegFormer tuning produced modest differences. Across 13 minimum-validation-loss checkpoints, the highest measured test accuracy was 81.09% for MS RGB-preserving initialization. Its Forest recall was lower than the MS reference. This is not the maximum test accuracy over all epochs.',
        '- Maximum-validation-accuracy epoch weights were not retained for any of the 13 SegFormer trials. Their test scores remain unknown. The MS 60-epoch confirmation and the paired SE-only/MFF-only controls remain incomplete.','',
        '## Read results with the correct scope','',
        '| Distinction | What this archive means |','| --- | --- |',
        '| Validation versus test | Checkpoints and tuning decisions use the documented validation policy. Subsequent test tables are descriptive. Test accuracy is never substituted for validation accuracy. |',
        '| Historical small collection versus larger split | Small-test evaluation of larger-trained models **had leakage**. Corrected membership is 7 large-train, 13 large-validation and 17 large-test sources. Earlier 28/5/4 counts are superseded. Model69 training exposure is unknown. |',
        '| Dense stride 8 versus complete-tile evaluation | Historical dense origins end at 120 and repeatedly count central pixels. Complete coverage uses four quadrants at origins 0/128, counting every source pixel once. Their metrics must not be mixed. |',
        '| Epoch definitions | Small dense reference: 2,360 updates/epoch; random sampling cycles were shorter. Larger-data reporting interval: 465 updates; a Random-16 sampling cycle is 464.5 batches and streams across full batches. Compare updates/exposures as well as epochs. |',
        '| Train metrics | Online augmented/dropout minibatch metrics differ from evaluation-mode unique-source train metrics. Only the latter supports a direct comparison under matched inference conditions. |',
        '| Protocol stages | The first frozen small-data recipe used dense stride 8. Experiment A/B and later paired work used Random-16. SegFormer additionally used its own pretrained-encoder optimizer/schedule. There was no single unchanged recipe across the whole history. |',
        '| Negative experiments | A negative tested intervention narrows that hypothesis. It does not prove incorrect annotations, unused network depth, or an irreducible generalization ceiling. |',
        '| Old plans and live wording | The original reports are preserved. The conclusion at the top of each chapter supplies retrospective status; a planned matrix is not a completed matrix. |','',
        '## Chronological investigation and decision chain','',
        '| Period / chapters | Question and observation | Decision that followed |','| --- | --- | --- |',
        '| Oct 3–7 · [2–7](2-original-small-dataset-memorization.md) | Dense crops memorized quickly; Random-16 improved its selected validation score modestly but gaps persisted. | Test LR/weighting and disambiguate epoch/update budgets. |',
        '| Oct 8–9 · [8–11](8-learning-rate-and-weighting-protocol.md) | Lower LR reduced Forest recall; W1 improved recall/F1 at a precision cost. | Freeze LR 3e-4/W1 for the first UNet-family matrix. |',
        '| Oct 11–12 · [12–16](12-small-dataset-architecture-protocol.md) | Added blocks did not consistently improve the small-data results. | Audit PR behavior, TensorBoard and checkpoint selection. |',
        '| Oct 12 · [17–18](17-experiment-a-early-step-validation.md) | Loss optima could occur before one dense budget epoch; IoU optima differed. | Measure early steps explicitly and evaluate the larger requested split. |',
        '| Oct 12 · [19–20](19-superseded-experiment-b-preflight.md) | Initial larger-data jobs used the wrong split directory. | Exclude those runs and restart on the specified leak-free manifest. |',
        '| Oct 12–17 · [21–25](21-leakfree-experiment-b-preflight.md) | Larger runs improved past epoch 1; stock blocks remained close to or below Vanilla. Saved validation scores reproduced. | Inspect shared failures and test one dropout intervention. |',
        '| Oct 17–18 · [26–34](26-mff-se-investigation-plan.md) | Tiny fitting worked; provenance remained unresolved; architecture/augmentation pilots did not deliver a qualifying replicated gain. | Reproduce RGB/MS and audit shared cross-model errors. |',
        '| Oct 18 · [35–36](35-rgb-ms-and-segformer-b3-results.md) | Partial RGB/MS/SegFormer matrix yielded no clear broad improvement. | Pause training and conduct the unified audit. |',
        '| Oct 18–20 · [37–43](37-unified-audit-checkpoint-inventory.md) | Aligned-pixel reproduction, leakage counts, design confounds and deep-route sensitivity were measured. | Use canonical shared weights, identical inputs, full-width skips, matched SE and full 60-epoch runs. |',
        '| Oct 20–21 · [44–47](44-paired-depth-60-epoch-protocol.md) | MFF+SE reached useful IoU earlier; Vanilla had a higher observed peak; full training retained the same loss-selected epochs as patience-10 replay. | Separate MFF/SE effects; controls were paused when priority shifted to SegFormer. |',
        '| Oct 21–25 · [48–52](48-segformer-optimization-plan.md) | Thirteen screens completed, RGB reference reached 60, then a scheduler check stopped the queue. Descriptive tests showed only modest changes. | Preserve actual budgets and record the missing maximum-validation-accuracy checkpoints. |','',
        'Dates follow experiment periods and recorded decision logs, not file modification times. Reports that accumulated later sections remain beside their original experiment; supplemental notes follow their parent study. The unified-audit folder name uses a UTC timestamp. The ordering is the investigation sequence, not an assertion of exact local start times.','',
        '## Full chapter index','',
        '| # | Period | Document |','| --- | --- | --- |',
        '| 2 | Oct 3 | [Original small-dataset memorization](2-original-small-dataset-memorization.md) |']
    for e in entries:overview.append(f"| {e['index']} | {e['date']} | [{e['title']}]({Path(e['destination']).name}) |")
    overview+=['| 53 | Figure appendix | [Complete saved-figure atlas](53-experiment-figure-atlas.md) |','',
        '## Preservation and reproducibility','',
        'All 50 Markdown reports/notes from the two requested experiment trees were moved here. Their original text is retained under `assets/report-sources/` with SHA-256 hashes in [document_manifest.json](document_manifest.json). Figures are copied under `assets/` with original directory structure; original run outputs, checkpoints, CSVs, configs, image galleries and provenance snapshots remain at their experiment paths and are linked from the chapters. No training or test inference was launched for this documentation task.','',
        'The two pre-existing technical reference notes in `Docs/` are outside the moved experiment collection and remain available: [data flow](data_flow_analysis.md) and [SegFormer patch-size notes](segformer_128x128_analysis.md). They are background notes, not experimental evidence.','',
        'To republish reports recreated by future generators, run `python Docs/tools/organize_experiment_reports.py --refresh`, then `python Docs/tools/build_reading_guide.py` and `python Docs/tools/validate_experiment_docs.py`. Historical generator reads can fall back to the preserved source texts. Republish only after an experiment deliberately updates its native report; do not infer that the consolidated archive is a live training dashboard.','']
    if (DOCS/'54-eight-model-latest-retraining-plan.md').exists():
        overview+=['## Subsequent experiment — 2026-11-07','',
            'A new eight-model seed-42 RGB/MS retraining queue follows the latest supported architecture/optimizer recipes. This is new work after the historical consolidation above; its results are not part of the older oracle scores.', '',
            '- [54. Eight-model latest-protocol retraining plan](54-eight-model-latest-retraining-plan.md)',
            '- [55. Eight-model latest-protocol live results](55-eight-model-latest-retraining-results.md)','']
        if (DOCS/'56-eight-model-oracle-and-regional-analysis.md').exists():
            overview+=['- [56. Eight-model validation/test oracle and regional analysis](56-eight-model-oracle-and-regional-analysis.md)','']
    (DOCS/'1-experiment-history-and-current-assessment.md').write_text('\n'.join(overview),encoding='utf-8')
    initial=['# 2. Original small-dataset memorization problem','',
        '[Chronology](1-experiment-history-and-current-assessment.md) · [Next: sampling protocol](3-sampling-ablation-protocol.md)','',
        '**Experiment:** original Vanilla UNet-MS seed 42, 60 epochs, log dated 2026-10-03. **Reconstructed from saved evidence on:** 2026-10-28.','',
        '## Question','',
        'Why did training improve rapidly while validation failed to improve? The first hypotheses were extreme crop overlap, unweighted focal loss, and a possible early optimization optimum. This chapter reconstructs the original run rather than treating later ablations as its results.','',
        '## Protocol and evidence','',
        'The saved run used 18-channel inputs, 128×128 crops, batch size 32, Vanilla UNet with dropout 0.6, AdamW LR 3e-4, gradient clipping 0.5, FP32, A1 paired flips, masked unknown labels, frozen preprocessing and 60 epochs. Historical dense stride-8 sampling produced 256 crops per source; 295 training sources yielded 75,520 crop exposures and 2,360 optimizer updates per epoch.','',
        'Source log: [training_log.txt](../'+original.relative_to(ROOT).as_posix()+'). Derived full 60-epoch values: [CSV](assets/initial-memorization/original_run_metrics.csv). Values are the original logged fractions; train metrics are online crop summaries with training regularization and validation uses the original overlapping crop evaluation.','',
        f"Minimum logged validation loss was **{best['val_loss']:.6f} at epoch {best['epoch']}**. That is a loss criterion, not a claim that accuracy, Forest IoU or test performance also peaked there.",'',
        '![Original 60-epoch train and validation curves](assets/initial-memorization/original_run_curves.png)','',
        '## Selected points on the original trajectory','',
        '| Epoch | Updates | Train loss | Val loss | Train Forest F1 | Val Forest F1 | Train Forest IoU | Val Forest IoU | Train accuracy | Val accuracy |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in epochs:
        if r['epoch'] in [1,2,3,5,10,20,30,40,50,60]:
            initial.append('| '+' | '.join([str(r['epoch']),str(r['epoch']*2360)]+[f'{r[k]:.6f}' for k in keys[1:]])+' |')
    initial+=['','## Conclusion at this stage','',
        'The diverging curves support a generalization problem under this protocol. Dense overlap creates many highly correlated views, so a nominal epoch can contain substantial optimization. It does not follow that the model learned all useful structure during epoch 1 or that later learning was impossible.','',
        'We therefore first changed training crop sampling while matching optimizer-update/crop-exposure budgets. Next came LR and class weighting, early-step checkpoint diagnostics and the larger dataset. Later experiments revised the simple epoch-1 narrative: larger-data and paired full-training runs had useful checkpoints much later.','',
        'This original split is distinct from the later cross-collection tests. The unified membership audit found leakage when larger-trained models were evaluated on the old small collection; it does not, by itself, demonstrate train/validation source overlap within this original small split.','']
    (DOCS/'2-original-small-dataset-memorization.md').write_text('\n'.join(initial),encoding='utf-8')
    atlas=['# 53. Complete saved-figure atlas','',
        '[Chronology and experiment conclusions](1-experiment-history-and-current-assessment.md)','',
        'All saved raster/vector figures from the two requested experiment trees are preserved below, including qualitative source panels and the unified manual-review gallery. Original report chapters embed their primary figures. This appendix includes supplementary images that were never linked from an original README. A visual error is defined against the supplied mask and does not independently establish annotation correctness.','',
        '## Reconstructed original training curve','',
        '![Original small-dataset trajectory](assets/initial-memorization/original_run_curves.png)']
    group=None
    for r in manifest['figures']:
        source=Path(r['source'])
        current=source.parent.as_posix()
        if current!=group:
            atlas+=['',f'## {current}',''];group=current
        target=Path(r['destination']).relative_to('Docs').as_posix()
        atlas+=['',f'### {source.name}','',f'![{source.stem}]({target})','']
    (DOCS/'53-experiment-figure-atlas.md').write_text('\n'.join(atlas),encoding='utf-8')
    print(f'Built reading guide, original {len(epochs)}-epoch reconstruction and {len(manifest["figures"])}-figure atlas.')

if __name__=='__main__':main()
