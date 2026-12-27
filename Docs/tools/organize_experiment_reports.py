"""Publish the chronological experiment archive; retain source text and hashes.

Run from the repository root. Existing published documents are never removed.
Later report generators may recreate native Markdown; --refresh republishes it.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'Docs'
SAMPLING = 'Ablations/Sampling-Strategy/'
LARGE = SAMPLING + 'experiment-B-larger-dataset-leakfree/'
AUDIT = 'analysis/unified_failure_audit/20261018T204448Z/'

# Order follows the investigation, not the last time a live report was rewritten.
# Supplementary notes stay beside their experiment; ranges are documented in 1.
ENTRIES = [
 (SAMPLING+'README.md','sampling-ablation-protocol','Sampling ablation protocol','2026-10-04','sampling'),
 (SAMPLING+'SUMMARY.md','initial-sampling-run','Initial interrupted sampling run','2026-10-04','sampling'),
 (SAMPLING+'max-sampling-p50/SUMMARY.md','random-crop-sampling-results','Random-32, Random-16 and Random-8 results','2026-10-04–06','sampling'),
 (SAMPLING+'baseline-p20/SUMMARY.md','dense-baseline-patience-20','Dense baseline with patience 20','2026-10-06–07','sampling'),
 (SAMPLING+'max-sampling-p50/test-comparison/RESULTS.md','sampling-test-and-model69-comparison','Sampling test protocols and Model69 comparison','2026-10-06–07','sampling-test'),
 (SAMPLING+'protocol-lr-weighting-p10/README.md','learning-rate-and-weighting-protocol','Learning-rate and class-weighting protocol','2026-10-08','weighting'),
 (SAMPLING+'protocol-lr-weighting-p10/SUMMARY.md','learning-rate-and-weighting-results','Learning-rate and class-weighting results','2026-10-08–09','weighting'),
 (SAMPLING+'protocol-lr-weighting-p10/FINAL_PROTOCOL.md','first-frozen-unet-recipe','First frozen UNet-family recipe','2026-10-09','weighting'),
 (SAMPLING+'protocol-lr-weighting-p10/TEST_RESULTS.md','learning-rate-and-weighting-test-results','Protocol ablation descriptive test results','2026-10-09','sampling-test'),
 (SAMPLING+'architecture-ms-final/README.md','small-dataset-architecture-protocol','Small-dataset MS architecture protocol','2026-10-11','small-architecture'),
 (SAMPLING+'architecture-ms-final/SUMMARY.md','small-dataset-architecture-results','Small-dataset MS architecture results','2026-10-11–12','small-architecture'),
 (SAMPLING+'architecture-ms-final/ARCHITECTURE_COMPARISON.md','small-dataset-architecture-comparison-snapshot','Small-dataset architecture comparison snapshot','2026-10-11','small-architecture'),
 (SAMPLING+'architecture-diagnostics-first5/README.md','first-five-diagnostics-protocol','First-five architecture diagnostics protocol','2026-10-12','small-diagnostics'),
 (SAMPLING+'architecture-diagnostics-first5/results/architecture_diagnostics.md','first-five-diagnostics-and-pr-curves','First-five diagnostics and precision–recall curves','2026-10-12','small-diagnostics'),
 (SAMPLING+'experiment-A-early-step/experiment_A_summary.md','experiment-a-early-step-validation','Experiment A: early-step validation','2026-10-12','early-step'),
 (SAMPLING+'experiment-A-early-step/held-out-test/test_report.md','experiment-a-test-results','Experiment A: descriptive held-out test results','2026-10-12','early-step'),
 (SAMPLING+'experiment-B-larger-dataset/experiment_B_preflight.md','superseded-experiment-b-preflight','Superseded Experiment B preflight','2026-10-12','superseded'),
 (SAMPLING+'experiment-B-larger-dataset/SUPERSEDED.md','superseded-experiment-b-wrong-split','Experiment B wrong-split run exclusion','2026-10-12','superseded'),
 (LARGE+'experiment_B_preflight.md','leakfree-experiment-b-preflight','Larger leak-free Experiment B preflight','2026-10-12','large'),
 (LARGE+'experiment_B_summary.md','leakfree-experiment-b-results','Larger leak-free Experiment B results','2026-10-12–17','large'),
 (LARGE+'diagnostics/REPORT.md','large-dataset-architecture-diagnostics','Larger-dataset architecture diagnostics','2026-10-17','large-diagnostics'),
 (LARGE+'diagnostics/inspection_notes.md','shared-error-inspection-notes','Shared-error inspection and checkpoint reproduction','2026-10-17','large-diagnostics'),
 (LARGE+'diagnostics/followup_report.md','dropout-followup-results','Targeted dropout 0.6 versus 0.2 follow-up','2026-10-17','large-diagnostics'),
 (LARGE+'architecture-improvement/report_intro.md','mff-se-investigation-plan','MFF+SE improvement investigation plan','2026-10-17','improvement'),
 (LARGE+'architecture-improvement/audit.md','regional-imagery-and-mask-audit','Karak, Hangu and Kohistan imagery/mask audit','2026-10-17','provenance'),
 (LARGE+'architecture-improvement/audit_provenance.md','regional-source-provenance-followup','Regional source-provenance follow-up','2026-10-17','provenance'),
 (LARGE+'architecture-improvement/tiny_fit.md','tiny-data-fitting-diagnostic','Tiny-data fitting diagnostic','2026-10-17','tiny-fit'),
 (LARGE+'architecture-improvement/pr_analysis.md','large-dataset-validation-pr-analysis','Larger-dataset validation precision–recall analysis','2026-10-17','improvement'),
 (LARGE+'architecture-improvement/iterations.md','mff-se-iteration-decision-log','MFF+SE iteration decision log','2026-10-17–18','improvement'),
 (LARGE+'architecture-improvement/test-report/RESULTS.md','mff-se-descriptive-test-comparison','MFF+SE investigation descriptive test comparison','2026-10-18','improvement-test'),
 (LARGE+'architecture-improvement/conclusion.md','mff-se-investigation-conclusion','MFF+SE investigation conclusion','2026-10-18','improvement'),
 (LARGE+'architecture-improvement/REPORT.md','mff-se-complete-investigation','Complete MFF+SE improvement investigation','2026-10-17–18','improvement'),
 (LARGE+'rgb-segformer/REPORT.md','rgb-ms-and-segformer-b3-results','RGB/MS UNet-family and SegFormer B3 results','2026-10-18','rgb'),
 (LARGE+'rgb-segformer/DIAGNOSTICS.md','rgb-ms-shared-error-diagnostics','RGB/MS shared errors and PR diagnostics','2026-10-18','rgb'),
 (AUDIT+'INVENTORY.md','unified-audit-checkpoint-inventory','Unified failure audit checkpoint inventory','2026-10-18','unified'),
 (AUDIT+'model69_provenance.md','model69-training-provenance','Model69 training-provenance limitations','2026-10-18–19','provenance'),
 (AUDIT+'image_quality_notes.md','image-quality-proxy-definitions','Image-quality proxy definitions','2026-10-18–19','provenance'),
 (AUDIT+'raw_input_notes.md','raw-input-validity-definitions','Raw-input validity definitions','2026-10-18–19','provenance'),
 (AUDIT+'provenance_findings.md','small-large-membership-and-provenance','Corrected small/large membership and provenance','2026-10-18–19','leakage'),
 (AUDIT+'REPORT.md','unified-cross-model-failure-audit','Unified cross-model failure audit','2026-10-18–20','unified'),
 (AUDIT+'TRAINING_PIPELINE_AUDIT.md','training-pipeline-audit','Training-pipeline audit and paired-comparison design','2026-10-20','pipeline'),
 (LARGE+'paired-depth-s42-60epochs/README.md','paired-depth-60-epoch-protocol','Paired depth experiment: 60-epoch protocol','2026-10-20','paired'),
 (LARGE+'paired-depth-s42-60epochs/REPORT.md','paired-depth-60-epoch-results','Paired Vanilla versus full-width MFF+SE results','2026-10-20–21','paired'),
 (LARGE+'paired-depth-s42-60epochs/MONITOR_PLAN.md','paired-depth-monitoring-and-followup-plan','Paired-depth monitoring and follow-up routing','2026-10-20–21','paired'),
 (LARGE+'paired-depth-s42-60epochs/FOLLOWUP_ANALYSIS.md','paired-depth-followup-analysis','Paired-depth interpretation and factorial follow-ups','2026-10-21','paired'),
 (LARGE+'segformer-optimization-10h/PLAN.md','segformer-optimization-plan','SegFormer B3 optimization plan','2026-10-21','segformer'),
 (LARGE+'segformer-optimization-10h/README.md','segformer-optimization-runbook','SegFormer optimization runbook and queue repair','2026-10-21–22','segformer'),
 (LARGE+'segformer-optimization-10h/REPORT.md','segformer-optimization-results','SegFormer optimization results and actual run status','2026-10-21–22','segformer'),
 (LARGE+'segformer-optimization-10h/test-comparison/RESULTS.md','segformer-frozen-test-comparison','SegFormer optimization frozen test comparison','2026-10-25','segformer-test'),
 (LARGE+'segformer-optimization-10h/test-comparison/VAL_ACCURACY_SELECTION.md','validation-accuracy-checkpoint-audit','Maximum-validation-accuracy checkpoint availability','2026-10-25','accuracy'),
]
CONCLUSIONS = {
 'sampling': ('Dense overlap was a plausible contributor to rapid memorization. Random-16 had the best minimum-loss validation Forest IoU among the random variants (0.3823), but all random strategies developed large late train–validation gaps. At 108,560 matched updates their Forest F1 gaps were about 0.40–0.41. This does not support crop overlap as the sole explanation.', 'This motivated testing LR, class weighting and checkpoint timing. The subsequent small-data protocol search deliberately retained dense stride 8; later Experiment A/B used Random-16. These are separate protocol stages, not one unchanged recipe.'),
 'sampling-test': ('Stride-8 crop-exposure metrics and four-quadrant unique-pixel metrics are different estimands and must not be mixed. Later content matching found that evaluation of larger-trained models on the old small collection had leakage; Model69 training exposure remains unknown.', 'These historical test tables are descriptive. Compare only rows with the same source set, coordinates, preprocessing and checkpoint policy; use the later provenance audit for corrected membership counts.'),
 'weighting': ('Lower LRs did not improve the prespecified small-data validation-loss selection. LR 3e-4 was retained. W1 increased Forest recall by 0.151685 and F1 by 0.033880 versus W0, while reducing Forest precision by 0.058519 and slightly reducing mIoU. Weighting changed the operating trade-off rather than solving generalization.', 'The first UNet-family matrix used LR 3e-4 and W1 weights [10, 16.015226643744583], with dense stride 8 and A1. Larger-data runs later changed sampling and epoch accounting explicitly.'),
 'small-architecture': ('The small-data architecture matrix did not establish a consistent MFF+SE gain; all five queued jobs eventually completed. A separate comparison table was written while seed 123/2024 were still pending, so its provisional wording is historical.', 'The recall/precision behavior motivated a validation PR audit and Experiment A rather than attributing the result to architecture capacity alone.'),
 'small-diagnostics': ('Precision–recall curves and checkpoint-policy diagnostics distinguish threshold trade-offs from a loss optimum. Same numerical seed alone does not establish a paired initialization or identical minibatch stream; that was investigated later.', 'Experiment A added early-step validation and separate loss/Forest-IoU/mIoU checkpoint retention.'),
 'early-step': ('The minimum validation loss occurred at step 2,000 for Vanilla and 1,250 for MFF+SE, before the original 2,360-update epoch boundary. Their Forest-IoU optima occurred at different steps. “Best epoch 1” did not mean the network learned everything possible in one pass.', 'The next major experiment moved to the larger specified source split and complete-tile unique-pixel evaluation. This was not a nested train-size study, so dataset-size causality cannot be isolated.'),
 'superseded': ('This initial Experiment B used temp_split_seed42 instead of the explicitly requested temp_split_seed42_leakfree. Its runs are excluded from the corrected architecture comparison.', 'The experiment was restarted against the requested frozen manifest. Keep this preflight/notice for provenance, not as an additional valid architecture result.'),
 'large': ('On the larger split, useful validation checkpoints occurred well beyond epoch 1. Across three seeds, descriptive test Forest IoU averaged about 0.5278 (Vanilla), 0.5220 (SE), and 0.5206 (MFF+SE). This did not establish an advantage for the added blocks.', 'This motivated evaluation-mode training measurements, checkpoint-policy checks, shared-error inspection and a targeted dropout follow-up. The later membership audit corrects the earlier old-test mapping to 7 large-train / 13 large-val / 17 large-test sources.'),
 'large-diagnostics': ('All 27 checkpoint-policy validation reevaluations reproduced their recorded loss/F1/IoU. Evaluation-mode train measurements avoided conflating dropout/augmentation with generalization gaps. Shared errors identify difficult sources, not verified annotation mistakes.', 'The targeted dropout comparison was followed by source/mask auditing, tiny-data fitting and validation PR analysis; none of these alone establishes a dataset ceiling.'),
 'provenance': ('The historical GroundTruth rasters and per-pickle preparation history could not be verified. Unmatched imagery or suspicious annotation shapes are reasons for review, not proof of incorrect labels or alignment.', 'Keep provenance uncertainty distinct from computational consistency. No label correction, geospatial adjustment or new pixel masking is justified by these diagnostics alone.'),
 'tiny-fit': ('With regularization disabled, Vanilla reached training Forest IoU 0.9835 in 150 updates and stock MFF+SE reached 0.9724 in 100 on the eight chosen training tiles.', 'Both could fit this tiny set, directing attention toward transfer across conditions and controlled architecture comparisons. Successful fitting does not certify label correctness or every optimization path.'),
 'improvement': ('Full-width fusion, matched SE placement, residual/identity variants, D4 and the physically linked spectral pilots did not produce a qualifying replicated MFF+SE gain. The retained negative results constrain these particular implementations and recipes.', 'RGB/MS reproduction and the unified failure audit followed. Repeated validation reuse and single-seed pilots limit causal or significance claims; the experiments do not establish an irreducible ceiling.'),
 'improvement-test': ('These are descriptive fixed-checkpoint test comparisons, not a selection stage. No test-score ranking is used here to justify a later augmentation or architecture trial.', 'The next investigations used training/validation diagnostics and provenance evidence rather than these test results to define interventions.'),
 'rgb': ('The RGB/MS extension was only partially completed before training was stopped for the unified investigation. Its scope paragraph describes the planned matrix, not a claim that every listed seed/architecture finished. SegFormer used an ImageNet-pretrained encoder and a fresh decoder.', 'The incomplete matrix and similar errors motivated a matched-source, cross-model audit. Architecture-specific optimizers/pretraining prevent treating all models as trained with an identical recipe.'),
 'leakage': ('Content matching corrected the old small-test mapping: 7 sources in large training, 13 in large validation, 17 in large test. All 295 old training and 37 old validation sources map to large training. Evaluation of large-trained models on the small test therefore had leakage.', 'The corrected membership supersedes the older 28/5/4 statement. Model69 exposure is unknown; old-split membership is not evidence of its training history.'),
 'unified': ('The audit compared aligned source pixels, reproduced eligible checkpoints, measured shared failures and kept Model69 provenance unresolved. Small-dataset evaluations of larger-trained models had leakage and are descriptive only.', 'A weak deepest MFF skip became a specific mechanistic lead. The pipeline audit separated that lead from loss/label bugs and proposed controlled initialization, input-order and full-training comparisons.'),
 'pipeline': ('The audit found real design/comparison weaknesses—64-channel fused skips, unequal SE placement, and unpaired initialization/shuffling—but no demonstrated loss, label or gradient bug explaining the plateau. Near-zero mff4 output sensitivity did not imply all deep encoder information was unused.', 'This motivated the paired 60-epoch Vanilla/full-width encoder-SE MFF experiment, branch trajectories and later whole-deep-encoder interventions.'),
 'paired': ('Both original paired models completed 60 epochs. MFF+SE crossed an illustrative IoU threshold earlier (epoch 14 versus 27), but Vanilla had the higher observed peak (0.54935 versus 0.54740). Minimum-loss selection still chose epochs 28 and 13, even under offline patience-10 replay.', 'Weak mff4 influence persisted, yet deep encoder interventions changed predictions through other routes. The remaining SE-only/MFF-only paired controls were paused for SegFormer priority; they are not completed factorial evidence.'),
 'segformer': ('Thirteen 20-epoch screens completed. RGB reference subsequently reached 60 epochs, then the queue stopped at a scheduler consistency assertion. The promoted MS continuation and planned later refinements were not completed. The search itself used validation only.', 'The modest validation gains led to descriptive frozen-test reporting. Training budgets and the scheduler failure must be disclosed; a planned ten-hour window is not evidence every planned job ran.'),
 'segformer-test': ('Among the 13 minimum-validation-loss checkpoints, MS RGB-preserving initialization had the highest measured test accuracy (81.09%), Forest F1 (67.60%) and Forest IoU (51.05%). Its MS reference had 80.25% accuracy, 67.31% F1 and 50.73% IoU; recall decreased from 70.07% to 67.95%.', 'These are modest descriptive gains with a recall trade-off. They are not maximum-over-all-epochs test scores. The user next requested maximum-validation-accuracy checkpoint evaluation, exposing a checkpoint-retention gap.'),
 'accuracy': ('The highest logged validation accuracy was 83.9852% for RGB head ×10 at epoch 16. None of the 13 runs retained its own maximum-validation-accuracy checkpoint. Those epochs’ test metrics cannot be inferred from other weights or scalar logs.', 'Exact evaluation would require replaying training and retaining the selected states. No replay or test-based epoch selection was performed; do not label 81.09% as the best test accuracy over every epoch.'),
}

LINK = re.compile(r'(?P<prefix>!?\[[^\]\n]*\]\()(?P<target><[^>]+>|[^)\n]+)(?P<suffix>\))')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def relative(path, parent=DOCS):
    return Path(os.path.relpath(path, parent)).as_posix()

def definitions():
    return [dict(index=i+3,source=s,destination=f'Docs/{i+3}-{slug}.md',title=title,date=date,stage=stage)
        for i,(s,slug,title,date,stage) in enumerate(ENTRIES)]

def resolve(target, original):
    target=unquote(target).replace('\\','/')
    if target.startswith('/') and not Path(target).exists():
        target=target.lstrip('/')
    if re.match(r'^[A-Za-z]:/',target):
        candidate=Path(target)
        return candidate.resolve() if candidate.exists() else None
    for parent in [original.parent,*original.parent.parents]:
        try:
            parent.relative_to(ROOT)
        except ValueError:
            continue
        candidate=(parent/target).resolve()
        if candidate.exists() or candidate.as_posix() in MOVED:
            return candidate
    return None

MOVED={}

def rewrite(text, original, destination, missing):
    def replace(m):
        target=m['target'].strip();quoted=target.startswith('<')
        if quoted:target=target[1:-1]
        # Preserve an optional Markdown link title.
        title=''
        title_match=re.match(r'^(.*?)\s+("[^"]*"|\x27[^\x27]*\x27)$',target)
        if title_match:target,title=title_match.groups();title=' '+title
        if target.startswith(('#','http:','https:','mailto:','data:','app:','plugin:')):
            return m[0]
        path,sep,fragment=target.partition('#')
        found=resolve(path,original)
        if found is None:
            missing.append(dict(document=relative(destination,ROOT),original=relative(original,ROOT),target=target))
            label=m['prefix'].lstrip('!')[1:-2]
            return f'{label} (unavailable artifact: `{target}`)'
        key=found.as_posix()
        if key in MOVED:found=MOVED[key]
        elif found.suffix.lower() in {'.png','.jpg','.jpeg','.svg','.gif','.webp'}:
            try:found=DOCS/'assets'/found.relative_to(ROOT)
            except ValueError:pass
        out=relative(found,destination.parent)+(sep+fragment if sep else '')
        if ' ' in out:out='<'+out+'>'
        return m['prefix']+out+title+m['suffix']
    # Shell commands and code samples keep repository-relative paths unchanged.
    chunks=re.split(r'(^```[^\n]*\n.*?^```\s*$)',text,flags=re.M|re.S)
    return ''.join(chunk if chunk.startswith('```') else LINK.sub(replace,chunk) for chunk in chunks)

def extra_figures(source):
    source=Path(source)
    if source.as_posix().endswith('SUMMARY.md'):
        return [source.parent/'curves.png']
    if source.name=='experiment_B_summary.md':
        return [*sorted((source.parent/'curves').glob('*.png')),source.parent/'final-test/test_pr_curves_descriptive.png']
    if source.parent.name=='segformer-optimization-10h' and source.name=='REPORT.md':
        return [source.parent/'curves.png']
    if source.parent.name=='paired-depth-s42-60epochs' and source.name=='REPORT.md':
        return [source.parent/'convergence.png',source.parent/'branch_trajectory.png']
    return []

def update_content(source, text):
    if source.as_posix().endswith('experiment-B-larger-dataset-leakfree/experiment_B_summary.md'):
        text=text.replace('Of the old small test tiles, 28 map to large training, five to large validation, and four to large test. The large test therefore is not an untouched confirmatory collection for those four sources; this is disclosed and all test scores remain descriptive.',
            'The later exact-content membership audit corrects the earlier mapping: of the 37 old small-test tiles, **7 map to large training, 13 to large validation, and 17 to large test**. Small-test evaluation of larger-trained models therefore had leakage. The original 28/5/4 statement is superseded. All such cross-collection scores are descriptive; see the corrected provenance document in this collection.')
    if source.parent.name=='segformer-optimization-10h' and source.name=='REPORT.md':
        text=text.replace('No test evaluation or test-based trial selection.', 'Trial selection used validation only. Subsequent descriptive test evaluation is documented separately.')
        rows=[]
        for path in sorted((source.parent/'jobs').glob('*/models/*/CustomSegformer/*/validation_metrics.csv')):
            hist=list(csv.DictReader(path.open(encoding='utf-8-sig',newline='')))
            if not hist:continue
            best=min(hist,key=lambda r:float(r['val_loss']))
            cfg=json.loads((path.parents[4]/'config.json').read_text(encoding='utf-8-sig'))
            rows.append([best['run_id'],cfg['segformer_tuning']['spec']['modality'],hist[-1]['budget_epoch'],best['budget_epoch'],
                *[best[k] for k in ('val_loss','precision_forest','recall_forest','f1_forest','iou_forest','mean_iou')]])
        if rows:
            table='| Trial | Modality | Epochs | Selected epoch | Common val focal | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |\n'
            table+='| '+' | '.join(['---']*10)+' |\n'
            table+='\n'.join('| '+' | '.join(str(v) if i<2 else f'{float(v):.5f}' for i,v in enumerate(row))+' |' for row in rows)
            text=re.sub(r'\| Trial \| Modality \|.*?(?=\n\n|\Z)',lambda _:table,text,flags=re.S)
    return text

def publish(refresh=False):
    entries=definitions()
    originals={p.relative_to(ROOT).as_posix() for root in [ROOT/SAMPLING,ROOT/'analysis/unified_failure_audit'] for p in root.rglob('*.md')}
    expected={e['source'] for e in entries}
    assert len(expected)==50 and not originals-expected, sorted(originals-expected)
    global MOVED
    MOVED={(ROOT/e['source']).resolve().as_posix():ROOT/e['destination'] for e in entries}
    missing=[];assets=[];records=[]
    for root in [ROOT/SAMPLING,ROOT/'analysis/unified_failure_audit']:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.svg','.gif','.webp'}:
                dst=DOCS/'assets'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True)
                if not dst.exists() or digest(dst)!=digest(p):shutil.copy2(p,dst)
                assets.append(dict(source=relative(p,ROOT),destination=relative(dst,ROOT),sha256=digest(p)))
    for e in entries:
        source=ROOT/e['source'];destination=ROOT/e['destination']
        archive=DOCS/'assets/report-sources'/Path(e['source']).with_suffix('.txt')
        if source.exists():
            archive.parent.mkdir(parents=True,exist_ok=True)
            archive.write_bytes(source.read_bytes())
        if destination.exists() and not refresh:
            raise RuntimeError('Use --refresh to republish existing document: '+str(destination))
        assert archive.exists(),archive
        original=archive.read_text(encoding='utf-8-sig')
        body=update_content(source,original)
        body=re.sub(r'^(#{1,5}) ',r'\1# ',body,flags=re.M)
        body=rewrite(body,source,destination,missing)
        conclusion,next_step=CONCLUSIONS[e['stage']]
        previous=entries[e['index']-4] if e['index']>3 else None
        following=entries[e['index']-2] if e['index']<52 else None
        nav=['[Chronology and current assessment](1-experiment-history-and-current-assessment.md)']
        if previous:nav.append(f"[Previous]({Path(previous['destination']).name})")
        if following:nav.append(f"[Next]({Path(following['destination']).name})")
        head=f"# {e['index']}. {e['title']}\n\n"+' · '.join(nav)+'\n\n'
        head+=f"**Experiment period:** {e['date']}. **Documentation consolidation:** 2026-10-28.\n\n"
        head+=f"**Original report:** `{e['source']}`. [Experiment artifacts]({relative(source.parent)}). [Original source text]({relative(archive)}).\n\n"
        head+='This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.\n\n'
        head+='## Conclusion and influence on the next experiment\n\n'+conclusion+'\n\n'+next_step+'\n\n## Recorded protocol, results and evidence\n\n'
        supplements=[]
        for fig in extra_figures(source):
            if fig.exists():
                target=relative(DOCS/'assets'/fig.relative_to(ROOT))
                if target not in body:supplements.append(f'![{fig.stem.replace("_"," ")}]({target})')
        if supplements:body+='\n\n## Supplementary saved figures\n\n'+'\n\n'.join(supplements)+'\n'
        destination.write_text(head+body.rstrip()+'\n',encoding='utf-8')
        records.append(dict(**e,source_archive=relative(archive,ROOT),source_sha256=digest(archive),document_sha256=digest(destination)))
    # Only unlink individually verified files under the two explicitly named trees.
    for e in entries:
        source=ROOT/e['source']
        if source.exists():
            archive=DOCS/'assets/report-sources'/Path(e['source']).with_suffix('.txt')
            assert digest(source)==digest(archive)
            source.unlink()
    (DOCS/'document_manifest.json').write_text(json.dumps(dict(consolidated='2026-10-28',documents=records,figures=assets,unavailable_original_links=missing),indent=2),encoding='utf-8')
    print(f'Published {len(records)} numbered documents; copied {len(assets)} figures; documented {len(missing)} unavailable original links.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true')
    publish(parser.parse_args().refresh)
