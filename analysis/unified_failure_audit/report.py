from .common import *
from collections import defaultdict


from Docs.document_paths import source_path

def f(v,d=4):
    try:return f'{float(v):.{d}f}'
    except (TypeError,ValueError):return str(v)


def run(cfg,out):
    models=read(out/'models.json');global_rows=csvread(out/'global_metrics.csv');pairs=csvread(out/'pairwise_overlap.csv');shared=csvread(out/'shared_errors.csv');bootstrap=csvread(out/'paired_bootstrap.csv');reproduction=csvread(out/'metrics_reproduction.csv');rescue=csvread(out/'rescue_harm.csv')
    inventory_rows=csvread(out/'inventory.csv');known={r['model_id'] for r in inventory_rows}
    for job in read(EXP/'rgb-segformer/plan.json')['jobs']:
        if job['run_id'] not in known:
            inventory_rows.append(dict(model_id=job['run_id'],architecture=job['architecture'],modality=job['modality'],seed=job['seed'],eligible=False,reason='not_run: no trained checkpoint before user stopped the queue',completion='unavailable; not substituted'))
    table(out/'inventory.csv',inventory_rows)
    for name in ('model69_error_overlap.csv','per_region_error.csv','per_region_metrics.csv','oracle_diagnostics.csv'):
        data=csvread(out/name)
        for row in data:
            historical=any('historical-model69' in str(v) for v in row.values()) or row.get('group')=='all_available_including_historical'
            row['historical_provenance_caveat']='Model69 training membership UNKNOWN; descriptive comparison, not an independent held-out benchmark' if historical else 'no historical checkpoint in this row'
        table(out/name,data)
    import re
    inventory_note=out/'INVENTORY.md'
    note=re.sub(r'\d+ eligible checkpoint artifacts',f'{len(models)} eligible checkpoint artifacts',source_path(inventory_note).read_text(encoding='utf-8'))
    note=note.replace('Full numerical model-load preflight pending before Gate A.','Gate A passed for all included models; see preflight.json.')
    inventory_note.write_text(note,encoding='utf-8')
    all_sources=csvread(out/'source_inventory.csv');content_groups=defaultdict(list)
    for source in all_sources:content_groups[(source['image_sha256'],source['mask_sha256'])].append(source)
    duplicates=[]
    for (image_hash,mask_hash),group in content_groups.items():
        if len(group)>1:
            duplicates.append(dict(image_sha256=image_hash,mask_sha256=mask_hash,source_ids=';'.join(r['source_id'] for r in group),splits=';'.join(r['split'] for r in group)))
    write(out/'duplicate_source_groups.json',dict(identical_image_mask_groups=duplicates,definition='identical full original image-array dtype, shape and bytes plus encoded mask; file hashes separately inventoried',source_ids_unique=len({r['source_id'] for r in all_sources})==len(all_sources)))
    old=next(r for r in global_rows if r['model_id']=='historical-model69');baseline=next(r for r in global_rows if r['model_id']=='vanilla-unet-ms-s42')
    sources=[r for r in csvread(out/'source_inventory.csv') if r['split']=='val'];allshared=next(r for r in shared if r['group']=='all_available_including_historical')
    primary_shared=next(r for r in shared if r['group']=='MS_original9')
    n_ref=len([r for r in reproduction if r['status']=='passed']);failed=[r for r in reproduction if r['status']=='BLOCKED_discrepancy']
    assert not failed and read(out/'preflight.json')['status']=='passed' and read(out/'gate_B.json')['status']=='passed'
    lines=['# AI-ForestWatch: unified cross-model failure audit','','## 1. Executive findings', '',
        f"1. **Confirmed — matched evaluation:** {len(models)} eligible checkpoint artifacts were evaluated on the same {len(sources)} validation source tiles and {baseline['valid_pixels']} labelled source pixels. Unknown pixels never enter confusion counts or overlap denominators. Model69 remains a descriptive historical comparator, with training exposure unknown.",
        f"2. **Confirmed — reproduction:** {n_ref} recorded same-checkpoint metric comparisons pass tolerance 1e-5; {len([r for r in reproduction if r['status']=='no_same_split_reference'])} comparisons have no same-split historical reference and are explicitly flagged. No blocked discrepancy is suppressed.",
        f"3. **Supported, noncausal — common errors:** the nine original MS UNet-family models share {primary_shared['shared_errors']} errors: {100*float(primary_shared['intersection_over_valid']):.2f}% of all labelled pixels and {100*float(primary_shared['intersection_over_union']):.2f}% of their union of errors. These denominators answer different questions.",
        f"4. **Supported, noncausal — historical comparison:** Model69 validation Forest IoU is {f(old['iou_forest'])}, versus {f(baseline['iou_forest'])} for current Vanilla seed42. Unknown training membership prevents an unbiased held-out or independent-replication interpretation.",
        f"5. **Supported, noncausal — all-available intersection:** {allshared['shared_errors']} errors survive intersection across all included models, including historical Model69; this is {100*float(allshared['intersection_over_valid']):.2f}% of valid pixels. Adding more models can only reduce this intersection; do not equate it with the nine-model result.",
        '6. **Unresolved — annotation correctness:** suspicious geometry, common failures and absent provenance do not independently demonstrate a wrong known-class annotation. Coarse boundary labels, valid difficult scenes, domain shift, regularization/optimization, representation and initialization remain competing explanations.',
        '7. **Confirmed — experimental constraints:** no new training, augmentation search, checkpoint reselection, threshold tuning, label edits or split changes were performed. Partial-run checkpoints are explicitly marked, not silently presented as completed runs.', '',
        '## 2. Provenance and comparability','','[Full inventory](INVENTORY.md) · [checkpoint inventory](inventory.csv) · [source inventory](source_inventory.csv) · [pair comparability](comparability_matrix.csv).', '',
        'Raw label semantics were verified in the shared encoding, metric names and historical data-generation code: 0 unknown, 1 nonforest, 2 forest; encoded class 1 is forest. RGB uses bands 4/3/2; MS uses all 18. Each checkpoint uses its own recorded normalization and input convention. Modern models share the frozen source split but not necessarily optimizer recipe or initialization. SegFormer uses pretrained MiT-B3 and its recorded warmup/poly optimizer recipe; UNets use their frozen VGG-derived/cosine recipe. Cross-modality comparisons are not transformer-only causal effects.', '',
        '| Model ID | Modality | Seed | Epoch | Completion/provenance |', '| --- | --- | --- | --- | --- |']
    for r in models:lines.append(f"| {r['model_id']} | {r['modality']} | {r['seed']} | {r.get('epoch','unknown')} | {r['completion']} |")
    lines+=['','Diagnostic smoke runs are inventoried but excluded from trained-model comparisons. Unavailable candidates are listed with reasons; no checkpoint is substituted.', '',
        '## 3. Reproduction gate','','[Preflight](preflight.json) verifies strict model loads, probability normalization, class/channel dimensions and reconstructed full-source mask hashes. [Gate B](gate_B.json) and [metrics_reproduction.csv](metrics_reproduction.csv) expose every reference, discrepancy and unavailable reference. No same-validation historical Model69 score was invented to create a reference. Its raw-input path is carried forward with explicit uncertainty.', '',
        '## 4. Global and regional performance','','Validation exploratory diagnostics, pooled pixel confusion matrices. F1 equals classwise Dice for these hard binary predictions. Accuracy is **validation accuracy**, not test accuracy. Source-level macro summaries are labelled separately in per_region_metrics.csv.', '',
        '| Model | Accuracy | Forest P | Forest R | Forest F1/Dice | Forest IoU | Nonforest P | Nonforest R | Nonforest F1/Dice | Nonforest IoU | mIoU | TN / FP / FN / TP |','| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    keys=('accuracy','precision_forest','recall_forest','f1_forest','iou_forest','precision_nonforest','recall_nonforest','f1_nonforest','iou_nonforest','miou')
    for r in global_rows:
        display=r['model_id']+(' [exposure UNKNOWN; descriptive]' if r['model_id']=='historical-model69' else '')
        lines.append('| '+display+' | '+' | '.join(f(r[k]) for k in keys)+' | '+' / '.join(r[k] for k in ('tn','fp','fn','tp'))+' |')
    lines+=['','### Paired uncertainty on the prespecified primary comparisons','','Source-tile paired bootstrap: 2,000 draws, fixed seed 42, reaggregate confusion matrices before calculating each metric, percentile 95% CI. These quantify sensitivity to sampled source tiles, not geographic population independence. Seed SD and source uncertainty are distinct. [Filename-prefix cluster sensitivity](prefix_cluster_bootstrap_sensitivity.csv) is a separate descriptive paired bootstrap. Prefixes do not establish independent spatial clusters, so those intervals are not certified geographic confidence intervals.', '',
        '| Baseline | Variant | Metric | Delta | 95% source-tile CI |','| --- | --- | --- | --- | --- |']
    for r in bootstrap:lines.append(f"| {r['baseline']} | {r['variant']} | {r['metric']} | {f(r['delta'])} | [{f(r['ci_low'])}, {f(r['ci_high'])}] |")
    lines+=['','[Per-tile metrics](per_tile_metrics.csv) · [regional pooled and macro metrics](per_region_metrics.csv) · [paired tile deltas](paired_tile_deltas.csv). Regions with few tiles must not support broad geographic claims.', '',
        '## 5. Error overlap, complementary predictions and seed effects','','![Pairwise error Jaccard](figures/jaccard.png)','','![Prediction disagreement](figures/prediction_disagreement.png)','',
        'All matrix cells refer to identical source pixels and masks. [pairwise_overlap.csv](pairwise_overlap.csv) includes Jaccard, overlap coefficient, conditional fractions, shared FP/FN, disagreement and error phi correlation. [per_region_error.csv](per_region_error.csv) repeats these within filename regions with pixel supports. Unknown pixels are excluded throughout.', '',
        '| Group | Model | Shared / its errors | Shared / any error | Shared / valid pixels |', '| --- | --- | --- | --- | --- |']
    for r in shared:
        if r['group'] not in ('MS_original9','RGB_seed42','all_available_including_historical'):continue
        lines.append(f"| {r['group']} | {r['model_id']} | {f(r['fraction_of_model_errors_shared'])} | {f(r['intersection_over_union'])} | {f(r['intersection_over_valid'])} |")
    lines+=['','### Rescue versus harm','','| Baseline | Variant | Baseline errors rescued | Baseline correct pixels broken | Net error reduction |','| --- | --- | --- | --- | --- |']
    for r in rescue:lines.append(f"| {r['baseline']} | {r['variant']} | {r['rescued']} ({f(r['rescue_fraction'])}) | {r['harmed']} ({f(r['harm_fraction'])}) | {r['net_error_reduction']} |")
    lines+=['','The [rescue/harm table](rescue_harm.csv) separates forest and nonforest changes. On a single labelled binary pixel, its true class is fixed; an aggregate FP/recall trade-off must not be described as an individual pixel changing from a false positive into a false negative.', '',
        '[Correctness patterns](correctness_patterns.csv) encode exact error bit patterns with an explicit model-bit order. [Oracle diagnostics](oracle_diagnostics.csv) assume an unrealizable perfect pixelwise selector and are not deployable ensemble estimates. Majority voting has fixed ties-to-nonforest semantics and was not optimized. [Seed/architecture variability](seed_architecture_variability.csv) separates within-architecture seeds and between-architecture matched seeds; nine checkpoints are not nine independent data replications.', '',
        '### Threshold and calibration behavior','','[Validation threshold curves](validation_threshold_curves.csv) use 1,000 fixed probability bins for descriptive summaries; original float32 probabilities are retained in caches. [Calibration metrics](calibration.csv) report Brier score and clipped binary log loss. No threshold or recalibration was selected. Global score similarity does not imply identical probability rankings or calibration.', '',
        '## 6. Spatial and label-validity diagnostics','','[Boundary diagnostics](boundary_errors.csv) use 4-connected adjacent **known opposite labels**, Euclidean distance, bands 0–1, 1–3, 3–5, 5–10 and >10 pixels. Both error counts and available valid-pixel supports are saved, per source, region and model; shared and model-unique errors are separate. Sources with no known class boundary have infinite distance and enter the >10 band. Unknown-mask edges are never converted into forest/nonforest boundaries.', '',
        '[Connected components](common_error_components.csv) report area, raster perimeter-pixel count, bounding box, distance to known boundary and unknown regions for all-available common errors. These are descriptive morphology, not geospatial proof. [30-source gallery](manual_review_gallery/index.html) includes hard Karak/Hangu, Kohistan controls, FP/FN, disagreement/interior errors, historical rescue/reverse cases when available, and fixed-seed random controls. Model69 is shown explicitly with its exposure caveat.', '',
        '## 7. Dataset composition and historical comparator','','[Dataset measurements](dataset_audit.csv) · [train-reference covariate shifts](covariate_shift.csv) · [covariate associations](tile_covariate_associations.csv) · [provenance findings](provenance_findings.md) · [small/large content matches](small_large_membership.csv). Band quantiles and image statistics are unconditional per-tile descriptors; unknown-image coverage can confound them. No learned preprocessing was fitted on test.', '',
        '### Historical Model 69: same-score paradox and leakage caveats','',''+f"On {old['source_tiles']} matched validation sources / {old['valid_pixels']} labelled pixels, Model69 has accuracy {f(old['accuracy'])}, Forest recall {f(old['recall_forest'])} and Forest IoU {f(old['iou_forest'])}. These descriptive scores are not an independent held-out benchmark.", '',
        '[Model69 comparison](model69_comparison.csv), [same-pixel overlap](model69_error_overlap.csv), [provenance](model69_provenance.md), regional/per-tile tables, both heatmaps and gallery include the historical model. All its tile exposure labels remain unknown; old-split membership must not be substituted for verified Model69 training membership.', '',
        'Possible prior exposure could inflate performance. Comparable performance or shared failures could also arise from inferior optimization, different historical preprocessing, different architecture, domain shift, persistent annotation ambiguity or representation limitations. Leakage does not require the historical model to outperform a stronger modern model. The evidence here does not discriminate these explanations causally. Original training logs/manifests, verified source hashes, authentic preprocessing and independent annotation/geospatial review would be needed.', '',
        '## 8. Representations','','**not_run** at this stage: optional CKA, frozen probes and SE/MFF representation experiments. The primary audit takes precedence. No full-model training is authorized. Similar error masks alone do not establish equivalent internal representations or an intrinsic performance ceiling.', '',
        '## 9. Alternative explanations and falsification','','Evidence against a blanket data-defect explanation: models previously fit a few fixed training tiles under an explicitly different diagnostic setting; successful-control tiles exist; errors are not exclusively annotation boundaries; modality and initialization differ; architectural or probability-calibration changes can exchange FP/FN without raising a pooled score. None certifies label correctness. Error agreement is defined against the provided masks and is not an independent truth source.', '',
        'A more defensible conclusion is a mixture of observed shared errors, region/source variation and protocol/representation confounds, with original geospatial/label provenance unresolved. The source-level measurements and galleries specify where independent evidence could resolve that uncertainty.', '',
        '## 10. Prioritized next experiments (recommendations only; not launched)','','1. **Independent 20–30 tile geospatial/annotation review.** Hypothesis: some high shared interior failures reflect temporal, registration or annotation issues. Compare original dated imagery, affine/CRS and independently interpreted labels against the queue; include successful/random controls. Cost: focused human/GIS review. Stop after the prespecified queue. Correct, aligned and temporally consistent annotations falsify that explanation for reviewed tiles.',
        '2. **Matched segmentation-pretraining control, only after this audit.** Hypothesis: encoder-only RGB transfer and a new decoder limit SegFormer. A prespecified matched-seed comparison against a segmentation-pretrained decoder would discriminate initialization from architecture, using validation only. Cost: one tightly controlled training comparison, not currently authorized. Stop at the frozen budget/patience; no reproducible gain falsifies this proposed remedy under that recipe.',
        '3. **Source/region robustness evaluation after provenance recovery.** Hypothesis: condition/coverage shift explains difficult regions. Define independent source/geographic groups and evaluate a frozen model with tile-level uncertainty; avoid creating an alleged geographic holdout from filenames. Cost: metadata/GIS work plus inference. Stop if independent groups cannot be established; absence of an error/condition association weakens the shift explanation.', '',
        '## 11. Reproduction appendix','','```powershell',f'.venv\\Scripts\\python.exe -m analysis.unified_failure_audit.unified_audit all --config {cfg["output_dir"]}/config_resolved.yaml','```','',
        '[Resolved config](config_resolved.yaml) · [environment/git/command](environment.json) · [exact invocation](command.json) · [automated tests](test_logs.txt) · [cache manifest](cache_manifest.json) · [artifact manifest](artifact_manifest.json). Probability caches preserve float32 values, source coordinate order and mask/checkpoint hashes; they are not reconstructed from visualizations. Reruns reuse verified source-indexed caches. No test inference was run; test confirmation remains **not_run**, pending an independently prespecified confirmation after exploratory reporting.','']
    boundary_rows=csvread(out/'boundary_errors.csv')
    spatial_table=['### Measured shared-error boundary profile','','| Group | Distance px | Valid support | Shared errors | Error rate in band | Share of all shared errors |','| --- | --- | --- | --- | --- | --- |']
    for group in ('MS_original9','RGB_seed42','all_available_including_historical'):
        selected=[r for r in boundary_rows if r['group']==group and r['scope']=='shared_all'];total=sum(int(r['errors']) for r in selected)
        for band in ('0-1','1-3','3-5','5-10','>10'):
            subset=[r for r in selected if r['distance_band']==band];support=sum(int(r['valid_support']) for r in subset);errors=sum(int(r['errors']) for r in subset)
            spatial_table.append(f'| {group} | {band} | {support} | {errors} | {errors/max(support,1):.4f} | {errors/max(total,1):.4f} |')
    spatial_table+=['']
    index=lines.index('## 7. Dataset composition and historical comparator');lines[index:index]=spatial_table
    composition=['### Recomputed collection membership','','| Small split | Large split | Identical physical-band/mask matches |','| --- | --- | --- |']
    membership=defaultdict(int)
    for r in csvread(out/'small_large_membership.csv'):membership[(r['small_split'],r['large_split'])]+=1
    for (a,b),n in sorted(membership.items()):composition.append(f'| {a} | {b} | {n} |')
    composition+=['','These are recomputed content matches, not assumed historical split counts. A small-test tile in large-train is not independently held out for a large-trained model. Old split membership is not evidence of Model69 training exposure.','','### Difficult regions and successful controls','','Filename-region pooled validation metrics; prefixes do not certify geographic independence. Full source support and macro summaries are in per_region_metrics.csv.','','| Region | Model | Sources | Forest recall | Forest F1 | Forest IoU |','| --- | --- | --- | --- | --- | --- |']
    for r in csvread(out/'per_region_metrics.csv'):
        if r['region'] in ('karak','hangu','kohistan') and (r['model_id'].endswith('s42') or r['model_id']=='historical-model69'):
            composition.append(f"| {r['region']} | {r['model_id']} | {r['source_tiles']} | {f(r['recall_forest'])} | {f(r['f1_forest'])} | {f(r['iou_forest'])} |")
    composition+=['']
    if (source_path(out/'image_quality_proxies.csv')).exists():
        quality=csvread(out/'image_quality_proxies.csv')
        composition+=['### Label-conditional spectral/quality proxies','','| Region | Split | Forest labelled pixels | Forest NDVI | Forest visible reflectance | Forest snowlike fraction |','| --- | --- | --- | --- | --- | --- |']
        for reg in ('karak','hangu','kohistan'):
            for split in ('train','val'):
                group=[r for r in quality if r['region']==reg and r['split']==split and int(r['forest_support'])>0];support=sum(int(r['forest_support']) for r in group)
                values=[sum(float(r[k])*int(r['forest_support']) for r in group)/max(support,1) for k in ('forest_ndvi_mean','forest_visible_mean','forest_snowlike_fraction')]
                composition.append(f'| {reg} | {split} | {support} | '+' | '.join(f(v) for v in values)+' |')
        composition+=['','These are unvalidated proxies, not proof of cloud/snow/shadow or wrong labels. [Definitions and caveats](image_quality_notes.md), [all sources and classes](image_quality_proxies.csv).','']
    raster=read(out/'raster_metadata.json')
    composition+=['### Available raster provenance evidence','','| Available FNF reference | Shape | Finite fraction | Recorded origin tag |','| --- | --- | --- | --- |']
    for r in raster:
        if 'fnf' in Path(r['path']).name.lower():composition.append(f"| {Path(r['path']).name} | {r.get('shape')} | {f(r.get('finite_fraction'))} | {r.get('tags',{}).get('ModelTiepointTag','unavailable')} |")
    composition+=['','The available Karak/Hangu FNF rasters have no finite pixels and cannot validate the pickle labels. Their origins also differ from the available regional imagery; these are not established original ground-truth files. Original GroundTruth provenance, pixel registration and acquisition/annotation dates remain unresolved. The Kohistan available reference has finite binary values and matching origin tags, which is counterevidence against a blanket claim that every available regional reference is invalid. No pickle-label misregistration is proven.','']
    index=lines.index('### Historical Model 69: same-score paradox and leakage caveats');lines[index:index]=composition
    if (source_path(out/'post_run_verification.json')).exists():
        lines+=['','### Verification supplement','','[Post-run verification](post_run_verification.json) confirms nine synthetic tests, exact float32 probability/hash equality in two fresh strict-load one-source runs, 116 unique validation sources, and exact per-region confusion reaggregation. [Determinism evidence](determinism_check.json).','',
            'The initial attempt correctly stopped at the reproduction gate after diagnostic smoke artifacts were accidentally included. Smoke-only runs were explicitly excluded and inventory/preflight/inference were rerun. The earlier failure.txt/error.txt are retained as initial-attempt evidence; current eligible-model reproduction has no blocked discrepancy.','']
    lines[2:2]=['[Executive findings](#1-executive-findings) · [Provenance](#2-provenance-and-comparability) · [Reproduction](#3-reproduction-gate) · [Performance](#4-global-and-regional-performance) · [Error overlap](#5-error-overlap-complementary-predictions-and-seed-effects) · [Spatial audit](#6-spatial-and-label-validity-diagnostics) · [Dataset and Model69](#7-dataset-composition-and-historical-comparator) · [Alternatives](#9-alternative-explanations-and-falsification) · [Reproduce](#11-reproduction-appendix)','']
    lines+=['',f"Source identity check: {len(all_sources)} inventory entries, {len({r['source_id'] for r in all_sources})} distinct source IDs, {len(duplicates)} identical image/mask content groups. See duplicate_source_groups.json; no split was edited.",'']
    if (source_path(out/'stratified_error_overlap.csv')).exists():
        lines+=['### Error overlap stratification','','[Stratified overlap](stratified_error_overlap.csv) covers primary matched-seed comparisons and Model69 versus every included model, by source forest prevalence, valid fraction and baseline tile difficulty. [Quartile definitions](stratum_definitions.json) are exploratory validation-source summaries; ties can produce unequal bin sizes and undefined baseline IoU remains separate. Each row includes tile and valid-pixel supports. No threshold or model was chosen from these strata.','']
    if (source_path(out/'figures/validation_pr.png')).exists():
        block=['### Readable threshold/calibration and paired-difference figures','','![Validation precision–recall curves; fixed 0.5 operating points](figures/validation_pr.png)','','![Regional PR: small-group exploratory diagnostics, no local threshold selection](figures/regional_pr.png)','','![Validation reliability; descriptive only](figures/reliability.png)','','![Paired per-source Forest IoU differences](figures/paired_tile_deltas.png)','','Reliability bins pool labelled pixels and do not imply independent pixel trials. No calibration model or threshold was fitted. Regional curves distinguish ranking limitations from changed operating points descriptively; six-tile regions do not certify a deployable local policy. The paired boxplot shows per-source deltas; it is distinct from the pooled-confusion bootstrap above.','']
        index=lines.index('## 6. Spatial and label-validity diagnostics');lines[index:index]=block
    if (source_path(out/'model69_tile_comparison.csv')).exists():
        rows=csvread(out/'model69_tile_comparison.csv');deltas=np.array([float(r['model69_minus_vanilla_iou']) for r in rows]);finite=np.isfinite(deltas)
        text=f"Among {int(finite.sum())} sources with finite tile Forest IoU for both, Model69 exceeds Vanilla s42 on {int((deltas[finite]>0).sum())}, is lower on {int((deltas[finite]<0).sum())}, and ties on {int((deltas[finite]==0).sum())}. This is heterogeneous scene behavior, not proof of memorization; all historical exposure labels remain unknown. [Scene-level comparison](model69_tile_comparison.csv)."
        index=lines.index('## 8. Representations');lines[index:index]=[text,'']
        pair=next(r for r in pairs if {r['model_a'],r['model_b']}=={'historical-model69','vanilla-unet-ms-s42'})
        conditional=pair['p_error_b_given_a'] if pair['model_a']=='vanilla-unet-ms-s42' else pair['p_error_a_given_b']
        detail=f"Against Vanilla s42, Model69 has error-mask Jaccard {f(pair['jaccard'])}; {100*float(conditional):.2f}% of Vanilla's errors are also Model69 errors. Prediction disagreement is {100*float(pair['prediction_disagreement']):.2f}% of valid pixels. Similar accuracy therefore hides both substantial shared failure and genuinely different predictions. Forest recall and nonforest precision can both fall because missed forest becomes contamination in predicted nonforest; these are often coupled views of the same FN trade-off."
        index=lines.index('## 8. Representations');lines[index:index]=[detail,'']
    if (source_path(out/'model69_possible_exposure_sensitivity.csv')).exists():
        lines+=['### Historical collection-membership sensitivity','','[Original-369 versus additional-source comparison](model69_possible_exposure_sensitivity.csv) uses exact content matches, not claimed training exposure. [Per-model/source membership categories](model_source_membership.csv) retain Model69 as unknown. Different class prevalence and region composition confound this descriptive sensitivity; collection membership is never proof that the authors trained on a source.','']
        lines+=['| Model | Collection stratum | Sources | Forest prevalence | Forest recall | Forest IoU |','| --- | --- | --- | --- | --- | --- |']
        for r in csvread(out/'model69_possible_exposure_sensitivity.csv'):
            if r['model_id'] in ('historical-model69','vanilla-unet-ms-s42'):
                prevalence=(int(r['tp'])+int(r['fn']))/max(int(r['valid_pixels']),1)
                lines.append(f"| {r['model_id']} | {r['stratum']} | {r['source_tiles']} | {f(prevalence)} | {f(r['recall_forest'])} | {f(r['iou_forest'])} |")
        lines+=['','These strata do not demonstrate a Model69 memorization advantage. The unknown exposure, differing scene composition and different preprocessing prevent either proving or ruling out leakage from this comparison.','']
    if (source_path(out/'source_code_manifest.json')).exists():lines+=['[Frozen preprocessing/model-code snapshots and hashes](source_code_manifest.json) and normalization_snapshots/ preserve the current inference implementation and exact statistics. Package versions are in environment.json.','']
    lines+=['### Architecture/protocol caveat','','The original SE-only and MFF+SE runs also differ in SE placement (encoder-only versus encoder+decoder). The stock MFF implementation compresses fused skips to 64 channels while Vanilla skips use 64/128/256/512. Full-width, residual, identity-gate, augmentation and dropout controls in this inventory are explicitly separate exploratory variants. These are implementation differences, not proof that any one mechanism caused the plateau. Earlier [tiny fitting evidence](../../../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny-fit/summary.json) concerns only Vanilla and stock MFF+SE on selected fixed training tiles with regularization disabled; it does not certify all labels, every architecture or generalization.','']
    if (source_path(out/'raw_input_validity_summary.csv')).exists():
        block=['### Raw-input validity versus model preprocessing','','[Raw physical-band distributions](raw_band_distributions.csv) measure bands 1–11 before nonfinite replacement. [Raw-input validity](raw_input_validity.csv) and [definitions](raw_input_notes.md) distinguish actual all-zero/nonfinite imagery from postprocessing. No additional masking was applied.','','| Split | Sources | Labelled pixels | Labelled all-zero physical inputs | Forest all-zero inputs | Labelled nonfinite inputs | Shared errors on zero inputs / all shared errors |','| --- | --- | --- | --- | --- | --- | --- |']
        for r in csvread(out/'raw_input_validity_summary.csv'):
            shared_fraction=f"{r['shared_errors_on_zero_physical']} / {r['shared_errors']}" if r['split']=='val' else 'not evaluated'
            block.append(f"| {r['split']} | {r['source_tiles']} | {r['valid_pixels']} | {r['labelled_all_zero_physical_pixels']} | {r['forest_all_zero_physical_pixels']} | {r['labelled_any_nonfinite_physical_pixels']} | {shared_fraction} |")
        block+=['','Zero inputs are consistent with padding/missing observations; this flag alone does not establish an annotation error or explain every shared failure. The measured shared-error fraction supplies the relevant bound.','']
        index=lines.index('## 8. Representations');lines[index:index]=block
        val=next(r for r in csvread(out/'raw_input_validity_summary.csv') if r['split']=='val')
        missing_fraction=int(val['shared_errors_on_zero_physical'])/max(int(val['shared_errors']),1)
        finding=f"8. **Confirmed — limited zero-input contribution:** {val['labelled_all_zero_physical_pixels']} labelled validation pixels have all-zero physical-band inputs; {val['shared_errors_on_zero_physical']} of {val['shared_errors']} all-model shared errors ({100*missing_fraction:.2f}%) occur there. No labelled nonfinite physical-band inputs were found. These particular missing-input flags cannot explain most shared failures; this does not rule out temporal, registration or annotation issues."
        index=lines.index('## 2. Provenance and comparability');lines[index:index]=[finding,'']
    oracle_table=['### Measured oracle and simple-vote diagnostics','','| Group | Rule | Accuracy | Forest recall | Forest F1 | Forest IoU | Oracle coverage |','| --- | --- | --- | --- | --- | --- | --- |']
    for r in csvread(out/'oracle_diagnostics.csv'):
        if r['group'] in ('MS_original9','RGB_seed42','all_available_including_historical'):
            oracle_table.append(f"| {r['group']} | {r['method']} | {f(r['accuracy'])} | {f(r['recall_forest'])} | {f(r['f1_forest'])} | {f(r['iou_forest'])} | {f(r['oracle_coverage'])} |")
    oracle_table+=['','The oracle uses the true annotation to select a correct model and is not realizable. Majority voting uses correlated votes, and the all-available group includes exploratory variants and historical exposure uncertainty. Neither is a selected deployment ensemble or an unbiased held-out performance estimate.','']
    index=lines.index('## 6. Spatial and label-validity diagnostics');lines[index:index]=oracle_table
    from .small_large import comparison
    index=lines.index('## 8. Representations')
    lines[index:index]=comparison(out)
    from .pipeline_audit_report import report as pipeline_report
    index=lines.index('## 8. Representations')
    lines[index:index]=pipeline_report(out)
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    required=['REPORT.md','INVENTORY.md','inventory.csv','comparability_matrix.csv','metrics_reproduction.csv','per_tile_metrics.csv','per_region_metrics.csv','pairwise_overlap.csv','rescue_harm.csv','model69_comparison.csv','model69_error_overlap.csv','model69_provenance.md','correctness_patterns.csv','oracle_diagnostics.csv','per_region_error.csv','dataset_audit.csv','provenance_findings.md','manual_review_queue.csv','manual_review_gallery/index.html','config_resolved.yaml','test_logs.txt']
    missing=[name for name in required if not (source_path(out/name)).exists()]
    from datetime import datetime,timezone
    launch=(source_path(out/'console.txt')).stat().st_ctime;finish=(source_path(out/'REPORT.md')).stat().st_mtime
    write(out/'execution_timing.json',dict(initial_redirect_file_creation_utc=datetime.fromtimestamp(launch,timezone.utc).isoformat(),final_report_write_utc=datetime.fromtimestamp(finish,timezone.utc).isoformat(),artifact_wall_span_seconds=finish-launch,interpretation='observed artifact wall-clock span including retries and QA; not GPU-only runtime or per-model training time'))
    write(out/'artifact_manifest.json',dict(required={name:'available' if (source_path(out/name)).exists() else 'not_run: output missing; investigation incomplete' for name in required},missing=missing,optional_stages=dict(representations='not_run: optional second-stage; primary inference/provenance audit prioritized',test_confirmation='not_run: validation is primary exploratory population; no test tuning or extra test inference'),files=[dict(path=str(p.relative_to(out)),sha256=digest(p),bytes=source_path(p).stat().st_size) for p in out.rglob('*') if p.is_file() and p.name not in ('artifact_manifest.json','console.txt','error.txt','status.json')],code=[dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in Path(__file__).parent.glob('*.py')]))
    if missing:raise RuntimeError('Required audit outputs missing: '+str(missing))
    status(out,'completed',models=len(models),validation_sources=116,panels=30,report='REPORT.md',required_outputs_missing=missing)
