"""Report verified pipeline behavior separately from causal hypotheses."""
from .common import *


from Docs.document_paths import source_path

def report(out):
    gradients=csvread(out/'pipeline_gradient_flow.csv')
    branches=csvread(out/'pipeline_branch_sensitivity.csv')
    decoders=csvread(out/'pipeline_decoder_sensitivity.csv')
    if not (gradients and branches and decoders):return []
    originals={r['model_id']:r for r in csvread(out/'global_metrics.csv')}
    for r in branches+decoders:
        assert int(r['valid_pixels'])==5707718
        if r['zeroed_branch']=='baseline':
            for k in ('accuracy','recall_forest','iou_forest'):
                assert abs(float(r[k])-float(originals[r['model_id']][k]))<1e-12
    assert all(r['finite']=='True' and int(r['tensors_with_grad'])==int(r['tensors']) and float(r['grad_l2'])>0 for r in gradients)
    lines=['# Training-pipeline audit','',
    '## Assessment','',
    '**There are design and comparison weaknesses worth addressing, but no demonstrated loss/label/gradient bug explaining the architecture plateau.** A new validation diagnostic shows almost no dependence on the deepest MFF skip at the selected checkpoints across all three original MS seeds. The shallow fusion path is active and important. This is a concrete lead, not proof of the cause or a guaranteed architecture improvement.','',
    'Scope: actual Experiment B UNet/SE/MFF+SE and RGB/SegFormer runners, saved resolved configs/checkpoints, training telemetry, and validation-only inference diagnostics. No training updates, checkpoint overwrites, test tuning, or additional training runs were performed. Temporary train-mode forward/backward checks alter only disposable in-memory model copies.','',
    '## 1. Strongest new finding: the deepest MFF skip contributes almost nothing','',
    'For each selected MS MFF+SE checkpoint, run the complete 116-source validation set normally, then replace only `mff4` output with zeros. Keep weights, preprocessing, source order and threshold fixed. Baseline scores reproduce the existing audit.','',
    '| Seed | Zeroed branch | Changed predictions / 5,707,718 | Forest IoU before (%) | Forest IoU after (%) | Maximum probability change |',
    '| --- | --- | --- | --- | --- | --- |']
    for r in branches:
        if r['zeroed_branch']=='baseline':continue
        baseline=next(b for b in branches if b['model_id']==r['model_id'] and b['zeroed_branch']=='baseline')
        seed=r['model_id'].rsplit('s',1)[-1]
        lines.append(f"| {seed} | {r['zeroed_branch']} | {int(r['changed_predictions']):,} | {100*float(baseline['iou_forest']):.5f} | {100*float(r['iou_forest']):.5f} | {float(r['max_abs_probability_delta']):.8f} |")
    lines+=['',
    'The `mff1` row is a positive sensitivity control: zeroing the shallowest fusion output changes about 1.47 million predictions and drops Forest IoU from 54.29% to 10.87%. MFF is connected and used; its four output scales are not equally influential. In a separate train-mode backward check, all 16 parameter tensors in each MFF block received finite gradients, but `mff4` gradient L2 was about 1.34e-7 on that batch versus 0.0413 for `mff1`. That batch contained eight Abbottabad training sources; the full-validation sensitivity above provides the broader evidence.','',
    '### Does Vanilla also ignore depth?','',
    'Zero the entire `decoder_4` output (the first/deepest decoder stage), which removes more information than zeroing only `mff4`.','',
    '| Seed-42 model | Changed predictions (%) | Forest IoU before (%) | Forest IoU after (%) |',
    '| --- | --- | --- | --- |']
    for r in decoders:
        if r['zeroed_branch']!='decoder_4':continue
        b=next(b for b in decoders if b['model_id']==r['model_id'] and b['zeroed_branch']=='baseline')
        lines.append(f"| {r['model_id']} | {100*int(r['changed_predictions'])/int(r['valid_pixels']):.3f} | {100*float(b['iou_forest']):.3f} | {100*float(r['iou_forest']):.3f} |")
    lines+=['',
    '**Interpretation:** MFF+SE uses less of this deepest decoder route at these checkpoints. It can still use deep encoder information through `mff1`, `mff2` and `mff3`, since each fuses all encoder stages. This does not prove that all deep features are unused, that the path was unused throughout training, or that a disconnection exists. Zeroing features is a sensitivity diagnostic, not a proposal to select a pruned model from validation. Possible explanations include redundant routes, attenuation, learned reliance on local spectral/texture cues, and crop/context constraints. None is established by this diagnostic alone.','',
    '[Branch sensitivity CSV](pipeline_branch_sensitivity.csv) · [Decoder sensitivity CSV](pipeline_decoder_sensitivity.csv) · [Gradient-flow CSV](pipeline_gradient_flow.csv)','',
    '## 2. Architecture comparisons change more than the named block','',
    '- Stock MFF replaces the original skips with fused outputs of width **64/64/64/64**, versus Vanilla **64/128/256/512**. This compresses deeper skips by 2x, 4x and 8x and also changes decoder input dimensions. The fusion route is randomly initialized and replaces rather than preserves the original skip. See [UNet implementation](../../../model/models/unet.py), lines 148-166.','- SE-only uses encoder SE; stock MFF+SE uses encoder **and decoder** SE. These do not isolate the marginal contribution of adding MFF to the same SE architecture. See the saved model configs and `se_flags` defaults.','- SE uses sigmoid gates without identity initialization. Measured mean gates are near 0.5 on several stages; they are not globally all-zero. Feature attenuation is plausible, but subsequent BatchNorm and learned rescaling mean that multiplying all gate means is not a valid estimate of end-to-end attenuation.','',
    '**Counterevidence already available:** prior seed-42 controls restored full skip widths and matched encoder-only SE placement. Their validation Forest IoUs were Vanilla 54.666%, SE 54.321%, full-width MFF 54.471%, and full-width MFF+SE 54.536%. Residual fusion and identity-SE variants also failed to produce a convincing gain. These design confounds are real, but correcting them has not already solved the problem. The controls are single-seed exploratory results.','',
    '[Earlier controlled factorial and negative trials](../../../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/REPORT.md)','',
    '## 3. Same seed does not mean identical minibatches or shared initialization','',
    '`EpochCropSampler` uses an independent NumPy seed for coordinate choices, which is good. Its shuffle uses `RandomSampler(self.plan)` without a dedicated generator. Model construction consumes the global CPU Torch RNG before that sampler is first iterated. Adding modules changes that RNG state, so the same numerical seed does not keep crop ordering and resulting BatchNorm updates identical across architectures.','',
    'A fresh construction check confirms different subsequent RandomSampler orders and different hashes for shared randomly initialized layers such as `encoder_2.conv2` and the output head. The first encoder convolutions and reused VGG layers do match in this check. This is a reproducible design weakness in a paired comparison; it does not invalidate independent multi-seed architecture comparisons or prove a systematic disadvantage to MFF.','',
    '**For the next controlled comparison:** give coordinate sampling, shuffle, and augmentation separate explicit generators; copy compatible shared weights from a canonical initial state by name/shape; log first-batch/source-coordinate hashes. Retain the old runs as old-protocol evidence.','',
    '[Initialization and shuffle evidence](pipeline_initialization_pairing.json) · [Sampler implementation](../../../Ablations/Sampling-Strategy/sampling.py)','',
    '## 4. Early stopping can end runs before substantial LR decay','',
    'The original UNet family uses cosine decay over 60 epochs, with patience 10 on validation focal loss. This is implemented consistently; it is not a broken scheduler. However, architecture-dependent early stopping yields different amounts of exposure to the low-LR part of the schedule.','',
    '| Original MS seed-42 model | Completed validation epoch at stop | Approximate LR during final logged updates | Fraction of initial LR |',
    '| --- | --- | --- | --- |',
    '| Vanilla | 34 | 1.27e-4 | 42% |',
    '| SE | 23 | 2.11e-4 | 70% |',
    '| MFF+SE | 18 | 2.45e-4 | 82% |','',
    'Thus the MFF+SE run ends while its LR is still high relative to its own schedule. This leaves slower convergence a plausible alternative to an architecture ceiling. It does not show that extending training would improve validation. Logged rows can include an interrupted tail after the last complete validation/checkpoint; the telemetry CSV reports logged rows, not a replacement authoritative optimizer budget.','',
    'For SegFormer, the runner explicitly exposes 465 batches per full epoch, uses 27,900 scheduler steps and 1,395 warmup steps, and prevents an additional scheduler step at validation. The dense-loader-length scheduler bug is not present in this runner.','',
    '## 5. Loss, labels, gradients, masking and evaluation checks','',
    '| Check | Finding |',
    '| --- | --- |',
    '| Focal objective | Live check agrees with explicit `-w[y]*(1-p[y])^2*log(p[y]) / sum(w[y])` over valid pixels. Raw logits reach the criterion. |',
    '| Labels | Source 0 ignored; 1 becomes non-forest 0; 2 becomes forest 1. No reversed-class or unknown-as-background bug found on the corrected path. |',
    '| Gradient flow | Checked encoder/head, SE-containing blocks, all four MFF blocks, and SegFormer decoder have finite nonzero group gradients. No evidence of accidental freezing/detachment. A group check does not certify every scalar parameter or every training step. |',
    '| Clipping | Original nine MS UNet telemetry shows clipping on about 1.4-3.3% of logged updates. This does not support clipping suppressing nearly all learning. SegFormer clips about 22-27%, so identical clip thresholds have different effects. |',
    '| Validation mode | Full validation uses `eval()` plus `inference_mode()`, restores train mode and RNG, pools all labelled pixels, and reconstructs four quadrants per source. Existing scores reproduce. |',
    '| Normalization | Fitted on training sources only, loaded using split/stat hashes; config validator forbids simultaneous model-side normalization. Label-dependent statistics fitting does not mask inference inputs using ground truth. |',
    '| Optimizer | Trainable model parameters go to AdamW; no missing MFF parameter group found. Common LR/weight decay applies to pretrained layers, fresh layers, gates, biases and normalization parameters. This is simple but may be suboptimal for transfer learning. |',
    '| Class weights | Larger runs retain frozen small-protocol W1 weights [10, 16.0152]. They are not newly derived from the larger pixel population; this is deliberate protocol reuse, not proof of a loss bug. |','',
    '[Live checks](pipeline_live_checks.json) · [Optimizer telemetry summary](pipeline_optimizer_audit.csv)','',
    '## 6. The larger-data plateau is not the same as severe small-data overfitting','',
    'At the selected seed-42 checkpoints, recomputed **evaluation-mode training** metrics on all 929 complete sources are:','',
    '| Model | Train Forest F1 (%) | Validation Forest F1 (%) | Train minus val (percentage points) |',
    '| --- | --- | --- | --- |']
    for r in csvread(EXP/'diagnostics/train_eval.csv'):
        if r['seed']=='42' and r['policy']=='best_val_loss':
            lines.append(f"| {r['run_id']} | {100*float(r['f1_forest']):.3f} | {100*float(r['validation_f1_forest']):.3f} | {100*float(r['gap_f1']):.3f} |")
    lines+=['',
    'Small overall gaps do not rule out region-specific failures, crop-position effects, underfitting, or overfitting late in training. They do undermine treating every current result as extreme memorization. Training-mode augmented minibatch metrics are not directly comparable to fixed validation metrics because dropout, BatchNorm behavior, coordinates and augmentation differ.','',
    '## 7. Selection and input/evaluation design can obscure the desired gain','',
    '- **Selection objective:** minimum weighted focal loss is not maximum Forest recall or IoU. Saved alternative validation policies improve seed-42 Vanilla IoU from 54.666% to 54.904% and MFF+SE from 54.291% to 54.417%; MFF+SE still trails Vanilla. There is no evidence here of a large hidden gain caused solely by choosing the wrong saved policy. Keep the existing frozen criterion when interpreting these runs.','- **Pretraining is partial:** UNet encoder stage 1 is randomly initialized even for RGB; only selected deeper VGG11 convolutions are reused, with fresh BatchNorm/other convolutions/decoder. It is not an intact pretrained encoder. SegFormer RGB does retain its pretrained first projection; MS reinitializes its incompatible input projection; both use a fresh segmentation decoder. Neither comparison establishes the performance of a fully pretrained segmentation model.','- **Input normalization:** frozen dataset channel statistics are used for RGB too, rather than the encoder pretraining recipe. This is not a demonstrated error, but it limits interpretation of “RGB pretrained.”','- **Augmentation:** A1 is repeated paired horizontal/vertical flips, equivalent to four orientation outcomes. There are no 90-degree rotations or spectral changes in A1; image/mask alignment is preserved. D4/spectral follow-ups already exist and did not give a convincing gain.','- **Sampling/context:** Random-16 requires only one known pixel per crop and samples each source equally. It does not balance regions, forest coverage or valid-pixel support. A 128-pixel crop provides limited context; center pixels are sampled much more often than tile edges. These are plausible constraints, not demonstrated causes of the architecture ordering.','- **Stride-8 reporting:** historical starts 0..120 omit the final eight rows/columns and repeatedly count central pixels; changing to this scoring scheme improves some numbers without improving the model. Complete-tile and overlap-weighted results must stay labelled separately.','- **Provenance:** earlier cross-collection eval had leakage. The frozen larger split does not share identical source content across its own train/val/test, but geographical/temporal independence and label validity remain partly unresolved. Test comparisons are descriptive and must not select this audit’s next model.','',
    '## 8. Prioritized next steps','',
    '1. **Make the comparison reproducible at the minibatch level.** Separate sampler/augmentation RNGs and align shared initialization. Use the already implemented full-width, matched-SE-placement factorial for the next comparison; do not silently change old runs.','2. **Test one mechanism: whether useful deep context is being bypassed.** Prespecify a paired Vanilla/MFF+SE diagnostic with equal optimizer budgets and identical LR timing, monitor per-branch gradients/sensitivity, and allow both to reach the same LR stage before an early-stop decision. Preserve direct skips. This bundles a follow-up design to investigate the measured mechanism, not an already validated recipe; do not promise an MFF win.','3. **Resolve the remaining data/transfer limits before another broad search.** Continue the existing regional imagery/label provenance investigation and document exact pretraining/input preprocessing. Choose a single intervention from that evidence. Avoid optimizing architecture choices against the already reused test results.','',
    '**Conclusion:** the most useful new lead is weak use of the deepest MFF/decoder route, combined with imperfect architecture pairing and early stopping before comparable LR decay. Existing full-width/identity/augmentation controls prevent claiming these are sufficient explanations. The current evidence supports a shared performance plateau with regional failures, not a proven irreducible ceiling and not a confirmed fatal training-code bug.','',
    '## Reproduce','',
    '```powershell',
    '.venv\\Scripts\\python.exe -m analysis.unified_failure_audit.pipeline_audit',
    '.venv\\Scripts\\python.exe -m analysis.unified_failure_audit.pipeline_branch_check',
    '.venv\\Scripts\\python.exe -m analysis.unified_failure_audit.pipeline_branch_check --decoder',
    '.venv\\Scripts\\python.exe -m analysis.unified_failure_audit.unified_audit report --config analysis/unified_failure_audit/20261018T204448Z/config_resolved.yaml',
    '```','']
    index=lines.index('## 6. The larger-data plateau is not the same as severe small-data overfitting')
    lines[index:index]=['**Dropout caution:** 0.6 is a strong regularizer and interacts with BatchNorm in the deep path, but the completed controlled dropout-0.2 MFF+SE follow-up did not improve validation Forest IoU (53.86% versus 54.29% at dropout 0.6). Lower dropout alone is not a supported fix.','']
    document='\n'.join(lines)
    import re
    for link in re.findall(r'\]\(([^)]+)\)',document):
        assert (source_path(out/link.split('#')[0])).exists(),link
    (out/'TRAINING_PIPELINE_AUDIT.md').write_text(document,encoding='utf-8')
    write(out/'pipeline_audit_checks.json',dict(status='passed',baseline_validation_metrics_reproduced=True,
        all_checked_gradient_groups_finite_and_nonzero=True,all_audit_document_links_exist=True,
        validation_valid_pixels=5707718,training_updates=0))
    return ['## Training-pipeline audit','',
            '**New finding:** zeroing the deepest MFF skip changes 0, 0 and 2 of 5,707,718 labelled validation predictions across seeds 123, 2024 and 42. The shallow MFF path is active and important. No focal-loss/class-order/gradient disconnection bug was found. Architecture comparison confounds, architecture-dependent shuffle/initialization and early stopping before comparable LR decay remain concrete design concerns. Earlier full-width/identity controls did not resolve the plateau.','',
            '**The larger-data runs also have small evaluation-mode train/validation gaps at their selected checkpoints**, so the current plateau should not automatically be described as severe memorization.','',
            '[Full training-pipeline audit, measurements, limits and prioritized next steps](TRAINING_PIPELINE_AUDIT.md).','',
            '[Authorized seed-42 paired full-60-epoch follow-up: live report](../../../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/REPORT.md). The new runs use shared compatible initialization, identical batch/augmentation streams, full-width fusion, encoder-only SE and no early stopping; trajectory branch diagnostics accompany the comparison.','',
            '[Adaptive continuation: monitoring, completed-pair analysis and validation-driven follow-up experiments](../../../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/FOLLOWUP_ANALYSIS.md).','']
