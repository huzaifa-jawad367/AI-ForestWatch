# 54. Eight-model latest-protocol retraining — seed 42

[Live results](55-eight-model-latest-retraining-results.md) · [Previous checkpoint-retention audit](52-validation-accuracy-checkpoint-audit.md)

Requested 2026-11-07. Eight fresh runs train serially on the frozen 929/116/117 source split. No previous trained checkpoint is reused. Maximum/full duration is 60 reporting epochs × 465 updates = 27,900 updates per model; early stopping is disabled, following the latest paired full-training protocol. Each update contains 32 crops. Random-16 source sampling cycles stream across batches; A1 image/mask flips share coordinates and seeds across every job.

| Job | Input channels | Latest architecture/recipe |
| --- | --- | --- |
| unet-ms-s42 | 18 | AdamW 3e-4 / WD 1e-4 / cosine 60 epochs / clip 0.5 / dropout 0.6; Vanilla UNet |
| unet-se-ms-s42 | 18 | AdamW 3e-4 / WD 1e-4 / cosine 60 epochs / clip 0.5 / dropout 0.6; encoder-only SE |
| unet-mff-se-ms-s42 | 18 | AdamW 3e-4 / WD 1e-4 / cosine 60 epochs / clip 0.5 / dropout 0.6; full-width MFF skips and encoder-only SE |
| segformer-b3-ms-s42 | 18 | MiT-B3 ImageNet encoder, fresh decoder; encoder LR 2e-5, decoder LR 2e-4; WD .01 except norm/bias 0; 5% warmup/poly over 27,900 steps; clip 0.5; RGB-preserving MS projection |
| unet-rgb-s42 | 3 | AdamW 3e-4 / WD 1e-4 / cosine 60 epochs / clip 0.5 / dropout 0.6; Vanilla UNet |
| unet-se-rgb-s42 | 3 | AdamW 3e-4 / WD 1e-4 / cosine 60 epochs / clip 0.5 / dropout 0.6; encoder-only SE |
| unet-mff-se-rgb-s42 | 3 | AdamW 3e-4 / WD 1e-4 / cosine 60 epochs / clip 0.5 / dropout 0.6; full-width MFF skips and encoder-only SE |
| segformer-b3-rgb-s42 | 3 | MiT-B3 ImageNet encoder, fresh decoder; encoder LR 2e-5, decoder LR 2e-4; WD .01 except norm/bias 0; 5% warmup/poly over 27,900 steps; clip 1.0; pretrained RGB projection |

## Recipe provenance and limitations

UNet changes follow the full-width, encoder-SE-matched paired audit. Vanilla, SE and MFF+SE share every compatible canonical initial tensor within each modality, with compatible canonical tensors also shared across RGB/MS. This does not force incompatible input projections or SE/MFF-only parameters to match. SegFormer uses the validation-ranked RGB `refine-clip1` recipe and MS `ms-rgb-preserve` recipe from the preceding search. The RGB clip differs intentionally (1.0 versus MS 0.5); this is a comparison of documented latest recipes, not a pure architecture-only or channel-only ablation. Choices do not use test performance.

All retain corrected W1 focal gamma 2 and weights [10, 16.015226643744583], training-fitted normalization, clip 10, masked unknown labels, FP32 and fixed threshold 0.5. No new augmentation, loss search, residual fusion or identity gates are added. Model69 is excluded.

## Checkpoints, metrics and resume

### Scheduled post-training oracle analysis

The independent follow-up waits for completion of all eight full training runs and their fixed-policy prediction maps. It then computes the eight-model perfect-selector oracle on validation and test, with pooled global and filename-region metrics, separately for minimum-validation-loss and maximum-validation-accuracy checkpoints. Individual models, fixed majority voting and uniform probability averaging provide inference-time comparisons. No test metric selects checkpoints or parameters. The test oracle uses ground truth and remains a non-deployable diagnostic. [Oracle schedule and results](56-eight-model-oracle-and-regional-analysis.md).

Retain minimum-validation-loss, maximum-validation-accuracy, maximum-Forest-IoU, maximum-mIoU and resumable last checkpoints. Strict improvement retains the earliest checkpoint on ties. All validation uses 116 complete source tiles, four nonoverlapping quadrants each. TensorBoard logs train/validation per-class metrics, losses and gaps. CSVs contain update counts, crop exposure, per-source counts, runtime and LR.

Both minimum-loss and maximum-accuracy policies receive fixed-checkpoint validation/test reports and full-source probability caches only after all eight training runs finish. Test evaluation covers 117 tiles/468 quadrants; it does not choose a recipe, policy, threshold or ensemble. The existing test collection has been examined before, so results are descriptive. No fusion/gating model or distillation is trained by this queue.

Resume explicitly restores scheduler state alongside model, optimizer, RNG and sampler. The SegFormer validation-hold flag is transient and excluded from scheduler state; it is cleared on restore. Successful resume checks compare uninterrupted versus resumed weights, sampler position, optimizer LR and scheduler count in isolated two-step smokes.

[Pinned plan](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/plan.json) · [Run artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107)

```powershell
.venv\Scripts\python.exe Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/fusion-retrain-s42-latest-20261107/run_suite.py queue
```
