# 34. Complete MFF+SE improvement investigation

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](33-mff-se-investigation-conclusion.md) · [Next](35-rgb-ms-and-segformer-b3-results.md)

**Experiment period:** 2026-10-17–18. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/REPORT.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/REPORT.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Full-width fusion, matched SE placement, residual/identity variants, D4 and the physically linked spectral pilots did not produce a qualifying replicated MFF+SE gain. The retained negative results constrain these particular implementations and recipes.

RGB/MS reproduction and the unified failure audit followed. Repeated validation reuse and single-seed pilots limit causal or significance claims; the experiments do not establish an irreducible ceiling.

## Recorded protocol, results and evidence

## MFF+SE architecture improvement investigation

Status: completed_without_qualifying_gain. Current stage: serial candidate bundle finished.

This is a linked continuation of [Experiment B](22-leakfree-experiment-b-results.md). The source split is frozen at 929 training, 116 validation, and 117 test tiles. All new selection uses training and validation information; no new test predictions are used. Original data, prior results, and checkpoints are preserved.

### Decision rules

- Primary checkpoint: minimum complete-validation W1 focal loss; fixed threshold 0.50 for the architecture comparison.
- Report Forest precision, recall, F1, IoU, nonforest metrics, mIoU, loss, training evaluation, regional diagnostics, steps, runtime, and convergence curves.
- A promising architecture candidate must improve mean validation Forest IoU by at least 0.005 over paired Vanilla seeds 42, 123, and 2024, win on at least two seeds, avoid a mean mIoU decline, avoid a mean Forest recall decline greater than 0.01, and avoid a mean validation-loss increase greater than 0.002. These are screening criteria, not a statistical significance claim.
- If an augmentation or sampling change is tested, Vanilla receives that same intervention as a paired control. Improvements shared by both architectures do not establish an MFF+SE advantage.
- Validation PR thresholds are descriptive operating-point diagnostics and remain separate from the fixed-threshold architecture criterion.
- Multiple adaptive trials reuse this validation split. Any result is exploratory; seed replication does not remove validation-set selection bias.

### Serial workflow

1. Audit Karak and Hangu source rasters, masks, preprocessing, split membership, and appearance against Kohistan controls; document metadata gaps and inspect panels.
2. Fit eight fixed training tiles with augmentation and dropout disabled, comparing Vanilla and the existing MFF+SE. Inspect per-module gradients and train/evaluation behavior.
3. Analyze existing validation PR curves globally and by filename region group.
4. Isolate MFF with original skip widths and aligned SE placement, retaining the frozen optimizer, LR, batch, regularization, sampling, and checkpoint policy. Preserve all failed and negative trials.
5. Iterate on evidence: test preservation of the original skip path and SE initialization if appropriate; test one augmentation intervention with a paired Vanilla control if the audit supports it. Replicate the strongest qualifying candidate on seeds 123 and 2024.

No improvement is guaranteed. Negative results and unresolved source-label provenance will be reported explicitly.


### Source, mask, and regional audit

All original files and the frozen split are unchanged. The generator in `base/datagen.py` resizes the label array to imagery dimensions using nearest-neighbor interpolation; it does not verify or reproject geospatial transforms. The historical generator references `GroundTruth/{region}_2015.tif`, which is not present in this workspace. Available `fnf_self` files are therefore treated as unverified references, not automatically as training ground truth.

Metadata confirm mismatched available FNF origins for Karak/Hangu and matching origins for Kohistan. This finding does not by itself establish that the actual pickle masks were misregistered. Pixel provenance attempts and metadata limitations are recorded below. Exact acquisition dates cannot be established from the year in a filename; no seasonal alignment is claimed.

| Region | Split | Sources | Mean Forest F1 across seeds | Mean Forest recall |
| --- | --- | ---: | ---: | ---: |
| karak | train | 52 | 0.6621 | 0.5884 |
| karak | val | 6 | 0.1456 | 0.0854 |
| hangu | train | 31 | 0.3490 | 0.4399 |
| hangu | val | 6 | 0.2793 | 0.4050 |
| kohat | train | 65 | 0.5557 | 0.5225 |
| kohat | val | 10 | 0.4593 | 0.4084 |
| kohistan | train | 148 | 0.8059 | 0.8642 |
| kohistan | val | 21 | 0.8150 | 0.8884 |

Spectral snowlike/bright/dark measures are heuristics, not validated QA flags or proof of label errors. Unknown-mask text is excluded from supervised metrics. Karak has a large within-prefix train/validation gap; Hangu has low fitting scores on both populations. Filename groups are not verified independent geographic holdouts.

[Source metadata](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/source_metadata.json), [pixel provenance](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/source_pixel_provenance.json), [regional metrics](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/regional_metrics.csv), [spectral proxies](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/spectral_proxies.csv), [audit selection](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/selected_sources.csv).

![Audit examples 1](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_1.png)

![Audit examples 2](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_2.png)

![Audit examples 3](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_3.png)

![Audit examples 4](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_4.png)

![Audit examples 5](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_5.png)

![Audit examples 6](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_6.png)

![Audit examples 7](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_7.png)

![Audit examples 8](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/panels_8.png)


### Source provenance follow-up

An expanded search checked non-grid crop offsets using radiometric anchors and full 11-band tile matching. 0 of 24 inspected pickles could be matched to the currently available regional TIFFs. A failed match is not proof of wrong imagery: the original preparation may have used different composites, resampling, clipping, or padding. Those transformations are not recorded per pickle.

| Available FNF file | Finite pixels | Finite values |
| --- | ---: | --- |
| karak | 0.00% | [] |
| hangu | 0.00% | [] |
| kohistan | 100.00% | [0.0, 1.0] |

The Karak/Hangu FNF references with no finite pixels cannot serve as verified ground-truth sources. The historical generator points to a separate `GroundTruth` directory that is absent. No training-label correction or geometric realignment is applied without verified source provenance. Acquisition dates and seasonal label agreement remain unresolved.

The per-class appearance audit gives forest NDVI means of 0.355 train / 0.316 validation for Karak, 0.415 / 0.410 for Hangu, and 0.343 / 0.373 for Kohistan. These averages do not establish a broad seasonal shift as the cause of failure. Snowlike spectral proxies are essentially absent among Karak/Hangu forest-labelled pixels, so bright display appearance alone must not be called snow.

[Refined pixel matching and finite-value audit](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/audit/refined_source_provenance.json).



### Tiny-data fitting diagnostic

Eight training-only source tiles (two Karak, two Hangu, four Kohistan), evaluated as 32 fixed nonoverlapping crops. No augmentation, dropout 0, AdamW weight decay 0, LR 3e-4, no scheduler, W1 focal loss, clipping 0.5, FP32. This is an intentional fitting diagnostic, not a protocol performance ablation. Success target: Forest IoU >= 0.97 within 1,500 full-batch updates. Success does not validate label correctness.

| Model | Steps | Best training IoU | Final training F1 | Target reached |
| --- | ---: | ---: | ---: | --- |
| vanilla | 150 | 0.9835 | 0.9917 | True |
| stock-mffse | 100 | 0.9724 | 0.9860 | True |

![Tiny fitting curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny-fit/curves.png)

[Selected training sources](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny_sources.json), [fitting summary](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/tiny-fit/summary.json). Per-module gradients and actual weight changes are retained.


### Validation precision-recall trade-offs

Thresholds 0.01 through 0.99 are explored on validation only. Optimized operating points reuse the validation set and are descriptive. They do not replace the fixed 0.50 architecture comparison or the minimum-loss checkpoint rule. No test data are evaluated.

| Run | Group | F1 at 0.50 | Best validation F1 | Threshold | Precision at recall >= 0.80 |
| --- | --- | ---: | ---: | ---: | ---: |
| vanilla-unet-ms-s42 | all | 0.7069 | 0.7071 | 0.51 | 0.6204 |
| vanilla-unet-ms-s42 | karak | 0.1539 | 0.4358 | 0.29 | 0.2950 |
| vanilla-unet-ms-s42 | hangu | 0.2677 | 0.2699 | 0.49 | 0.1156 |
| vanilla-unet-ms-s42 | kohistan | 0.8119 | 0.8139 | 0.52 | 0.7937 |
| unet-se-ms-s42 | all | 0.7040 | 0.7040 | 0.50 | 0.6178 |
| unet-se-ms-s42 | karak | 0.1695 | 0.4291 | 0.36 | 0.2683 |
| unet-se-ms-s42 | hangu | 0.2783 | 0.2790 | 0.51 | 0.1396 |
| unet-se-ms-s42 | kohistan | 0.8188 | 0.8195 | 0.51 | 0.7998 |
| unet-mff-se-ms-s42 | all | 0.7037 | 0.7037 | 0.50 | 0.6133 |
| unet-mff-se-ms-s42 | karak | 0.1406 | 0.5059 | 0.27 | 0.3645 |
| unet-mff-se-ms-s42 | hangu | 0.2863 | 0.3147 | 0.46 | 0.1416 |
| unet-mff-se-ms-s42 | kohistan | 0.8123 | 0.8143 | 0.47 | 0.7933 |

![Validation PR curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/pr/validation_pr.png)

[All seed and group operating points](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/architecture-improvement/pr/operating_points.csv). The circles mark threshold 0.50.

#### Means across three seeds

| Architecture | Group | F1 at 0.50 | Mean best validation F1 | Mean precision at recall >= 0.80 |
| --- | --- | ---: | ---: | ---: |
| UNet | all | 0.7057 | 0.7063 | 0.6191 |
| UNet | karak | 0.1456 | 0.4166 | 0.2654 |
| UNet | hangu | 0.2793 | 0.2978 | 0.1207 |
| UNet | kohistan | 0.8150 | 0.8163 | 0.7967 |
| UNetSE | all | 0.7044 | 0.7045 | 0.6187 |
| UNetSE | karak | 0.1855 | 0.4517 | 0.3010 |
| UNetSE | hangu | 0.2905 | 0.2948 | 0.1346 |
| UNetSE | kohistan | 0.8174 | 0.8181 | 0.7975 |
| UNetMFFSE | all | 0.7035 | 0.7040 | 0.6131 |
| UNetMFFSE | karak | 0.2016 | 0.4912 | 0.3500 |
| UNetMFFSE | hangu | 0.3103 | 0.3203 | 0.1409 |
| UNetMFFSE | kohistan | 0.8152 | 0.8162 | 0.7964 |

MFF+SE has a repeatable local ranking advantage in Karak under these descriptive validation operating points, while global PR performance is nearly tied. The local finding is not substituted for the prespecified global architecture-success criterion. Group-specific thresholds are estimated from the same small validation groups and are not independently validated.



### Iteration decision log

- 2026-10-18T00:42:06.974226+00:00: Run compact-mff-encse seed 42: Align SE placement with the existing encoder-SE control; preserve the current compact fused widths. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T02:01:39.668019+00:00: Observed compact-mff-encse-s42: validation loss 0.099603, Forest IoU 0.5421 (delta vs original paired Vanilla -0.0045), recall 0.7201; selected epoch 22.0.
- 2026-10-18T02:01:39.677815+00:00: Run full-mff-encse seed 42: Restore original skip widths, changing only fusion output capacity from the matched compact encoder-SE variant. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T03:08:11.920657+00:00: Observed full-mff-encse-s42: validation loss 0.100674, Forest IoU 0.5454 (delta vs original paired Vanilla -0.0013), recall 0.7598; selected epoch 14.0.
- 2026-10-18T03:08:11.928007+00:00: Run full-mff-only seed 42: Complete the Vanilla/SE/MFF/MFF+SE factorial at full original skip widths and matched SE placement. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T04:42:45.183380+00:00: Observed full-mff-only-s42: validation loss 0.100854, Forest IoU 0.5447 (delta vs original paired Vanilla -0.0020), recall 0.7596; selected epoch 25.0.

### Matched-placement, full-width MFF/SE factorial (seed 42)

All use the same frozen protocol. Original skip widths are retained. SE, when enabled, is in the encoder only. Existing Vanilla and encoder-SE results are reused.

| Modules | Validation Forest IoU |
| --- | ---: |
| Neither | 0.54666 |
| Encoder SE only | 0.54321 |
| Full-width MFF only | 0.54471 |
| Full-width MFF + encoder SE | 0.54536 |

MFF effect without SE: -0.00196; MFF effect with SE: +0.00215; SE effect without MFF: -0.00346; SE effect with MFF: +0.00065. Interaction: +0.00411. Single-seed contrasts remain exploratory.

- 2026-10-18T04:42:45.197783+00:00: Run residual-mff-encse seed 42: Preserve each original skip and learn an initially zero-scaled fused residual, instead of replacing the skip. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T06:01:47.948036+00:00: Observed residual-mff-encse-s42: validation loss 0.100499, Forest IoU 0.5436 (delta vs original paired Vanilla -0.0031), recall 0.7465; selected epoch 18.0.
- 2026-10-18T06:01:47.954422+00:00: Run residual-mff-identityse seed 42: Initialize encoder SE at identity to preserve feature magnitudes while the residual fusion path learns. Augmentation A1; primary checkpoint remains minimum validation loss.
- 2026-10-18T07:14:50.467515+00:00: Observed residual-mff-identityse-s42: validation loss 0.101319, Forest IoU 0.5455 (delta vs original paired Vanilla -0.0012), recall 0.7807; selected epoch 16.0.
- 2026-10-18T07:14:50.474501+00:00: No replicated architecture gain yet. Test D4 on the strongest MFF+SE pilot with a paired Vanilla control; keep all other settings fixed. This tests transfer under transformed training inputs, not a new checkpoint policy.
- 2026-10-18T07:14:50.481132+00:00: Run vanilla-d4 seed 42: Paired Vanilla control for the same generalization intervention. Augmentation D4; primary checkpoint remains minimum validation loss.
- 2026-10-18T08:23:53.103858+00:00: Observed vanilla-d4-s42: validation loss 0.100944, Forest IoU 0.5462 (delta vs original paired Vanilla -0.0005), recall 0.7577; selected epoch 24.0.
- 2026-10-18T08:23:53.111311+00:00: Run residual-mff-identityse-d4 seed 42: Test additional paired rotations preserving all channels and labels. Augmentation D4; primary checkpoint remains minimum validation loss.
- 2026-10-18T09:42:55.711489+00:00: Observed residual-mff-identityse-d4-s42: validation loss 0.100988, Forest IoU 0.5441 (delta vs original paired Vanilla -0.0026), recall 0.7807; selected epoch 17.0.
- 2026-10-18T09:42:55.718971+00:00: No replicated architecture gain yet. Test spectral on the strongest MFF+SE pilot with a paired Vanilla control; keep all other settings fixed. This tests transfer under transformed training inputs, not a new checkpoint policy.
- 2026-10-18T09:42:55.725959+00:00: Run vanilla-spectral seed 42: Paired Vanilla control for the same generalization intervention. Augmentation spectral; primary checkpoint remains minimum validation loss.
- 2026-10-18T11:20:41.659436+00:00: Observed vanilla-spectral-s42: validation loss 0.099861, Forest IoU 0.5453 (delta vs original paired Vanilla -0.0014), recall 0.7739; selected epoch 35.0.
- 2026-10-18T11:20:41.668798+00:00: Run residual-mff-identityse-spectral seed 42: Perturb raw reflectance bands mildly, retain thermal bands, and recompute derived indices before frozen normalization; test appearance robustness. Augmentation spectral; primary checkpoint remains minimum validation loss.
- 2026-10-18T12:31:13.868544+00:00: Observed residual-mff-identityse-spectral-s42: validation loss 0.101266, Forest IoU 0.5416 (delta vs original paired Vanilla -0.0050), recall 0.7369; selected epoch 14.0.


### Full-training iteration results

All checkpoints below use minimum validation focal loss. Architecture success is assessed at threshold 0.50.

| Trial | Seed | Best epoch | Stopped epoch | Val loss | Forest P | Forest R | Forest F1 | Forest IoU | mIoU | IoU delta vs paired Vanilla | Runtime min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| compact-mff-encse | 42 | 22.0000 | 32.0000 | 0.0996 | 0.6869 | 0.7201 | 0.7031 | 0.5421 | 0.6721 | -0.0045 | 78.5428 |
| full-mff-encse | 42 | 14.0000 | 24.0000 | 0.1007 | 0.6590 | 0.7598 | 0.7058 | 0.5454 | 0.6682 | -0.0013 | 65.1871 |
| full-mff-only | 42 | 25.0000 | 35.0000 | 0.1009 | 0.6581 | 0.7596 | 0.7053 | 0.5447 | 0.6676 | -0.0020 | 93.4801 |
| residual-mff-encse | 42 | 18.0000 | 28.0000 | 0.1005 | 0.6666 | 0.7465 | 0.7043 | 0.5436 | 0.6689 | -0.0031 | 77.5333 |
| residual-mff-identityse-d4 | 42 | 17.0000 | 27.0000 | 0.1010 | 0.6422 | 0.7807 | 0.7047 | 0.5441 | 0.6634 | -0.0026 | 77.5659 |
| residual-mff-identityse | 42 | 16.0000 | 26.0000 | 0.1013 | 0.6442 | 0.7807 | 0.7059 | 0.5455 | 0.6647 | -0.0012 | 71.8848 |
| residual-mff-identityse-spectral | 42 | 14.0000 | 24.0000 | 0.1013 | 0.6715 | 0.7369 | 0.7027 | 0.5416 | 0.6688 | -0.0050 | 69.3458 |
| vanilla-d4 | 42 | 24.0000 | 34.0000 | 0.1009 | 0.6618 | 0.7577 | 0.7065 | 0.5462 | 0.6693 | -0.0005 | 67.7967 |
| vanilla-spectral | 42 | 35.0000 | 45.0000 | 0.0999 | 0.6486 | 0.7739 | 0.7057 | 0.5453 | 0.6657 | -0.0014 | 96.7008 |


### Current conclusion

This controlled candidate bundle produced no improvement satisfying the prespecified three-seed criteria. The negative trials are retained. The data-source provenance gaps remain unresolved, and further validation reuse would increase selection bias. No improvement or irreducible ceiling is claimed. No new test evaluation was run.
