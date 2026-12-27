# 50. SegFormer optimization results and actual run status

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](49-segformer-optimization-runbook.md) · [Next](51-segformer-frozen-test-comparison.md)

**Experiment period:** 2026-10-21–22. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/REPORT.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/REPORT.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Thirteen 20-epoch screens completed. RGB reference subsequently reached 60 epochs, then the queue stopped at a scheduler consistency assertion. The promoted MS continuation and planned later refinements were not completed. The search itself used validation only.

The modest validation gains led to descriptive frozen-test reporting. Training budgets and the scheduler failure must be disclosed; a planned ten-hour window is not evidence every planned job ran.

## Recorded protocol, results and evidence

## SegFormer B3 — sequential optimization, 10-hour window

Goal: improve validation Forest IoU/F1 and mIoU using the frozen larger split. RGB is primary; MS transfer is a controlled secondary comparison. Seed 42. Trial selection used validation only. Subsequent descriptive test evaluation is documented separately.

### Previous completed SegFormer runs

| Run | Channels | Seed | Completed epochs | Selected epoch | Val loss | Forest recall | Forest IoU | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| segformerb3-ms-s42 | 18 | 42 | 15.0 | 5.0 | 0.10531 | 0.78679 | 0.53578 | 0.65445 |
| segformerb3-rgb-s123 | 3 | 123 | 14.0 | 4.0 | 0.10515 | 0.79807 | 0.54041 | 0.65684 |
| segformerb3-rgb-s42 | 3 | 42 | 12.0 | 2.0 | 0.10479 | 0.74905 | 0.53192 | 0.65763 |

These three share the larger 929/116/117 source split, Random-16/A1, 128 crops, batch 32, W1 focal gamma 2, fitted train normalization, clip 0.5, AdamW LR 6e-5/WD 0.01, 5% warmup over a 27,900-step poly schedule and patience 10. RGB seeds and modality/input projection differ; the MS first projection was random. All have a pretrained MiT-B3 encoder and a fresh segmentation decoder. No decoder LR multiplier or normalization/bias decay exclusion was used. They are not full 60-epoch runs. Historical test results are intentionally omitted from this search report.

Against UNet, the optimizer, schedule, native dropout, encoder pretraining and decoder differ; these are architecture-specific recipes, not an identical training recipe. Older small-data runs, if present, are a separate population and are not substituted for these larger-split results. Smoke tests and queued jobs are not completed experiments. [Historical provenance](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/historical_inventory.csv).

### Older saved SegFormer artifacts — different protocol

| Run | Channels | Trained checkpoint | Logged epochs | Selected val-loss epoch | Forest IoU there |
| --- | --- | --- | --- | --- | --- |
| matrix_fp32_seed042_20260919_045700 | 18 | False | 0 | — | — |
| matrix_fp32_seed042_20260919_045955 | 18 | False | 0 | — | — |
| segformer_rgb_s42 | 3 | True | 11 | 1 | 0.28867895159879403 |

The trained `segformer_rgb_s42` uses the small frozen split, dense stride-8 crop sampling/evaluation and a 141,600-step scheduler with 7,080 warmup steps. Its config has no recorded W1 override. Its scores are not directly comparable with the larger complete-tile validation set. The two legacy MS folders contain startup logs/configs with no trained checkpoint or validated epoch. [Older artifact provenance](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/older_saved_inventory.json).

### New controlled search

[Experiment plan and rationale](48-segformer-optimization-plan.md). Same split/labels, 128 crops, 32 samples, FP32, paired Random-16 coordinates and independent A1 seeds. Shared RGB initial weights are identical across trials; MS copies all compatible RGB tensors. No early stopping. Screens run 20 epochs (9,300 updates), with the original 60-epoch/27,900-step scheduler horizon retained. Promoted trials resume their own last checkpoint to epoch 60 without resetting optimizer, sampler or schedule.

Every trial saves minimum **common W1 validation focal loss** and Forest-IoU/mIoU checkpoints. The common W1 criterion stays fixed even when optimizing CE or equal weights, so raw different objectives are not compared. Trial ranking uses Forest IoU at the minimum-common-loss checkpoint, then mIoU, then lower common loss. Screening and 60-epoch results remain labelled separately.

| Trial | Modality | Epochs | Selected epoch | Common val focal | Forest P | Forest R | Forest F1 | Forest IoU | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ms-reference | MS | 20.00000 | 3.00000 | 0.10491 | 0.63634 | 0.75828 | 0.69198 | 0.52903 | 0.65323 |
| ms-rgb-preserve | MS | 20.00000 | 3.00000 | 0.10182 | 0.66997 | 0.73043 | 0.69890 | 0.53716 | 0.66577 |
| ms-transfer | MS | 20.00000 | 7.00000 | 0.10470 | 0.66234 | 0.72783 | 0.69354 | 0.53086 | 0.66045 |
| refine-ce | RGB | 20.00000 | 1.00000 | 0.16627 | 0.62771 | 0.75555 | 0.68572 | 0.52175 | 0.64682 |
| refine-clip1 | RGB | 20.00000 | 3.00000 | 0.10397 | 0.64471 | 0.75917 | 0.69728 | 0.53524 | 0.65893 |
| refine-imagenet | RGB | 20.00000 | 3.00000 | 0.10442 | 0.63848 | 0.75595 | 0.69226 | 0.52936 | 0.65398 |
| refine-wd1e3 | RGB | 20.00000 | 3.00000 | 0.10385 | 0.65863 | 0.74067 | 0.69724 | 0.53521 | 0.66219 |
| rgb-head10 | RGB | 20.00000 | 3.00000 | 0.10405 | 0.66129 | 0.72354 | 0.69102 | 0.52790 | 0.65850 |
| rgb-head3 | RGB | 20.00000 | 3.00000 | 0.10348 | 0.66168 | 0.73214 | 0.69513 | 0.53272 | 0.66140 |
| rgb-lr1e4 | RGB | 20.00000 | 3.00000 | 0.10362 | 0.65695 | 0.73886 | 0.69550 | 0.53316 | 0.66061 |
| rgb-lr2e5 | RGB | 20.00000 | 3.00000 | 0.10375 | 0.65378 | 0.74552 | 0.69664 | 0.53450 | 0.66067 |
| rgb-no-decay-norm | RGB | 20.00000 | 3.00000 | 0.10487 | 0.62312 | 0.78662 | 0.69539 | 0.53302 | 0.65184 |
| rgb-reference | RGB | 60.00000 | 3.00000 | 0.10452 | 0.65248 | 0.74632 | 0.69625 | 0.53404 | 0.66010 |

### Interpretation limits

This is adaptive single-seed validation tuning, not a confirmatory architecture comparison. Each one-factor refinement names its parent spec. Later rounds build on the selected parent; effects cannot all be attributed to a single globally fixed reference. A promising recipe needs replication and an untouched future holdout before a generalization claim. The existing test set is not used in this search.

[Queue/decision log](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/decisions.jsonl) · [Live status](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/suite_status.json) · [Comparison CSV](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/comparison.csv).

### Test comparison

[Test accuracy and per-class test metrics for all screened configurations](51-segformer-frozen-test-comparison.md). Checkpoints selected by minimum validation loss; test scores are reported separately.



## Supplementary saved figures

![curves](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/curves.png)
