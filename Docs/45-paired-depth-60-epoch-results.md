# 45. Paired Vanilla versus full-width MFF+SE results

[Chronology and current assessment](1-experiment-history-and-current-assessment.md) · [Previous](44-paired-depth-60-epoch-protocol.md) · [Next](46-paired-depth-monitoring-and-followup-plan.md)

**Experiment period:** 2026-10-20–21. **Documentation consolidation:** 2026-10-28.

**Original report:** `Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/REPORT.md`. [Experiment artifacts](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs). [Original source text](assets/report-sources/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/REPORT.txt).

This document preserves the historical report below. Plans and “running” language describe the report’s original stage; the retrospective conclusions distinguish completed, interrupted and superseded work. Metric fractions remain fractions unless a table explicitly says percent.

## Conclusion and influence on the next experiment

Both original paired models completed 60 epochs. MFF+SE crossed an illustrative IoU threshold earlier (epoch 14 versus 27), but Vanilla had the higher observed peak (0.54935 versus 0.54740). Minimum-loss selection still chose epochs 28 and 13, even under offline patience-10 replay.

Weak mff4 influence persisted, yet deep encoder interventions changed predictions through other routes. The remaining SE-only/MFF-only paired controls were paused for SegFormer priority; they are not completed factorial evidence.

## Recorded protocol, results and evidence

## Paired Vanilla vs full-width MFF+SE — seed 42, full 60 epochs

Sequential new runs; early stopping disabled. Same frozen larger split, Random-16/A1, W1 focal, batch 32, dropout 0.6, clip 0.5, AdamW 3e-4/1e-4, cosine 60 epochs to 1e-6, normalization and minimum-validation-loss checkpoint rule. No test evaluation.

Compatible shared tensors are copied from one canonical Vanilla initialization. Coordinate, shuffle and per-sample augmentation seeds are architecture-independent. MFF uses full skip widths 64/128/256/512 and encoder-only SE. This is a two-model comparison of MFF+SE as a package; it does not isolate MFF from SE individually. No residual or identity-SE intervention is introduced.

Both runs receive 27,900 updates / 892,800 crop exposures. One reported epoch = 465 updates; batches remain full and stream across sampling-cycle boundaries (929×16 crops = 464.5 batches).

| Run | Completed validation epoch | Steps | Best-loss epoch | Best val Forest IoU | Best val mIoU |
| --- | --- | --- | --- | --- | --- |
| vanilla-s42 | 60.0 | 27900 | 28.0 | 0.54414 | 0.66248 |
| full-mff-encse-s42 | 60.0 | 27900 | 13.0 | 0.54005 | 0.66665 |

### Branch diagnostics

Scheduled epochs: 0, 1, 2, 4, 8, 12, 20, 30, 40, 50, 60. Fixed diverse training probe: gradients and feature L2/RMS in evaluation mode. During training: feature norms and post-clip gradient norms every 25 updates and at validation boundaries. Full 116-source validation: zero each MFF output separately and zero the deepest decoder output, recording Forest IoU, mIoU, changed predictions and probability deltas. All diagnostic RNG state is restored.

- [vanilla-s42 sensitivity](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/jobs/vanilla-s42/branch_sensitivity.csv), [fixed probe](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/jobs/vanilla-s42/branch_probe.csv), [training norms](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/jobs/vanilla-s42/branch_training.csv), [batch hashes](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/jobs/vanilla-s42/batch_stream.csv).
- [full-mff-encse-s42 sensitivity](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/jobs/full-mff-encse-s42/branch_sensitivity.csv), [fixed probe](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/jobs/full-mff-encse-s42/branch_probe.csv), [training norms](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/jobs/full-mff-encse-s42/branch_training.csv), [batch hashes](../Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/jobs/full-mff-encse-s42/batch_stream.csv).

Observed batch-stream pairing: 27,900/27,900 candidate updates exactly match Vanilla.

### Validation at matched training steps

| Epoch | Vanilla loss | MFF+SE loss | Vanilla Forest IoU | MFF+SE Forest IoU | IoU delta | Vanilla mIoU | MFF+SE mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 0.11094 | 0.11114 | 0.49253 | 0.48290 | -0.00964 | 0.63280 | 0.63300 |
| 2.0 | 0.10654 | 0.10552 | 0.52157 | 0.52766 | +0.00609 | 0.65910 | 0.65150 |
| 3.0 | 0.10564 | 0.10586 | 0.52752 | 0.52986 | +0.00234 | 0.65568 | 0.64692 |
| 4.0 | 0.10495 | 0.10478 | 0.52360 | 0.53397 | +0.01036 | 0.65644 | 0.65615 |
| 5.0 | 0.10861 | 0.10532 | 0.53064 | 0.53500 | +0.00435 | 0.66123 | 0.66300 |
| 6.0 | 0.10268 | 0.10251 | 0.53367 | 0.53143 | -0.00224 | 0.65698 | 0.65553 |
| 7.0 | 0.10677 | 0.10389 | 0.52432 | 0.53529 | +0.01097 | 0.65673 | 0.65547 |
| 8.0 | 0.10493 | 0.10320 | 0.52789 | 0.52911 | +0.00122 | 0.66147 | 0.65797 |
| 9.0 | 0.10259 | 0.10060 | 0.53740 | 0.54184 | +0.00444 | 0.66658 | 0.66767 |
| 10.0 | 0.10346 | 0.10373 | 0.52847 | 0.53503 | +0.00656 | 0.64916 | 0.64736 |
| 11.0 | 0.10241 | 0.10292 | 0.53242 | 0.52293 | -0.00949 | 0.66651 | 0.66616 |
| 12.0 | 0.10406 | 0.10238 | 0.53323 | 0.53244 | -0.00080 | 0.65826 | 0.66355 |
| 13.0 | 0.10188 | 0.10026 | 0.53575 | 0.54005 | +0.00430 | 0.66186 | 0.66665 |
| 14.0 | 0.10500 | 0.10182 | 0.53727 | 0.54740 | +0.01014 | 0.65819 | 0.66746 |
| 15.0 | 0.10277 | 0.10266 | 0.53943 | 0.53114 | -0.00828 | 0.66868 | 0.66874 |
| 16.0 | 0.10821 | 0.10350 | 0.53089 | 0.54022 | +0.00933 | 0.65114 | 0.65593 |
| 17.0 | 0.10377 | 0.10601 | 0.53751 | 0.54285 | +0.00534 | 0.65225 | 0.65606 |
| 18.0 | 0.10460 | 0.10354 | 0.53750 | 0.54236 | +0.00487 | 0.66152 | 0.65820 |
| 19.0 | 0.10319 | 0.10448 | 0.53528 | 0.52851 | -0.00677 | 0.66229 | 0.66365 |
| 20.0 | 0.10301 | 0.10403 | 0.54085 | 0.54212 | +0.00127 | 0.66328 | 0.65675 |
| 21.0 | 0.10257 | 0.10246 | 0.53637 | 0.54179 | +0.00542 | 0.65657 | 0.65896 |
| 22.0 | 0.10338 | 0.10344 | 0.53679 | 0.54041 | +0.00362 | 0.66545 | 0.66446 |
| 23.0 | 0.10181 | 0.10269 | 0.53857 | 0.53511 | -0.00346 | 0.66344 | 0.66420 |
| 24.0 | 0.10384 | 0.10256 | 0.54080 | 0.53286 | -0.00793 | 0.66050 | 0.65403 |
| 25.0 | 0.10289 | 0.10334 | 0.54394 | 0.54647 | +0.00253 | 0.67033 | 0.66883 |
| 26.0 | 0.10214 | 0.10368 | 0.53993 | 0.53322 | -0.00671 | 0.66467 | 0.65705 |
| 27.0 | 0.10327 | 0.10342 | 0.54935 | 0.54525 | -0.00410 | 0.67177 | 0.67314 |
| 28.0 | 0.10028 | 0.10286 | 0.54414 | 0.53965 | -0.00449 | 0.66248 | 0.65583 |
| 29.0 | 0.10222 | 0.10368 | 0.54117 | 0.53607 | -0.00510 | 0.66732 | 0.65782 |
| 30.0 | 0.10213 | 0.10277 | 0.54673 | 0.54680 | +0.00007 | 0.66798 | 0.66796 |
| 31.0 | 0.10261 | 0.10478 | 0.53878 | 0.53120 | -0.00758 | 0.67061 | 0.66207 |
| 32.0 | 0.10345 | 0.10514 | 0.53950 | 0.54259 | +0.00309 | 0.66459 | 0.66179 |
| 33.0 | 0.10206 | 0.10637 | 0.53932 | 0.53311 | -0.00621 | 0.66422 | 0.66065 |
| 34.0 | 0.10300 | 0.10552 | 0.54291 | 0.54482 | +0.00191 | 0.66981 | 0.66519 |
| 35.0 | 0.10380 | 0.10536 | 0.54094 | 0.54247 | +0.00153 | 0.66369 | 0.66373 |
| 36.0 | 0.10241 | 0.10582 | 0.54208 | 0.53761 | -0.00447 | 0.67164 | 0.66205 |
| 37.0 | 0.10508 | 0.10746 | 0.54002 | 0.53192 | -0.00809 | 0.66835 | 0.66237 |
| 38.0 | 0.10304 | 0.10851 | 0.54508 | 0.53761 | -0.00747 | 0.66842 | 0.66399 |
| 39.0 | 0.10490 | 0.10930 | 0.53857 | 0.53955 | +0.00098 | 0.66907 | 0.66136 |
| 40.0 | 0.10261 | 0.10789 | 0.54355 | 0.53756 | -0.00599 | 0.66619 | 0.66277 |
| 41.0 | 0.10254 | 0.10775 | 0.54112 | 0.53781 | -0.00331 | 0.66213 | 0.65732 |
| 42.0 | 0.10297 | 0.10789 | 0.54363 | 0.53989 | -0.00374 | 0.66650 | 0.66431 |
| 43.0 | 0.10572 | 0.10965 | 0.53458 | 0.53597 | +0.00140 | 0.66634 | 0.66427 |
| 44.0 | 0.10341 | 0.10860 | 0.54443 | 0.53661 | -0.00781 | 0.66727 | 0.65692 |
| 45.0 | 0.10447 | 0.10892 | 0.53956 | 0.54149 | +0.00193 | 0.66617 | 0.66396 |
| 46.0 | 0.10343 | 0.10844 | 0.54049 | 0.53891 | -0.00158 | 0.66643 | 0.66326 |
| 47.0 | 0.10373 | 0.10942 | 0.54175 | 0.54166 | -0.00010 | 0.66761 | 0.66316 |
| 48.0 | 0.10415 | 0.10928 | 0.53729 | 0.53621 | -0.00107 | 0.66342 | 0.66238 |
| 49.0 | 0.10478 | 0.10986 | 0.54096 | 0.54028 | -0.00067 | 0.66649 | 0.66310 |
| 50.0 | 0.10325 | 0.10987 | 0.54153 | 0.53698 | -0.00455 | 0.66655 | 0.66192 |
| 51.0 | 0.10385 | 0.10961 | 0.54187 | 0.53975 | -0.00212 | 0.66541 | 0.66198 |
| 52.0 | 0.10421 | 0.11108 | 0.53841 | 0.53344 | -0.00497 | 0.66484 | 0.66137 |
| 53.0 | 0.10397 | 0.11015 | 0.54323 | 0.53864 | -0.00459 | 0.66626 | 0.66084 |
| 54.0 | 0.10438 | 0.11166 | 0.54115 | 0.53879 | -0.00236 | 0.66544 | 0.66256 |
| 55.0 | 0.10409 | 0.11099 | 0.54086 | 0.53816 | -0.00270 | 0.66579 | 0.66189 |
| 56.0 | 0.10366 | 0.11130 | 0.54362 | 0.53916 | -0.00446 | 0.66841 | 0.66129 |
| 57.0 | 0.10356 | 0.11079 | 0.54269 | 0.53832 | -0.00437 | 0.66781 | 0.66281 |
| 58.0 | 0.10376 | 0.11123 | 0.54190 | 0.53851 | -0.00338 | 0.66631 | 0.66051 |
| 59.0 | 0.10464 | 0.11109 | 0.53943 | 0.53928 | -0.00015 | 0.66676 | 0.66446 |
| 60.0 | 0.10416 | 0.11053 | 0.54228 | 0.53863 | -0.00365 | 0.66650 | 0.66197 |

### Deep MFF route across checkpoints

| Epoch | Zeroing mff4: changed predictions (%) | Forest IoU before | Forest IoU after | Mean probability change |
| --- | --- | --- | --- | --- |
| 0 | 0.00000 | 0.26375 | 0.26375 | 0.00000000 |
| 1 | 0.00009 | 0.48290 | 0.48290 | 0.00000082 |
| 2 | 0.00000 | 0.52766 | 0.52766 | 0.00000009 |
| 4 | 0.00018 | 0.53397 | 0.53397 | 0.00000222 |
| 8 | 0.00007 | 0.52911 | 0.52911 | 0.00000061 |
| 12 | 0.00000 | 0.53244 | 0.53244 | 0.00000026 |
| 20 | 0.00002 | 0.54212 | 0.54212 | 0.00000026 |
| 30 | 0.00004 | 0.54680 | 0.54680 | 0.00000049 |
| 40 | 0.00004 | 0.53756 | 0.53756 | 0.00000051 |
| 50 | 0.00011 | 0.53698 | 0.53698 | 0.00000076 |
| 60 | 0.00014 | 0.53863 | 0.53863 | 0.00000088 |

### Seed-42 interpretation

At minimum-validation-loss checkpoints, MFF+SE minus Vanilla Forest IoU = -0.00410; mIoU = +0.00417.
At matched endpoint epoch 60, Forest IoU delta = -0.00365; mIoU delta = -0.00453.

Interpret the deep-route table together with these scores: stronger branch influence with no metric gain argues against weak use of that branch being the sole limiting cause. Persistently weak influence leaves the restoration mechanism untested. These are single-seed descriptive findings; they do not establish an architecture ranking or statistical significance. More seeds are not automatically launched.

Reports/curves are updated as checkpoints arrive. A later best epoch alone is not an improvement.


## Supplementary saved figures

![convergence](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/convergence.png)

![branch trajectory](assets/Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/paired-depth-s42-60epochs/branch_trajectory.png)
