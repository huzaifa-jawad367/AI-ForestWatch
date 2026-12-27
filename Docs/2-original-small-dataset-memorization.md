# 2. Original small-dataset memorization problem

[Chronology](1-experiment-history-and-current-assessment.md) · [Next: sampling protocol](3-sampling-ablation-protocol.md)

**Experiment:** original Vanilla UNet-MS seed 42, 60 epochs, log dated 2026-10-03. **Reconstructed from saved evidence on:** 2026-10-28.

## Question

Why did training improve rapidly while validation failed to improve? The first hypotheses were extreme crop overlap, unweighted focal loss, and a possible early optimization optimum. This chapter reconstructs the original run rather than treating later ablations as its results.

## Protocol and evidence

The saved run used 18-channel inputs, 128×128 crops, batch size 32, Vanilla UNet with dropout 0.6, AdamW LR 3e-4, gradient clipping 0.5, FP32, A1 paired flips, masked unknown labels, frozen preprocessing and 60 epochs. Historical dense stride-8 sampling produced 256 crops per source; 295 training sources yielded 75,520 crop exposures and 2,360 optimizer updates per epoch.

Source log: [training_log.txt](../saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42_complete_2/training_log.txt). Derived full 60-epoch values: [CSV](assets/initial-memorization/original_run_metrics.csv). Values are the original logged fractions; train metrics are online crop summaries with training regularization and validation uses the original overlapping crop evaluation.

Minimum logged validation loss was **0.097919 at epoch 1**. That is a loss criterion, not a claim that accuracy, Forest IoU or test performance also peaked there.

![Original 60-epoch train and validation curves](assets/initial-memorization/original_run_curves.png)

## Selected points on the original trajectory

| Epoch | Updates | Train loss | Val loss | Train Forest F1 | Val Forest F1 | Train Forest IoU | Val Forest IoU | Train accuracy | Val accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2360 | 0.106299 | 0.097919 | 0.627333 | 0.545190 | 0.457018 | 0.374750 | 0.803537 | 0.814640 |
| 2 | 4720 | 0.098295 | 0.105983 | 0.669081 | 0.485207 | 0.502721 | 0.320312 | 0.820279 | 0.827821 |
| 3 | 7080 | 0.092628 | 0.106036 | 0.697928 | 0.520291 | 0.536014 | 0.351617 | 0.833226 | 0.821740 |
| 5 | 11800 | 0.083652 | 0.116208 | 0.736023 | 0.493336 | 0.582308 | 0.327436 | 0.852976 | 0.823549 |
| 10 | 23600 | 0.067062 | 0.129886 | 0.797826 | 0.469181 | 0.663653 | 0.306490 | 0.886887 | 0.819137 |
| 20 | 47200 | 0.049469 | 0.155880 | 0.857676 | 0.488325 | 0.750816 | 0.323035 | 0.920002 | 0.813127 |
| 30 | 70800 | 0.040677 | 0.183122 | 0.884490 | 0.470205 | 0.792902 | 0.307365 | 0.934939 | 0.813787 |
| 40 | 94400 | 0.035745 | 0.185256 | 0.898987 | 0.463382 | 0.816510 | 0.301559 | 0.943025 | 0.815100 |
| 50 | 118000 | 0.033359 | 0.193864 | 0.905762 | 0.478629 | 0.827757 | 0.314604 | 0.946814 | 0.814993 |
| 60 | 141600 | 0.032654 | 0.197511 | 0.907764 | 0.473020 | 0.831105 | 0.309775 | 0.947933 | 0.814338 |

## Conclusion at this stage

The diverging curves support a generalization problem under this protocol. Dense overlap creates many highly correlated views, so a nominal epoch can contain substantial optimization. It does not follow that the model learned all useful structure during epoch 1 or that later learning was impossible.

We therefore first changed training crop sampling while matching optimizer-update/crop-exposure budgets. Next came LR and class weighting, early-step checkpoint diagnostics and the larger dataset. Later experiments revised the simple epoch-1 narrative: larger-data and paired full-training runs had useful checkpoints much later.

This original split is distinct from the later cross-collection tests. The unified membership audit found leakage when larger-trained models were evaluated on the old small collection; it does not, by itself, demonstrate train/validation source overlap within this original small split.
