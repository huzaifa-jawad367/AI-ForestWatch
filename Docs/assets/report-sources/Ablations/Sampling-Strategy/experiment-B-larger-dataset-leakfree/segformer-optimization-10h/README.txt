# SegFormer optimization

- [Live experiment report and historical results](REPORT.md)
- [Test accuracy and per-class test metrics](test-comparison/RESULTS.md)
- [Ablation plan, comparability and selection policy](PLAN.md)
- `suite_status.json`: active trial, target epoch, child process and heartbeat.
- `specs/`: immutable trial specifications.
- `jobs/<trial>/`: actual configs, batch hashes, crop histories, checkpoints, TensorBoard and logs.
- `comparison.csv`, `curves.png`: updated after completed screening/confirmation stages.
- `promotions.json`: screened rankings and the two continuation choices.
- `preflight.json`: verified batch-32 FP32 training/validation, optimizer groups and schedule stepping.

## Resume

### Queue repair, 2026-10-22

Eight 20-epoch screens completed before `ms-rgb-preserve` stopped at initialization: the installed Transformers version uses `encoder.stages.0.patch_embeddings.proj`, rather than the older assumed attribute path. The tuner now resolves the projection from the loaded model. A CPU convolution-equivalence check passed against the saved RGB weights (`rgb_preserve_repair_check.json`). No completed trial weights or configurations changed.

The queue was restarted with 5.6 hours remaining from the original compute allocation, reusing completed screens. See `restart.json`, `restart-console.txt`, `restart-error.txt` and `suite_status.json`. The original failure logs are preserved. The 60-epoch continuations had not started at the time of repair.

After the existing queue has exited, run:

```powershell
.venv\Scripts\python.exe Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/tune.py suite --hours 10
```

Completed stages are reused; interrupted trials resume their last atomic checkpoint. Screening rankings use only the first 20 epochs even if a trial has subsequently been promoted. A new invocation starts a new scheduling window; inspect the existing process before launching another queue.

For one explicitly chosen continuation:

```powershell
.venv\Scripts\python.exe Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree/segformer-optimization-10h/tune.py trial --job rgb-reference --epochs 60
```

Evaluation must use this tuner's recorded specification and `loader()` path. In particular, the ImageNet-normalization candidate overrides the base dataset normalization for both training and validation. An older evaluator that ignores `segformer_tuning.spec` would apply the wrong preprocessing to that candidate. MS projection initialization is already contained in saved model weights.

No test evaluations are launched by these commands. The paused UNet-control checkpoint is recorded in the adjacent `paired-depth-s42-60epochs/UNET_CONTROLS_PAUSED.json`.
