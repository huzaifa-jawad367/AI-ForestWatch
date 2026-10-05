"""Launch or resume four isolated, sequential seed-42 UNet-MS experiments."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from report import atomic_json, build_reports
from sampling import STRATEGIES, make_loader
from utils.training_protocol import validate_training_config as validate_v3

DEFAULT_REFERENCE = ROOT / "saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42_complete_2/config.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_ablation_config(config):
    """Audit v3 semantics without depending on pre-existing root validator edits.

    Committed v3 pins patience to 10; the selected saved reference uses 60.
    Validate that one field separately. The real training config stays intact.
    """
    patience = config["trainer"].get("early_stop", 0)
    if not isinstance(patience, int) or patience <= 0:
        raise ValueError("Sampling ablations require positive integer early-stop patience")
    probe = copy.deepcopy(config)
    probe["trainer"]["early_stop"] = 10
    return validate_v3(probe)


def prepare(reference, output, epochs=60, patience=None):
    config = json.loads(Path(reference).read_text())
    if config["arch"] != {"type": "UNet", "args": {"input_channels": 18, "num_classes": 2, "topology": "ENC_4_DEC_4"}}:
        raise ValueError("This ablation requires Vanilla UNet-MS ENC_4_DEC_4")
    if config["seed"] != 42 or config["train_data_loader"]["args"]["batch_size"] != 32:
        raise ValueError("This ablation requires seed 42 and batch size 32")
    if config["loss"] != "focal_loss2d" or config["lr_scheduler"]["type"] != "CosineAnnealingLR":
        raise ValueError("Expected the reference focal loss and cosine schedule")
    if config["trainer"]["epochs"] != epochs or config["lr_scheduler"]["args"]["T_max"] != epochs:
        raise ValueError("Comparison epochs must retain the reference epochs and cosine T_max")
    config["train_data_loader"]["args"].setdefault("num_workers", 0)
    if config["train_data_loader"]["args"]["num_workers"] != 0:
        raise ValueError("Reference num_workers must be 0")
    if patience is not None:
        config["trainer"]["early_stop"] = patience
    if config["trainer"]["early_stop"] <= 0:
        raise ValueError("Early stopping must be enabled")
    manifest = validate_ablation_config(config)
    train = manifest["splits"]["train"]
    crops = len(train["samples"])
    if crops != len(train["file_ids"]) * 256 or crops % 32:
        raise ValueError("Reference crop budget is not the expected dense 256-per-tile grid")
    if config["trainer"].get("pretrained_model") is not None or config["trainer"].get("initial_state_path") is not None:
        raise ValueError("Use the original seed-42 initialization, not an existing trained checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "plan.json").exists():
        previous = json.loads((output / "plan.json").read_text())
        if previous["reference_config_sha256"] != digest(reference) or previous["early_stop_patience"] != config["trainer"]["early_stop"]:
            raise ValueError("Existing suite differs from requested reference/patience")
        return previous
    plan = {"reference_config": str(Path(reference).resolve()), "reference_config_sha256": digest(reference),
            "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "seed": 42, "crop_size": 128, "batch_size": 32, "dropout": 0.6,
            "budget_epochs": epochs, "early_stop_patience": config["trainer"]["early_stop"],
            "source_tile_counts": {m: len(manifest["splits"][m]["file_ids"]) for m in ("train", "val", "test")},
            "reference_crops_per_budget_epoch": crops, "updates_per_budget_epoch": crops // 32,
            "max_optimizer_steps": epochs * (crops // 32), "planned_crop_exposures": epochs * crops,
            "split_manifest_sha256": config["train_data_loader"]["args"]["split_manifest_sha256"],
            "normalization_sha256": config["train_data_loader"]["args"]["normalization_sha256"],
            "augmentation": "Existing A1: inherited paired horizontal/vertical flips, unchanged",
            "random_validity": "In bounds, >=1 source pixel labelled 1 or 2; uniform origins without replacement within tile/epoch",
            "validation_test": "Exact frozen manifest crop coordinates, unchanged",
            "early_stopping_unit": "budget epochs (matched optimizer-update intervals)",
            "scheduler_unit": "budget epochs (original CosineAnnealingLR, T_max=60)",
            "strategies": {}}
    (output / "configs").mkdir(exist_ok=True)
    atomic_json(output / "configs/reference.json", config)
    for strategy, k in STRATEGIES.items():
        local = copy.deepcopy(config)
        local["trainer"]["save_dir"] = str(output / "runs" / strategy)
        # Only optional post-training artwork is disabled; test samples/metrics stay unchanged.
        local["visualizations"] = {"enabled": False}
        local["sampling_ablation"] = {"strategy": strategy, "crops_per_tile_per_sampling_epoch": k,
            "updates_per_budget_epoch": crops // 32, "max_optimizer_steps": epochs * (crops // 32),
            "reference_crops_per_budget_epoch": crops, "output_root": str(output),
            "seed": 42, "sampling_epochs_per_budget_epoch": 256 // k}
        atomic_json(output / "configs" / f"{strategy}.json", local)
        plan["strategies"][strategy] = {"crops_per_tile": k, "crops_per_sampling_epoch": len(train["file_ids"]) * k,
            "sampling_epochs_per_budget_epoch": 256 // k, "max_sampling_epochs": epochs * (256 // k)}
    atomic_json(output / "plan.json", plan)
    build_reports(output)
    return plan


def train_one(output, strategy):
    import train
    import trainer.trainer as trainer_module
    from budget_trainer import BudgetTrainer
    from parse_config import ConfigParser
    import utils.training_protocol as protocol_module
    from utils.training_protocol import assert_resume_compatible, load_checkpoint

    config_path = output / "configs" / f"{strategy}.json"
    config = json.loads(config_path.read_text())
    validate_ablation_config(config)
    run_id = "unet_ms_s42"
    models = Path(config["trainer"]["save_dir"]) / "models" / config["name"] / "UNet" / run_id
    resume = models / "model_last.pth"
    resume = resume if resume.exists() else None
    if models.exists() and resume is None:
        raise ValueError(f"Incomplete output without resumable checkpoint: {models}; choose a new --output directory")
    if resume:
        checkpoint = load_checkpoint(resume)
        assert_resume_compatible(config, checkpoint["config"])
        if checkpoint["sampling_ablation"]["budget_config"] != config["sampling_ablation"]:
            raise ValueError("Cannot change the budget or sampling strategy on resume")
        if checkpoint["epoch"] >= config["trainer"]["epochs"] or checkpoint.get("early_stop_not_improved", 0) >= config["trainer"]["early_stop"]:
            # A crash after the final checkpoint only needs final evaluation.
            finalize_only = True
        else:
            finalize_only = False
        del checkpoint
    else:
        finalize_only = False
    parsed = ConfigParser(config, resume=resume, run_id=run_id)
    original_loader = train.module_data.Landsat8TrainDataLoader

    def ablation_loader(*args, **kwargs):
        loader = original_loader(*args, **kwargs)
        if kwargs.get("mode", "train") == "train":
            loader = make_loader(loader, strategy, 42, parsed.models_dir / "sampling_history.jsonl")
            atomic_json(parsed.models_dir / "sampling_audit.json", {
                "strategy": strategy, "source_tiles": len(loader.crop_sampler.paths),
                "valid_origins": {Path(p).name: n for p, n in loader.crop_sampler.valid_origin_counts.items()}})
        return loader

    class SelectedTrainer(BudgetTrainer):
        def train(self):
            if finalize_only:
                self._final_evaluation(self.start_epoch - 1)
                self.close_tensorboard()
            else:
                super().train()

    # Process-local substitution keeps every root source file untouched. The
    # existing train.main still constructs the same model, optimizer, scheduler,
    # seed, loss, validation loader and test loader.
    train.module_data.Landsat8TrainDataLoader = ablation_loader
    train.Trainer = SelectedTrainer
    protocol_module.validate_training_config = validate_ablation_config
    original_tqdm = trainer_module.tqdm
    def quiet_tqdm(*args, **kwargs):
        kwargs["disable"] = True
        return original_tqdm(*args, **kwargs)
    trainer_module.tqdm = quiet_tqdm
    train.main(parsed)


def run_suite(output, strategies):
    suite_path = output / "suite_status.json"
    atomic_json(suite_path, {"status": "running", "pid": os.getpid(), "strategies": strategies})
    for strategy in strategies:
        run = output / "runs" / strategy
        run.mkdir(parents=True, exist_ok=True)
        status_path = run / "status.json"
        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
        if previous.get("status") == "completed":
            continue
        started = time.perf_counter()
        atomic_json(status_path, {"status": "running", "strategy": strategy, "suite_pid": os.getpid()})
        with (run / "console.txt").open("a", encoding="utf-8") as console:
            console.write(f"\n=== Starting/resuming {strategy} ===\n")
            console.flush()
            command = [sys.executable, "-u", str(HERE / "run.py"), "--output", str(output), "--worker", strategy]
            child = subprocess.Popen(command, cwd=ROOT, stdout=console, stderr=subprocess.STDOUT)
            atomic_json(status_path, {"status": "running", "strategy": strategy,
                                     "pid": child.pid, "suite_pid": os.getpid()})
            build_reports(output)
            code = child.wait()
        runtime = previous.get("runtime_seconds", 0) + time.perf_counter() - started
        atomic_json(status_path, {"status": "completed" if code == 0 else "failed", "strategy": strategy,
                                 "exit_code": code, "runtime_seconds": runtime})
        build_reports(output)
        if code:
            atomic_json(suite_path, {"status": "failed", "strategy": strategy, "exit_code": code})
            raise RuntimeError(f"{strategy} failed; inspect {run / 'console.txt'}")
    atomic_json(suite_path, {"status": "completed", "strategies": strategies})
    build_reports(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--epochs", type=int, default=60, help="Baseline-equivalent comparison epochs")
    parser.add_argument("--early-stop", type=int, default=None, help="Default: preserve saved reference patience")
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--worker", choices=list(STRATEGIES), help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    output = args.output.resolve()
    if not output.is_relative_to(HERE):
        raise ValueError("All experiment outputs must remain inside Ablations/Sampling-Strategy")
    if args.worker:
        train_one(output, args.worker)
    elif args.report_only:
        build_reports(output)
    else:
        plan = prepare(args.reference, output, args.epochs, args.early_stop)
        print(json.dumps(plan, indent=2), flush=True)
        if not args.prepare_only:
            run_suite(output, args.strategies)


if __name__ == "__main__":
    main()
