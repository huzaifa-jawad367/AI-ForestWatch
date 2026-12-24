"""Run and evaluate the matched three-architecture Track B extension."""

import argparse
import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys
import time

import run_queue as q

PILOT = q.OUT
OUT = PILOT / "architecture-extension"
SEEDS = (42, 123, 2024)
ARCHS = ("UNetMFF", "UNetMFFSE", "CustomSegformer")
ROSTER = [
    (district, arch, seed)
    for seed in SEEDS for district in q.DISTRICTS for arch in ARCHS
]
q.OUT = OUT
q.fold = lambda district: PILOT / "folds" / district
original_config = q.config
original_modules = q.modules


def modules():
    b, d = original_modules()
    b.ARCH_CONFIGS.update(
        UNetMFF=q.ROOT / "config/protocol_v3/UNetMFF_MS.json",
        CustomSegformer=q.ROOT / "config/protocol_v3/CustomSegformer_MS.json",
    )
    from model.models.unet import UNet
    from model.models.segformer import CustomSegformer

    def mff(**kwargs):
        return UNet(use_mff=True, use_se=False, **kwargs)

    def segformer(**kwargs):
        pretrained = q.read(q.BASE / "rgb-segformer/pretrained.json")
        assert kwargs["base_model"] == pretrained["model"]
        kwargs["base_model"] = str(Path(pretrained["snapshot_path"]).expanduser())
        return CustomSegformer(**kwargs)

    b.module_arch.UNetMFF = mff
    b.module_arch.CustomSegformer = segformer
    return b, d


q.modules = modules


def config(district, arch, smoke=False):
    b, d, cfg, directory, run = original_config(district, arch, smoke)
    if arch == "CustomSegformer":
        template = q.read(b.ARCH_CONFIGS[arch])
        cfg.update({key: template[key] for key in ("arch", "optimizer", "lr_scheduler")})
        cfg["pretrained_encoder"] = q.read(q.BASE / "rgb-segformer/pretrained.json")
        b.pin_config_hash(cfg)
    return b, d, cfg, directory, run


q.config = config


def configure_scheduler(max_updates):
    from utils.lr_scheduler import WarmupPolynomialLR
    from utils.training_protocol import load_checkpoint

    b, _ = modules()

    class StepScheduler(WarmupPolynomialLR):
        validation_hold = False

        def __init__(self, optimizer, total_steps, **kwargs):
            super().__init__(optimizer, total_steps=max_updates, **kwargs)

        def step(self, *args, **kwargs):
            if not self.validation_hold:
                return super().step(*args, **kwargs)

    class StepTrainer(b.ExperimentBTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.config.resume:
                state = load_checkpoint(self.config.resume, map_location="cpu")
                self.lr_scheduler.load_state_dict(state["lr_scheduler"])
                self.lr_scheduler.validation_hold = False
            assert self.lr_scheduler.last_epoch == self.global_step

        def _record_batch(self, *args, **kwargs):
            result = super()._record_batch(*args, **kwargs)
            self.lr_scheduler.step()
            assert self.lr_scheduler.last_epoch == self.global_step
            return result

        def _finish_validation(self, *args, **kwargs):
            self.lr_scheduler.validation_hold = True
            try:
                return super()._finish_validation(*args, **kwargs)
            finally:
                self.lr_scheduler.validation_hold = False

    b.ExperimentBTrainer = StepTrainer
    b.train.WarmupPolynomialLR = StepScheduler


def sliding_module():
    spec = importlib.util.spec_from_file_location("track_b_sliding", PILOT / "sliding-window/evaluate.py")
    sliding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sliding)
    sliding.OUT = OUT / "sliding-window"
    return sliding


def one(district, arch, seed, smoke=False):
    q.SEED = seed
    if arch == "CustomSegformer":
        configure_scheduler(1 if smoke else 465 * q.EPOCHS)
    q.train_and_evaluate(district, arch, smoke)


def sliding_one(district, arch, seed):
    q.SEED = seed
    name = q.run_id(district, arch)
    sliding = sliding_module()
    sliding.OUT.mkdir(parents=True, exist_ok=True)
    result = sliding.run(name, district, arch, seed)
    sliding.write(f"{name}.json", result)


def run_queue():
    status_path = OUT / "status.json"
    previous = q.read(status_path) if status_path.is_file() else {}
    queue = []
    for district, arch, seed in ROSTER:
        q.SEED = seed
        queue.append(dict(district=district, architecture=arch, seed=seed,
                          run_id=q.run_id(district, arch), state="queued"))
    status = dict(stage="running", started_utc=q.now(), jobs=queue)
    q.write(status_path, status)
    kernel = ctypes.WinDLL("kernel32")
    kernel.SetThreadExecutionState.restype = ctypes.c_uint
    kernel.SetThreadExecutionState(0x80000001)
    try:
        interrupted = {
            row["run_id"] for row in previous.get("jobs", [])
            if row["state"] in {"training_and_quadrants", "sliding_window"}
        }
        for row in sorted(queue, key=lambda row: row["run_id"] not in interrupted):
            name = row["run_id"]
            directory = OUT / "jobs" / name
            for action, marker in (
                ("one", directory / "evaluation/operating_points.json"),
                ("sliding", OUT / "sliding-window" / f"{name}.json"),
            ):
                if marker.is_file():
                    continue
                row.update(state="training_and_quadrants" if action == "one" else "sliding_window",
                           updated_utc=q.now())
                q.write(status_path, status)
                directory.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-u", __file__, action,
                           row["district"], row["architecture"], str(row["seed"])]
                with (directory / f"{action}.log").open("a", encoding="utf-8") as log:
                    result = subprocess.run(command, cwd=q.ROOT, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode or not marker.is_file():
                    row.update(state="failed", failed_action=action, return_code=result.returncode)
                    break
            else:
                row["state"] = "completed"
            q.write(status_path, status)
            for seed in SEEDS:
                from metrics import collect
                collect(OUT, {"jobs": [entry for entry in queue if entry["seed"] == seed]})
            available = [entry for entry in queue if
                         (OUT / "sliding-window" / f"{entry['run_id']}.json").is_file()]
            if available:
                sliding = sliding_module()
                sliding.ROSTER = [(entry["run_id"], entry["district"], entry["architecture"], entry["seed"])
                                  for entry in available]
                sliding.aggregate()
    finally:
        kernel.SetThreadExecutionState(0x80000000)
    status.update(stage="finished", ended_utc=q.now())
    q.write(status_path, status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("queue", "finish-queue", "one", "sliding", "smoke"))
    parser.add_argument("district", nargs="?", choices=q.DISTRICTS)
    parser.add_argument("architecture", nargs="?", choices=ARCHS)
    parser.add_argument("seed", nargs="?", type=int, choices=SEEDS, default=42)
    args = parser.parse_args()
    if args.action == "finish-queue":
        status_path = OUT / "status.json"
        while q.read(status_path)["stage"] != "finished":
            time.sleep(30)
        run_queue()
    elif args.action == "queue":
        run_queue()
    elif args.action == "sliding":
        sliding_one(args.district, args.architecture, args.seed)
    else:
        one(args.district, args.architecture, args.seed, smoke=args.action == "smoke")
