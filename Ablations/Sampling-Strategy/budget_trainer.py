"""Keep the v3 optimization and validation schedule fixed in update space."""

import json
import hashlib
import time

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter

from model.segmentation_metrics import MaskedSegmentationMetrics
from trainer import Trainer
from utils.training_protocol import load_checkpoint

from report import atomic_json, build_reports, finite_values


class BudgetTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        self.budget_loader = kwargs["data_loader"]
        self.budget_config = kwargs["config"]["sampling_ablation"]
        self.total_optimizer_steps = 0
        self.crop_exposures = 0
        self.best_row = None
        self.last_row = None
        self.previous_runtime = 0.0
        self.started = time.perf_counter()
        super().__init__(*args, **kwargs)
        initial_digest = hashlib.sha256()
        for name, tensor in self.model.state_dict().items():
            initial_digest.update(name.encode("utf-8"))
            initial_digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        if self.config.resume is None:
            atomic_json(self.checkpoint_dir / "initialization.json", {
                "seed": self.config.get("seed", 42), "state_sha256": initial_digest.hexdigest()})
        if self.config.resume is not None:
            self.tb_writer.close()
            self.tb_writer = SummaryWriter(str(self.checkpoint_dir / "tensorboard_logs"),
                                           purge_step=self.total_optimizer_steps + 1)
            # Remove rows/logged coordinate epochs committed after the checkpoint.
            metrics_path = self.checkpoint_dir / "metrics.jsonl"
            if metrics_path.exists():
                rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line]
                rows = [r for r in rows if r["total_optimizer_steps"] <= self.total_optimizer_steps]
                metrics_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            history = self.budget_loader.crop_sampler.history
            if history.exists():
                rows = [json.loads(line) for line in history.read_text().splitlines() if line]
                rows = [r for r in rows if r["sampling_epoch"] <= self.budget_loader.crop_sampler.sampling_epoch]
                history.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def _train_epoch(self, epoch):
        # An epoch here is a comparison/validation interval, not a random sampler
        # refresh. CosineAnnealingLR is stepped by the inherited train method's
        # epoch logic exactly once per reference interval, retaining T_max=60.
        self.model.train()
        self.train_metrics.reset()
        metrics = MaskedSegmentationMetrics(ignore_index=self.ignore_index,
                    boundary_dilation_ratio=self.boundary_dilation_ratio, compute_boundary=True)
        interval_steps = min(self.budget_config["updates_per_budget_epoch"],
                             self.budget_config["max_optimizer_steps"] - self.total_optimizer_steps)
        if interval_steps <= 0:
            raise RuntimeError("Update budget already exhausted")
        started = time.perf_counter()
        labelled_pixels = ignored_pixels = ignored_batches = updates = 0
        crops_this_epoch = 0
        iterator = iter(self.budget_loader)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        while updates < interval_steps:
            data, target = next(iterator)
            crops_this_epoch += data.shape[0]
            data = data.to(self.device, non_blocking=True)
            target = target.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            logits, probabilities = self.model(data)
            loss_target, labelled_mask = self._prepare_target(target, probabilities.shape[1])
            metric_target, metric_mask = self._prepare_metric_target(target, probabilities.shape[1])
            supervised = self._supervised_pixel_count(loss_target, labelled_mask)
            loss = self.criterion(logits, loss_target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in budget epoch {epoch}")
            labelled_pixels += int(metric_mask.sum().item())
            ignored_pixels += metric_mask.numel() - int(metric_mask.sum().item())
            metrics.update(probabilities.detach(), metric_target)
            if supervised == 0:
                ignored_batches += 1
                if ignored_batches > self.budget_config["updates_per_budget_epoch"]:
                    raise RuntimeError("Unable to obtain a supervised optimizer update")
                continue  # count actual updates, not batches; retain original masking
            loss.backward()
            clip_grad_norm_(self.model.parameters(), self.grad_clip_max_norm,
                            error_if_nonfinite=True)
            self.optimizer.step()
            updates += 1
            self.total_optimizer_steps += 1
            self.train_metrics.update("loss", loss.item(), n=supervised)
            if updates % 100 == 0 or updates == interval_steps:
                progress = {"strategy": self.budget_config["strategy"], "budget_epoch": epoch,
                    "total_optimizer_steps": self.total_optimizer_steps,
                    "max_optimizer_steps": self.budget_config["max_optimizer_steps"],
                    "crop_exposures": self.crop_exposures + crops_this_epoch,
                    "sampling_epoch": self.budget_loader.crop_sampler.sampling_epoch_progress,
                    "partial_train_loss": self.train_metrics.result()["loss"],
                    "epoch_runtime_seconds": time.perf_counter() - started}
                atomic_json(self.checkpoint_dir / "progress.json", progress)
                self.logger.info("%s budget epoch %s: %s/%s updates, train loss %.6f",
                    self.budget_config["strategy"], epoch, updates, interval_steps,
                    progress["partial_train_loss"])
        self.crop_exposures += crops_this_epoch
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        log = self.train_metrics.result()
        log.update(metrics.legacy_names())
        log.update(metrics.result())
        log.update(epoch_seconds=time.perf_counter() - started,
                   labelled_pixels=labelled_pixels, ignored_pixels=ignored_pixels,
                   all_ignored_batches=ignored_batches, optimizer_steps=updates)
        if self.device.type == "cuda":
            log["max_cuda_memory_gib"] = torch.cuda.max_memory_allocated(self.device) / 1024**3
        val = self._valid_epoch(self.valid_data_loader)
        log.update({"val_" + k: v for k, v in val.items()})
        row = {"strategy": self.budget_config["strategy"], "budget_epoch": epoch,
               "sampling_epoch": self.budget_loader.crop_sampler.sampling_epoch_progress,
               "total_optimizer_steps": self.total_optimizer_steps,
               "crop_exposures": self.crop_exposures,
               "crops_this_epoch": crops_this_epoch, "optimizer_steps_this_epoch": updates,
               "learning_rate": self.optimizer.param_groups[0]["lr"],
               "runtime_seconds": self.previous_runtime + time.perf_counter() - self.started}
        for key, value in log.items():
            if isinstance(value, (float, int)):
                row[key if key.startswith("val_") else "train_" + key] = value
        row.update(gap_loss=log["val_loss"] - log["loss"],
                   gap_f1_forest=log["f1_forest"] - log["val_f1_forest"],
                   gap_iou_forest=log["iou_forest"] - log["val_iou_forest"],
                   gap_mean_iou=log["mean_iou"] - log["val_mean_iou"])
        self.last_row = finite_values(row)
        with (self.checkpoint_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(self.last_row, allow_nan=False) + "\n")
        log.update({key: row[key] for key in ("sampling_epoch", "total_optimizer_steps",
                   "crop_exposures", "gap_loss", "gap_f1_forest", "gap_iou_forest")})
        self._log_to_tensorboard(log, epoch)
        self.tb_writer.flush()
        self._write_to_log(f"\nBudget Epoch {epoch}; updates={self.total_optimizer_steps}; sampling epoch={row['sampling_epoch']}")
        for key, value in log.items():
            self._write_to_log(f"    {key:25s}: {value}")
        # Same scheduler type, parameters, and positions as the dense baseline.
        self.lr_scheduler.step()
        return log

    def _log_to_tensorboard(self, log, epoch):
        super()._log_to_tensorboard(log, self.total_optimizer_steps)
        self.tb_writer.add_scalar("budget/epoch", epoch, self.total_optimizer_steps)

    def _save_checkpoint(self, epoch, save_best=False, is_last=False):
        if save_best:
            self.best_row = dict(self.last_row)
        state = {"arch": type(self.model).__name__, "epoch": epoch,
                 "state_dict": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "monitor_best": self.mnt_best, "config": self.config,
                 "rng_state": self._capture_rng_state(), "rng_state_version": 1,
                 "precision": self.precision.mode, "early_stop_not_improved": self.not_improved_count,
                 "lr_scheduler": self.lr_scheduler.state_dict(),
                 "sampling_ablation": {"budget_config": self.budget_config,
                     "total_optimizer_steps": self.total_optimizer_steps,
                     "crop_exposures": self.crop_exposures,
                     "sampler": self.budget_loader.crop_sampler.state_dict(),
                     "best": self.best_row, "last": self.last_row,
                     "runtime_seconds": self.previous_runtime + time.perf_counter() - self.started}}
        # Last/best selection and atomic checkpoint writes retain the v3 rule.
        self._atomic_torch_save(state, self.checkpoint_dir / "model_last.pth")
        if save_best:
            self._atomic_torch_save(state, self.checkpoint_dir / "model_best.pth")
        self._write_summary("running")

    def _resume_checkpoint(self, path):
        checkpoint = load_checkpoint(path)
        state = checkpoint.get("sampling_ablation")
        if state is None or state["budget_config"] != self.budget_config:
            raise ValueError("Resume requires an identical sampling ablation budget")
        super()._resume_checkpoint(path)
        self.total_optimizer_steps = state["total_optimizer_steps"]
        self.crop_exposures = state["crop_exposures"]
        self.best_row, self.last_row = state["best"], state["last"]
        self.previous_runtime = state["runtime_seconds"]
        self.budget_loader.crop_sampler.load_state_dict(state["sampler"])

    def _write_summary(self, status):
        atomic_json(self.checkpoint_dir / "summary.json", finite_values({
            "strategy": self.budget_config["strategy"], "status": status,
            "budget": self.budget_config, "best": self.best_row or {}, "last": self.last_row or {},
            "runtime_seconds": self.previous_runtime + time.perf_counter() - self.started,
            "stop_reason": "early_stopping" if self.not_improved_count >= self.early_stop else
                           "update_budget" if self.total_optimizer_steps >= self.budget_config["max_optimizer_steps"] else None}))
        build_reports(self.budget_config["output_root"])

    def _final_evaluation(self, epoch):
        super()._final_evaluation(epoch)
        self._write_summary("completed")
