"""Focused sampling/budget verification, using synthetic tiles and a tiny CPU model."""

import collections
import itertools
import json
import logging
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from base.base_dataset import BaseTrainDataset
from budget_trainer import BudgetTrainer
from model.loss import focal_loss2d
from parse_config import ConfigParser
from sampling import EpochCropSampler, STRATEGIES, make_loader, valid_origins
from utils.training_protocol import load_checkpoint
import run as ablation_run

# Keep synthetic verification output readable.
import trainer.trainer as trainer_module
original_tqdm = trainer_module.tqdm
def quiet_tqdm(*args, **kwargs):
    kwargs["disable"] = True
    return original_tqdm(*args, **kwargs)
trainer_module.tqdm = quiet_tqdm


class SamplingChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        (HERE / "verification-output").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=HERE / "verification-output")
        self.root = Path(self.temp.name)
        self.paths = []
        self.dense = []
        for tile in range(2):
            mask = (1 + np.indices((32, 32)).sum(0) % 2).astype(np.int64)
            # Image band 0 encodes the mask; alignment survives any paired flip.
            image = np.repeat(mask[:, :, None], 18, axis=2).astype(np.float32)
            path = self.root / f"tile{tile}.pkl"
            with path.open("wb") as handle:
                pickle.dump((image, mask), handle)
            self.paths.append(str(path))
            self.dense.extend((str(path), r, c) for r in range(16) for c in range(16))

    def tearDown(self):
        logging.shutdown()
        self.temp.cleanup()

    def dataset(self, mode="train"):
        return BaseTrainDataset(self.paths, None, 1, 16, list(range(1, 19)), 2, True,
            mode=mode, transforms=transforms.ToTensor(), frozen_samples=self.dense)

    def loader(self, strategy):
        return make_loader(DataLoader(self.dataset(), batch_size=32, shuffle=True), strategy, 42)

    def test_valid_origins_include_boundary_and_reject_unknown(self):
        mask = np.zeros((4, 4), dtype=np.int64)
        mask[3, 3] = 2
        np.testing.assert_array_equal(valid_origins(mask, 2), [[2, 2]])
        self.assertEqual(len(valid_origins(np.zeros((4, 4)), 2)), 0)

    def test_isolated_validation_preserves_reference_patience(self):
        config = {"trainer": {"early_stop": 60}, "loss": "focal_loss2d"}
        def strict_v3(probe):
            self.assertEqual(probe["trainer"]["early_stop"], 10)
            self.assertEqual(probe["loss"], "focal_loss2d")
            return {"validated": True}
        with patch.object(ablation_run, "validate_v3", strict_v3):
            self.assertEqual(ablation_run.validate_ablation_config(config), {"validated": True})
        self.assertEqual(config["trainer"]["early_stop"], 60)
        with self.assertRaises(ValueError):
            ablation_run.validate_ablation_config({"trainer": {"early_stop": 0}})

    def test_exact_k_per_tile_fresh_deterministic_valid_coordinates(self):
        for strategy, k in STRATEGIES.items():
            if strategy == "baseline":
                continue
            sampler = EpochCropSampler(self.dataset(), strategy, 42, 512)
            iterator = iter(sampler)
            first = [next(iterator) for _ in range(2 * k)]
            second = [next(iterator) for _ in range(2 * k)]
            self.assertEqual(collections.Counter(p for p, _, _ in first), {p: k for p in self.paths})
            self.assertEqual(len(set(first)), 2 * k)
            self.assertNotEqual(set(first), set(second))
            self.assertTrue(all(0 <= r <= 16 and 0 <= c <= 16 for _, r, c in first + second))
            torch.manual_seed(7)
            a = list(itertools.islice(EpochCropSampler(self.dataset(), strategy, 42, 512), 2 * k))
            torch.manual_seed(7)
            b = list(itertools.islice(EpochCropSampler(self.dataset(), strategy, 42, 512), 2 * k))
            self.assertEqual(a, b)

    def test_full_matched_batches_for_all_strategies(self):
        for strategy in STRATEGIES:
            loader = self.loader(strategy)
            iterator = iter(loader)
            exposures = sum(next(iterator)[0].shape[0] for _ in range(len(loader)))
            self.assertEqual(exposures, 512)
            self.assertEqual(loader.crop_sampler.sampling_epoch_progress, 256 / STRATEGIES[strategy])

    def test_baseline_tensor_and_shuffle_parity_with_existing_loader(self):
        original = DataLoader(self.dataset(), batch_size=32, shuffle=True)
        wrapped = self.loader("baseline")
        torch.manual_seed(42)
        np.random.seed(42)
        expected = list(itertools.islice(original, 5))
        torch.manual_seed(42)
        np.random.seed(42)
        actual = list(itertools.islice(wrapped, 5))
        for (ei, em), (ai, am) in zip(expected, actual):
            self.assertTrue(torch.equal(ei, ai))
            self.assertTrue(torch.equal(em, am))

    def test_existing_a1_keeps_image_and_mask_aligned(self):
        for strategy in STRATEGIES:
            images, masks = next(iter(self.loader(strategy)))
            self.assertTrue(torch.equal(images[:, 0], masks[:, 0].float()))

    def test_mid_sampling_epoch_resume_restores_coordinates_and_rng(self):
        sampler = EpochCropSampler(self.dataset(), "random-16", 42, 512)
        iterator = iter(sampler)
        for _ in range(17):
            next(iterator)
        state = sampler.state_dict()
        rng = torch.get_rng_state()
        expected = [next(iterator) for _ in range(100)]
        resumed = EpochCropSampler(self.dataset(), "random-16", 42, 512)
        resumed.load_state_dict(state)
        torch.set_rng_state(rng)
        self.assertEqual(expected, list(itertools.islice(resumed, 100)))

    def test_budget_optimizer_scheduler_and_checkpoint_accounting(self):
        for strategy in STRATEGIES:
            trainer, parsed = self.tiny_trainer(strategy, self.root / strategy)
            trainer.train()
            checkpoint = load_checkpoint(parsed.models_dir / "model_last.pth")
            self.assertEqual(checkpoint["sampling_ablation"]["total_optimizer_steps"], 4)
            self.assertEqual(checkpoint["sampling_ablation"]["crop_exposures"], 128)
            self.assertEqual(checkpoint["lr_scheduler"]["last_epoch"], 2)
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 1e-6)
            summary = json.loads((parsed.models_dir / "summary.json").read_text())
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["best"]["total_optimizer_steps"] % 2, 0)
            self.assertIn("val_boundary_iou_forest", summary["last"])
            self.assertIn("gap_f1_forest", summary["last"])

    def tiny_trainer(self, strategy, output, epochs=2, patience=10, resume=None):
        class TinyUNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(18, 2, 1)
                self.dropout = torch.nn.Dropout2d(0.6)

            def forward(self, x):
                logits = self.conv(self.dropout(x))
                return logits, logits.softmax(1)

        config = {"name": "tiny", "seed": 42, "arch": {"type": "TinyUNet", "args": {}},
                "optimizer": {"type": "AdamW", "args": {"lr": 3e-4, "weight_decay": 1e-4}},
                "lr_scheduler": {"type": "CosineAnnealingLR", "args": {"T_max": epochs, "eta_min": 1e-6}},
                "trainer": {"save_dir": str(output / "runs" / strategy), "epochs": epochs,
                    "save_period": 1, "verbosity": 0, "monitor": "min val_loss", "early_stop": patience,
                    "precision": "fp32", "amp": False, "mask_unknown_labels": True,
                    "unknown_label": 0, "ignore_index": -100, "grad_clip_max_norm": 0.5},
                "sampling_ablation": {"strategy": strategy, "updates_per_budget_epoch": 2,
                    "max_optimizer_steps": epochs * 2, "output_root": str(output)}}
        parsed = ConfigParser(config, resume=resume, run_id="tiny")
        train_loader = self.loader(strategy)
        train_loader.crop_sampler.history = parsed.models_dir / "sampling_history.jsonl"
        model = TinyUNet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        trainer = BudgetTrainer(model, focal_loss2d, [], optimizer, config=parsed,
                device=torch.device("cpu"), data_loader=train_loader,
                valid_data_loader=DataLoader(self.dataset(mode="test"), batch_size=32),
                lr_scheduler=scheduler)
        return trainer, parsed

    def test_full_checkpoint_resume_matches_uninterrupted_training(self):
        for strategy in STRATEGIES:
            torch.manual_seed(42)
            np.random.seed(42)
            full, full_config = self.tiny_trainer(strategy, self.root / (strategy + "-full"))
            full.train()
            torch.manual_seed(42)
            np.random.seed(42)
            split, split_config = self.tiny_trainer(strategy, self.root / (strategy + "-resume"))
            log = split._train_epoch(1)
            split.mnt_best = log["val_loss"]
            split._save_checkpoint(1, save_best=True, is_last=True)
            split.close_tensorboard()
            resumed, _ = self.tiny_trainer(strategy, self.root / (strategy + "-resume"),
                resume=split_config.models_dir / "model_last.pth")
            resumed.train()
            for key, tensor in full.model.state_dict().items():
                self.assertTrue(torch.equal(tensor, resumed.model.state_dict()[key]), key)
            self.assertEqual(full.total_optimizer_steps, resumed.total_optimizer_steps)
            self.assertEqual(full.crop_exposures, resumed.crop_exposures)
            self.assertEqual(full.lr_scheduler.state_dict(), resumed.lr_scheduler.state_dict())
            self.assertEqual(full.budget_loader.crop_sampler.state_dict(), resumed.budget_loader.crop_sampler.state_dict())

    def test_early_stopping_counts_matched_validation_intervals(self):
        trainer, config = self.tiny_trainer("random-8", self.root / "stopping", epochs=60, patience=2)
        real_validation = trainer._valid_epoch
        def unchanged_validation(loader):
            metrics = real_validation(loader)
            metrics["loss"] = 0.5
            return metrics
        trainer._valid_epoch = unchanged_validation
        trainer.train()
        self.assertEqual(trainer.total_optimizer_steps, 6)  # best at interval 1, stop after intervals 2/3
        summary = json.loads((config.models_dir / "summary.json").read_text())
        self.assertEqual(summary["stop_reason"], "early_stopping")
        self.assertEqual(summary["best"]["budget_epoch"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
