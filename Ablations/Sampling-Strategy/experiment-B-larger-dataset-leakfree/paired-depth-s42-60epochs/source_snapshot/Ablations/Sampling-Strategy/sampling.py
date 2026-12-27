"""Epoch crop sampling; reuse the unchanged v3 image/mask processing pipeline."""

import hashlib
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler


STRATEGIES = {"baseline": 256, "random-32": 32, "random-16": 16, "random-8": 8}


def valid_origins(mask, crop_size):
    """In-bounds origins with at least one known pixel; never favour a class."""
    known = np.isin(mask, (1, 2)).astype(np.int64)
    integral = np.pad(known, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    counts = (integral[crop_size:, crop_size:] - integral[:-crop_size, crop_size:]
              - integral[crop_size:, :-crop_size] + integral[:-crop_size, :-crop_size])
    return np.argwhere(counts > 0)


class CoordinateDataset(Dataset):
    """Resolve sampler coordinates, then call BaseTrainDataset.__getitem__ verbatim.

    num_workers=0 is required, matching the reference run. There is one synchronous
    lookup at a time, so the singleton coordinate slot cannot race or be prefetched.
    Normalization, unknown labels, and the existing A1 paired flips are unchanged.
    """

    def __init__(self, original, diagnostic_sample):
        self.original = original
        self.diagnostic_sample = diagnostic_sample
        original.all_images = [diagnostic_sample]
        original.total_images = 1

    def __getitem__(self, coordinate):
        if isinstance(coordinate, int):  # train.main's pre-training shape diagnostics
            coordinate = self.diagnostic_sample
        self.original.all_images[0] = coordinate
        return self.original[0]

    def __len__(self):
        return 1


class EpochCropSampler(Sampler):
    """Stream shuffled sampling epochs without partial batches at their boundaries.

    Each random sampling epoch visits every source tile exactly K times. Its last
    samples share a batch with the next epoch when needed (K=8/16). Stream state is
    saved at validation boundaries so resumed sampling remains identical.
    """

    def __init__(self, source_dataset, strategy, seed, reference_crops, history=None):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        self.strategy, self.seed = strategy, seed
        self.reference_crops = reference_crops
        self.paths = list(source_dataset.data_list)
        self.dense = list(source_dataset.all_images)
        self.crop_size = source_dataset.model_input_size
        self.history = history
        self.origins = {}
        self.valid_origin_counts = {}
        if strategy != "baseline":
            for path in self.paths:
                origins = valid_origins(source_dataset.cache[path][1], self.crop_size)
                if len(origins) < STRATEGIES[strategy]:
                    raise ValueError(f"{path} has too few valid crop origins: {len(origins)}")
                self.origins[path] = origins
                self.valid_origin_counts[path] = len(origins)
        self.sampling_epoch = 0
        self.plan = []
        self.order = []
        self.cursor = 0
        self.exposures = {path: 0 for path in self.paths}

    def _next_epoch(self):
        self.sampling_epoch += 1
        if self.strategy == "baseline":
            self.plan = self.dense
        else:
            # Independent coordinate RNG does not consume augmentation/model RNG.
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.sampling_epoch]))
            self.plan = []
            for path in self.paths:
                origins = self.origins[path]
                selected = rng.choice(len(origins), STRATEGIES[self.strategy], replace=False)
                self.plan.extend((path, int(origins[i, 0]), int(origins[i, 1])) for i in selected)
        # Same shuffle implementation as the existing loader; consumes a torch
        # seed once per sampling epoch, independently of coordinate generation.
        self.order = list(RandomSampler(self.plan))
        self.cursor = 0
        if self.history is not None:
            digest = hashlib.sha256(json.dumps(self.plan, separators=(",", ":")).encode()).hexdigest()
            with self.history.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"sampling_epoch": self.sampling_epoch,
                                         "crops": len(self.plan), "coordinates_sha256": digest}) + "\n")

    def __iter__(self):
        while True:
            if self.cursor == len(self.order):
                self._next_epoch()
            coordinate = self.plan[self.order[self.cursor]]
            self.cursor += 1
            self.exposures[coordinate[0]] += 1
            yield coordinate

    def __len__(self):
        return self.reference_crops

    @property
    def sampling_epoch_progress(self):
        if not self.order:
            return 0.0
        return self.sampling_epoch - 1 + self.cursor / len(self.order)

    def state_dict(self):
        return {"strategy": self.strategy, "seed": self.seed,
                "sampling_epoch": self.sampling_epoch, "plan": self.plan,
                "order": self.order, "cursor": self.cursor,
                "exposures": self.exposures}

    def load_state_dict(self, state):
        if state["strategy"] != self.strategy or state["seed"] != self.seed:
            raise ValueError("Cannot resume a different sampling strategy or seed")
        self.sampling_epoch = state["sampling_epoch"]
        self.plan = [tuple(row) for row in state["plan"]]
        self.order = state["order"]
        self.cursor = state["cursor"]
        self.exposures = {str(k): int(v) for k, v in state.get(
            "exposures", {path: 0 for path in self.paths}).items()}


def make_loader(original_loader, strategy, seed, history=None):
    if original_loader.num_workers != 0:
        raise ValueError("This isolated ablation retains the reference num_workers=0")
    original = original_loader.dataset
    reference_crops = len(original.all_images)
    if reference_crops != 256 * len(original.data_list):
        raise ValueError("Expected exactly 256 frozen baseline crops per source tile")
    sampler = EpochCropSampler(original, strategy, seed, reference_crops, history)
    dataset = CoordinateDataset(original, original.all_images[0])
    loader = DataLoader(dataset, batch_size=original_loader.batch_size, sampler=sampler,
                        num_workers=0, pin_memory=original_loader.pin_memory)
    loader.n_samples = reference_crops
    loader.crop_sampler = sampler
    loader.exposure_tracker = sampler
    return loader
