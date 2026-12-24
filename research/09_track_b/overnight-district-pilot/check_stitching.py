"""CPU smoke test for Track B stitching and threshold metrics."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

entry = Path(__file__).with_name("sliding-window") / "evaluate.py"
sys.path.insert(0, str(entry.parents[4]))
spec = importlib.util.spec_from_file_location("stitched_evaluation", entry)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class SyntheticTile(Dataset):
    def __init__(self, *args, frozen_samples, **kwargs):
        self.samples = frozen_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        _, row, col = self.samples[index]
        score = probability[row:row + 128, col:col + 128]
        labels = raw_labels[row:row + 128, col:col + 128]
        return torch.from_numpy(score[None]), torch.from_numpy(labels)


class SyntheticModel(torch.nn.Module):
    def forward(self, image):
        scores = torch.cat((1 - image, image), dim=1)
        return scores, scores


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, cols = np.indices((256, 256))
    probability = np.where(cols < 128, 0.125, 0.875).astype(np.float32)
    raw_labels = np.where(cols < 128, 1, 2).astype(np.int64)
    raw_labels[rows == 0] = 0
    target = np.where(raw_labels == 0, 255, raw_labels - 1).astype(np.uint8)[None]
    data = SimpleNamespace(BaseTrainDataset=SyntheticTile, ToTensor=lambda: None)
    args = {"data_dir": ".", "bands": [0], "input_clip": None}
    stitched, _ = evaluation.predict(
        SyntheticModel().eval(), torch.device("cpu"), data, args,
        ["synthetic"], target, None, False,
    )
    assert len(evaluation.ORIGINS) == 289
    np.testing.assert_array_equal(stitched[0], probability)
    metrics = evaluation.at_threshold(target, stitched, 0.5)
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (
        32640, 0, 0, 32640,
    ), metrics
    curve = evaluation.curve(target, stitched)
    assert curve["ap"] == curve["auc"] == 1
    print("PASS: 289 stride-8 windows, pixel stitching, masked counts, AP and AUC")
