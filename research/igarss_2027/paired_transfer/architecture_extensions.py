"""Existing lab architectures adapted to the six-band paired matrix."""

from pathlib import Path

from torch import nn

from .protocol import ROOT, file_digest, read_json


EXTENSION_MODELS = ("unet-se", "unet-mff-se", "segformer")
EXTENSION_RATES = {"unet-se": 0.0003, "unet-mff-se": 0.0003, "segformer": 0.00006}
CONFIG = {"unet-se": "UNetSE_MS.json", "unet-mff-se": "UNetMFFSE_MS.json",
          "segformer": "CustomSegformer_MS.json"}
SEGFORMER_PIN = (ROOT / "Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree"
                 / "rgb-segformer/pretrained.json")


def config_path(name):
    return ROOT / "config/protocol_v3" / CONFIG[name]


def segformer_snapshot():
    pin = read_json(SEGFORMER_PIN)
    snapshot = Path(pin["snapshot_path"])
    if snapshot.name != pin["revision"]:
        raise ValueError("SegFormer snapshot revision differs from the archived recipe")
    for filename, expected in pin["files"].items():
        if file_digest(snapshot / filename) != expected:
            raise ValueError(f"SegFormer ImageNet weights changed: {filename}")
    return snapshot


class BinaryLogitAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        logits, _ = self.model(image)
        return logits[:, 1] - logits[:, 0]


def build_extension(name, device):
    args = {**read_json(config_path(name))["arch"]["args"], "input_channels": 6}
    if name == "unet-se":
        from model.models.unet import UNet
        model = UNet(use_se=True, dropout_p=0.6, **args)
    elif name == "unet-mff-se":
        from model.models.unet_mff_se import UNetMFFSE
        model = UNetMFFSE(dropout_p=0.6, **args)
    else:
        from model.models.segformer import CustomSegformer
        args["base_model"] = str(segformer_snapshot())
        model = CustomSegformer(**args)
    return BinaryLogitAdapter(model).to(device)
