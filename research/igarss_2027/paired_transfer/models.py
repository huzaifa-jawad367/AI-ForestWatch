"""Model adapters for the common full-tile binary segmentation objective."""

import importlib.util

import torch
from torch import nn
from torch.nn import functional as F

from .protocol import IGNORE, MEAN, PRITHVI_REVISION, SIZE, STD, read_json


class UNetAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        from model.models.unet import UNet

        self.model = UNet(topology="ENC_4_DEC_4", input_channels=6, num_classes=2)

    def forward(self, image):
        logits, _ = self.model(image)
        return logits[:, 1] - logits[:, 0]


class PrithviHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1024, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, feature):
        return F.interpolate(self.conv(feature), size=(SIZE, SIZE),
                             mode="bilinear", align_corners=False)[:, 0]


def prithvi_files(directory):
    if directory.name != PRITHVI_REVISION:
        raise ValueError(f"Use the pinned official Prithvi snapshot {PRITHVI_REVISION}")
    return [directory / name for name in ("config.json", "prithvi_mae.py", "Prithvi_EO_V2_300M.pt")]


def load_encoder(directory, device):
    config_path, source, weights = prithvi_files(directory)
    config = read_json(config_path)["pretrained_cfg"]
    if (tuple(config["mean"]) != MEAN or tuple(config["std"]) != STD
            or config["bands"] != [f"B{i:02d}" for i in range(2, 8)]):
        raise ValueError("Prithvi checkpoint normalization or band order differs from protocol")
    spec = importlib.util.spec_from_file_location("igarss_pinned_prithvi", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    encoder = upstream.PrithviViT(**{**config, "num_frames": 1})
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if "model" in state:
        state = state["model"]
    state = {key.removeprefix("encoder."): value for key, value in state.items()
             if key.startswith("encoder.")}
    # The upstream positional buffer is deterministic and depends on frame count.
    state["pos_embed"] = encoder.pos_embed
    encoder.load_state_dict(state, strict=True)
    return encoder.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def encode(encoder, image):
    tokens = encoder.forward_features(image.unsqueeze(2))[-1]
    if tokens.shape[1:] != (197, 1024) or not torch.isfinite(tokens).all():
        raise ValueError(f"Expected 196 spatial tokens and one class token, got {tokens.shape}")
    return tokens[:, 1:].transpose(1, 2).reshape(-1, 1024, 14, 14).contiguous()


def masked_loss(logits, target):
    valid = target != IGNORE
    if not valid.any():
        raise ValueError("Batch has no supervised pixels")
    logits = logits[valid]
    labels = target[valid].float()
    cross_entropy = F.binary_cross_entropy_with_logits(logits, labels)
    probability = logits.sigmoid()
    intersection = (probability * labels).sum()
    dice = (2 * intersection + 1) / (probability.sum() + labels.sum() + 1)
    return cross_entropy + 1 - dice
