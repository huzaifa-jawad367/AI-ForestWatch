"""Pinned VMamba-Tiny feature extraction and six-band segmentation adapter."""

import ast
import importlib.util
import math
import sys
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from .protocol import OUTPUT, SIZE, read_json


ARTIFACTS = OUTPUT / "vmamba-upstream"
WEIGHT_FILE = "vmamba-tiny-s2l5.pth"
REVISION = "2ed52ead062a51a64521ed3871d52914bf532876"
WIDTHS = (96, 192, 384, 768)
FEATURE_SIZE = 14
FEATURE_CHANNELS = sum(WIDTHS)


def parallel_selective_scan(u, delta, A, B, C, D=None, delta_bias=None,
                            delta_softplus=True, oflex=True, *args, **kwargs):
    """Run the upstream recurrence via mambapy's PyTorch associative scan."""
    from mambapy.pscan import pscan

    dtype = u.dtype
    batch, groups, states, length = B.shape
    channels = u.shape[1] // groups
    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = F.softplus(delta)
    u, delta, A, B, C = (value.float() for value in (u, delta, A, B, C))
    decay = torch.exp(delta[..., None] * A[None, :, None])
    signal = (delta * u).reshape(batch, groups, channels, length)
    update = (signal.unsqueeze(3) * B.unsqueeze(2)).transpose(3, 4).reshape(
        batch, groups * channels, length, states)
    hidden = (update.transpose(1, 2) if length == 1 else
              pscan(decay.transpose(1, 2).contiguous(), update.transpose(1, 2).contiguous()))
    hidden = hidden.transpose(1, 2).reshape(batch, groups, channels, length, states)
    output = (hidden * C.transpose(2, 3).unsqueeze(2)).sum(dim=-1).reshape(
        batch, groups * channels, length)
    if D is not None:
        output = output + u * D.unsqueeze(-1)
    return output if oflex else output.to(dtype=dtype)


@lru_cache(maxsize=1)
def upstream():
    path = ARTIFACTS / "vmamba.py"
    spec = importlib.util.spec_from_file_location("igarss_vmamba_tiny_upstream", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        if importlib.util.find_spec("triton") is None:
            # The release guards Triton use, but declares this kernel unconditionally.
            source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            source.body = [node for node in source.body if not
                           (isinstance(node, ast.FunctionDef) and node.name == "triton_cross_scan_flex")]
            exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
            if module.WITH_TRITON:
                raise ValueError("VMamba failed to select its PyTorch cross-scan fallback")
        else:
            spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    reference = module.selective_scan_torch
    module.selective_scan_torch = parallel_selective_scan
    return module, reference


def verify_scan(device):
    """Check the fallback on non-power-of-two lengths against the released code."""
    _, reference = upstream()
    gen = torch.Generator(device="cpu").manual_seed(42)
    for length in (1, 9, 49):
        args = [torch.randn(shape, generator=gen).to(device) for shape in
                ((2, 12, length), (2, 12, length), (12, 3),
                 (2, 4, 3, length), (2, 4, 3, length), (12,), (12,))]
        args[2] = -args[2].abs()
        expected = reference(*args)
        observed = parallel_selective_scan(*args)
        torch.testing.assert_close(observed, expected, rtol=2e-5, atol=1e-5)


class VMambaFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        if read_json(ARTIFACTS / "upstream.json")["revision"] != REVISION:
            raise ValueError("VMamba source is not the pinned revision")
        module, _ = upstream()
        backbone = module.vmamba_tiny_s2l5(pretrained=False, channel_first=True)
        weights = torch.load(ARTIFACTS / WEIGHT_FILE, map_location="cpu", weights_only=True)
        backbone.load_state_dict(weights["model"], strict=True)
        conv = backbone.patch_embed[0]
        adapted = nn.Conv2d(6, conv.out_channels, conv.kernel_size, conv.stride, conv.padding)
        with torch.no_grad():
            bgr = conv.weight[:, [2, 1, 0]]
            infrared = conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
            adapted.weight.copy_(torch.cat((bgr, infrared), dim=1) / math.sqrt(2))
            adapted.bias.copy_(conv.bias)
        backbone.patch_embed[0] = adapted
        self.stem = backbone.patch_embed
        self.stages = backbone.layers
        self.requires_grad_(False).eval()

    @torch.inference_mode()
    def forward(self, image):
        x = self.stem(image)
        outputs = []
        for stage in self.stages:
            x = stage.blocks(x)
            normalized = F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],)).permute(0, 3, 1, 2)
            if x.shape[-1] >= FEATURE_SIZE:
                features = F.adaptive_avg_pool2d(normalized, (FEATURE_SIZE, FEATURE_SIZE))
            else:
                features = F.interpolate(normalized, size=(FEATURE_SIZE, FEATURE_SIZE),
                                         mode="bilinear", align_corners=False)
            outputs.append(features)
            x = stage.downsample(x)
        return torch.cat(outputs, dim=1)


class VMambaHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(FEATURE_CHANNELS, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, features):
        return F.interpolate(self.conv(features), size=(SIZE, SIZE),
                             mode="bilinear", align_corners=False)[:, 0]
