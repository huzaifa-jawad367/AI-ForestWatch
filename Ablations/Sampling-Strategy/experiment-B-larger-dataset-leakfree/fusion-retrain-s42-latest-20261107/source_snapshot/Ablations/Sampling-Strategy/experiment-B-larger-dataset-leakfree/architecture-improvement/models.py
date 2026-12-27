"""Isolated MFF experiments; the repository's production models are unchanged."""
from __future__ import annotations

import torch
from torch import nn
from model.models.unet import UNet
from model.models.se_blocks import MFFBlock


class EfficientMFFBlock(MFFBlock):
    def forward(self, features, target_size):
        # A linear 1x1 projection commutes with bilinear spatial interpolation.
        # Resize first to avoid a 512-channel full-resolution temporary tensor.
        projected = []
        for proj, f in zip(self.proj_convs, features):
            resize_first = proj.in_channels * target_size[0] * target_size[1] < proj.out_channels * f.shape[2] * f.shape[3]
            if resize_first:
                x = proj(nn.functional.interpolate(f, size=target_size, mode='bilinear', align_corners=False))
            else:
                x = nn.functional.interpolate(proj(f), size=target_size, mode='bilinear', align_corners=False)
            projected.append(x)
        x = torch.cat(projected, dim=1)
        return self.relu(self.bn2(self.conv3x3(self.relu(self.bn1(self.conv1x1(x))))))


class ResearchUNet(UNet):
    def __init__(self, input_channels=18, num_classes=2, topology='ENC_4_DEC_4',
                 use_mff=False, use_se=False, full_width=False, residual_mff=False,
                 identity_se=False, se_flags=None, se_reduction=16, dropout_p=0.6,
                 input_mean=None, input_std=None, input_clip=10.0):
        self.residual_mff = residual_mff
        super().__init__(topology, input_channels, num_classes, use_mff=use_mff,
                         use_se=use_se, se_flags=se_flags, se_reduction=se_reduction,
                         legacy_mff=full_width, dropout_p=dropout_p,
                         input_mean=input_mean, input_std=input_std, input_clip=input_clip)
        if residual_mff and not (use_mff and full_width):
            raise ValueError('Residual MFF requires original skip widths')
        if use_mff and full_width:
            for index in range(1,5):
                block = getattr(self, f'mff{index}')
                with torch.random.fork_rng(devices=[]):
                    new = EfficientMFFBlock([64,128,256,512], block.out_channels)
                new.load_state_dict(block.state_dict(), strict=True)
                setattr(self, f'mff{index}', new)
        if residual_mff:
            self.fusion_scales = nn.ParameterList([nn.Parameter(torch.zeros(())) for _ in range(4)])
        if identity_se:
            from torchvision.ops import SqueezeExcitation
            for block in self.modules():
                if isinstance(block, SqueezeExcitation):
                    nn.init.zeros_(block.fc2.weight)
                    nn.init.zeros_(block.fc2.bias)
                    block.register_forward_hook(double_gate_output)

    def ENC_4_DEC_4(self, x_in):
        if not self.residual_mff:
            return super().ENC_4_DEC_4(x_in)
        x = self._maybe_se_input(self._normalize_input(x_in))
        a = self.encoder_1(x)
        b = self.encoder_2(self.max_pool(a))
        c = self.encoder_3(self.max_pool(self.dropout(b)))
        d = self.encoder_4(self.max_pool(c))
        x = self.max_pool(self.dropout(d))
        x = self.activate(self.mid_conv_512_1024(x))
        x = self.activate(self.mid_conv_1024_1024(x))
        x = self._maybe_se_bottleneck(self.dropout(x))
        features = [a,b,c,d]
        skips = [f + scale.tanh() * getattr(self, f'mff{i+1}')(features, f.shape[2:]) for i, (f,scale) in enumerate(zip(features, self.fusion_scales))]
        for block, skip in zip((self.decoder_4,self.decoder_3,self.decoder_2,self.decoder_1), reversed(skips)):
            x = block(skip,x)
        x = self.binary_last_conv(x)
        return x, self.softmax(x)


def double_gate_output(module, inputs, output):
    # With zero final SE logits, 2*sigmoid(0) starts as an identity gate.
    return output * 2


def build_model(**kwargs):
    return ResearchUNet(**kwargs)


def architecture(mff=False, se=False, full=False, residual=False, identity=False, decoder=False):
    return dict(input_channels=18, num_classes=2, topology='ENC_4_DEC_4',
                use_mff=mff, use_se=se, full_width=full, residual_mff=residual,
                identity_se=identity, se_reduction=16, dropout_p=0.6,
                se_flags=dict(input=False, encoder=se, decoder=se and decoder, bottleneck=False))
