from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from omnirgb.layers import ConvBlock


class UPerNetDecoder(nn.Module):
    def __init__(self, channels: list[int], out_channels: int, decoder_channels: int = 256) -> None:
        super().__init__()
        self.ppm_scales = (1, 2, 3, 6)
        self.ppm = nn.ModuleList([nn.Conv2d(channels[-1], decoder_channels, 1) for _ in self.ppm_scales])
        self.ppm_fuse = ConvBlock(channels[-1] + decoder_channels * len(self.ppm_scales), decoder_channels)
        self.laterals = nn.ModuleList([nn.Conv2d(ch, decoder_channels, 1) for ch in channels[:-1]])
        self.head = nn.Sequential(
            ConvBlock(decoder_channels * len(channels), decoder_channels),
            nn.Conv2d(decoder_channels, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        deepest = features[-1]
        ppm_features = [deepest]
        for scale, proj in zip(self.ppm_scales, self.ppm, strict=True):
            pooled = F.adaptive_avg_pool2d(deepest, scale)
            ppm_features.append(F.interpolate(proj(pooled), size=deepest.shape[-2:], mode="bilinear", align_corners=False))
        top = self.ppm_fuse(torch.cat(ppm_features, dim=1))
        target_size = features[0].shape[-2:]
        outputs = [F.interpolate(top, size=target_size, mode="bilinear", align_corners=False)]
        for lateral, feature in zip(self.laterals, features[:-1], strict=True):
            outputs.append(F.interpolate(lateral(feature), size=target_size, mode="bilinear", align_corners=False))
        x = self.head(torch.cat(outputs, dim=1))
        return F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)

