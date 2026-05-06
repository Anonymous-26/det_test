from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from omnirgb.layers import ConvBlock


class FPNDecoder(nn.Module):
    def __init__(self, channels: list[int], out_channels: int, decoder_channels: int = 256) -> None:
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(ch, decoder_channels, 1) for ch in channels])
        self.smooth = ConvBlock(decoder_channels, decoder_channels)
        self.head = nn.Sequential(
            ConvBlock(decoder_channels, decoder_channels // 2),
            nn.Conv2d(decoder_channels // 2, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        pyramid = [lateral(feature) for lateral, feature in zip(self.laterals, features, strict=True)]
        x = pyramid[-1]
        for skip in reversed(pyramid[:-1]):
            x = skip + F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = F.interpolate(self.smooth(x), size=output_size, mode="bilinear", align_corners=False)
        return self.head(x)

