from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from omnirgb.layers import ConvBlock


class UNetDecoder(nn.Module):
    def __init__(self, channels: list[int], out_channels: int, decoder_channels: int = 256) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(ch, decoder_channels, 1) for ch in channels])
        self.fuse = nn.ModuleList([ConvBlock(decoder_channels * 2, decoder_channels) for _ in range(len(channels) - 1)])
        self.head = nn.Sequential(
            ConvBlock(decoder_channels, decoder_channels // 2),
            nn.Conv2d(decoder_channels // 2, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        projected = [proj(feature) for proj, feature in zip(self.proj, features, strict=True)]
        x = projected[-1]
        for skip, fuse in zip(reversed(projected[:-1]), self.fuse, strict=True):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = fuse(torch.cat([x, skip], dim=1))
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.head(x)

