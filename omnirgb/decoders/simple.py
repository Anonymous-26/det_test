from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from omnirgb.layers import ConvBlock


class SimpleDecoder(nn.Module):
    def __init__(self, channels: list[int], out_channels: int, decoder_channels: int = 128) -> None:
        super().__init__()
        self.proj = ConvBlock(channels[-1], decoder_channels)
        self.head = nn.Sequential(ConvBlock(decoder_channels, decoder_channels // 2), nn.Conv2d(decoder_channels // 2, out_channels, 1), nn.Sigmoid())

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        x = F.interpolate(self.proj(features[-1]), size=output_size, mode="bilinear", align_corners=False)
        return self.head(x)

