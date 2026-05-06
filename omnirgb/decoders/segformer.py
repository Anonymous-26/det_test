from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from omnirgb.layers import ConvBlock


class SegFormerDecoder(nn.Module):
    def __init__(self, channels: list[int], out_channels: int, decoder_channels: int = 256) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(ch, decoder_channels, 1) for ch in channels])
        self.fuse = nn.Sequential(
            ConvBlock(decoder_channels * len(channels), decoder_channels),
            nn.Conv2d(decoder_channels, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        target_size = features[0].shape[-2:]
        projected = [
            F.interpolate(proj(feature), size=target_size, mode="bilinear", align_corners=False)
            for proj, feature in zip(self.proj, features, strict=True)
        ]
        x = self.fuse(torch.cat(projected, dim=1))
        return F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)

