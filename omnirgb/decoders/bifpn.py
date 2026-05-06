from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from omnirgb.layers import ConvBlock


class BiFPNDecoder(nn.Module):
    def __init__(self, channels: list[int], out_channels: int, decoder_channels: int = 128) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(ch, decoder_channels, 1) for ch in channels])
        self.refine = nn.ModuleList([ConvBlock(decoder_channels, decoder_channels) for _ in channels])
        self.head = nn.Sequential(
            ConvBlock(decoder_channels, decoder_channels),
            nn.Conv2d(decoder_channels, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        feats = [proj(feature) for proj, feature in zip(self.proj, features, strict=True)]
        top_down = [feats[-1]]
        for feat in reversed(feats[:-1]):
            top_down.append(feat + F.interpolate(top_down[-1], size=feat.shape[-2:], mode="nearest"))
        top_down = list(reversed(top_down))
        bottom_up = [top_down[0]]
        for feat, td in zip(feats[1:], top_down[1:], strict=True):
            down = F.interpolate(bottom_up[-1], size=td.shape[-2:], mode="nearest")
            bottom_up.append(feat + td + down)
        x = self.refine[0](bottom_up[0])
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.head(x)

