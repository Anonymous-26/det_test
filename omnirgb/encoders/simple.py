from __future__ import annotations

import torch
from torch import nn

from omnirgb.encoders.base import Encoder
from omnirgb.layers import ConvBlock


class SimpleEncoder(Encoder):
    channels = [32, 64, 128, 256]

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                ConvBlock(3, 32, 2),
                ConvBlock(32, 64, 2),
                ConvBlock(64, 128, 2),
                ConvBlock(128, 256, 2),
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        return features

