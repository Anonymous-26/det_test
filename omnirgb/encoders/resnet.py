from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet34_Weights, ResNet50_Weights, resnet34, resnet50

from omnirgb.encoders.base import Encoder


class ResNetEncoder(Encoder):
    def __init__(self, name: str, pretrained: bool) -> None:
        super().__init__()
        if name == "resnet34":
            weights = ResNet34_Weights.DEFAULT if pretrained else None
            backbone = resnet34(weights=weights)
            self.channels = [64, 128, 256, 512]
        elif name == "resnet50":
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            backbone = resnet50(weights=weights)
            self.channels = [256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported ResNet encoder: {name}")
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c2, c3, c4, c5]

