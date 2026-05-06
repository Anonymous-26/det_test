from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet50


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class SimpleOmniRGBNet(nn.Module):
    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(3, 32, 2),
            ConvBlock(32, 64, 2),
            ConvBlock(64, 128, 2),
            ConvBlock(128, 256, 2),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(256, 128),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(128, 64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(64, 32),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(32, 32),
            nn.Conv2d(32, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ResNet50Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        backbone = resnet50(weights=None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


class FPNDecoder(nn.Module):
    def __init__(self, out_channels: int, feature_channels: int = 256) -> None:
        super().__init__()
        self.lateral2 = nn.Conv2d(256, feature_channels, 1)
        self.lateral3 = nn.Conv2d(512, feature_channels, 1)
        self.lateral4 = nn.Conv2d(1024, feature_channels, 1)
        self.lateral5 = nn.Conv2d(2048, feature_channels, 1)
        self.smooth2 = ConvBlock(feature_channels, feature_channels)
        self.head = nn.Sequential(
            ConvBlock(feature_channels, 128),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(128, 64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(64, 64),
            nn.Conv2d(64, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        c2, c3, c4, c5 = features
        p5 = self.lateral5(c5)
        p4 = self.lateral4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lateral3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lateral2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        out = self.head(self.smooth2(p2))
        if out.shape[-2:] != output_size:
            out = F.interpolate(out, size=output_size, mode="bilinear", align_corners=False)
        return out


class ResNetFPNOmniRGBNet(nn.Module):
    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.encoder = ResNet50Encoder()
        self.decoder = FPNDecoder(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x), x.shape[-2:])


def build_model(encoder: str, decoder: str, out_channels: int) -> nn.Module:
    if encoder == "simple" and decoder == "simple":
        return SimpleOmniRGBNet(out_channels)
    if encoder == "resnet50" and decoder == "fpn":
        return ResNetFPNOmniRGBNet(out_channels)
    raise NotImplementedError(
        "Supported model combinations are encoder=simple, decoder=simple and encoder=resnet50, decoder=fpn."
    )
