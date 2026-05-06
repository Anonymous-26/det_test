from __future__ import annotations

from omnirgb.encoders.base import Encoder
from omnirgb.encoders.resnet import ResNetEncoder
from omnirgb.encoders.simple import SimpleEncoder
from omnirgb.encoders.torchvision_features import SPECS, TorchvisionFeatureEncoder


def build_encoder(name: str, pretrained: bool) -> Encoder:
    if name == "simple":
        return SimpleEncoder(pretrained=pretrained)
    if name in {"resnet34", "resnet50"}:
        return ResNetEncoder(name, pretrained=pretrained)
    if name in SPECS:
        return TorchvisionFeatureEncoder(name, pretrained=pretrained)
    supported = ["simple", "resnet34", "resnet50", *SPECS.keys()]
    raise NotImplementedError(f"Unsupported encoder '{name}'. Supported encoders: {', '.join(supported)}")

