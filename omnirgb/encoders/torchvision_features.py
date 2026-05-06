from __future__ import annotations

import torch
from torch import nn
from torchvision.models import (
    ConvNeXt_Small_Weights,
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    Swin_S_Weights,
    Swin_T_Weights,
    convnext_small,
    convnext_tiny,
    efficientnet_b0,
    mobilenet_v3_large,
    swin_s,
    swin_t,
)
from torchvision.models.feature_extraction import create_feature_extractor

from omnirgb.encoders.base import Encoder


SPECS = {
    "convnext_tiny": {
        "factory": convnext_tiny,
        "weights": ConvNeXt_Tiny_Weights.DEFAULT,
        "nodes": {"features.1": "c2", "features.3": "c3", "features.5": "c4", "features.7": "c5"},
        "channels": [96, 192, 384, 768],
        "nhwc": False,
    },
    "convnext_small": {
        "factory": convnext_small,
        "weights": ConvNeXt_Small_Weights.DEFAULT,
        "nodes": {"features.1": "c2", "features.3": "c3", "features.5": "c4", "features.7": "c5"},
        "channels": [96, 192, 384, 768],
        "nhwc": False,
    },
    "mobilenet_v3_large": {
        "factory": mobilenet_v3_large,
        "weights": MobileNet_V3_Large_Weights.DEFAULT,
        "nodes": {"features.3.add": "c2", "features.6.add": "c3", "features.12.add": "c4", "features.16": "c5"},
        "channels": [24, 40, 112, 960],
        "nhwc": False,
    },
    "efficientnet_b0": {
        "factory": efficientnet_b0,
        "weights": EfficientNet_B0_Weights.DEFAULT,
        "nodes": {"features.2": "c2", "features.3": "c3", "features.5": "c4", "features.8": "c5"},
        "channels": [24, 40, 112, 1280],
        "nhwc": False,
    },
    "swin_t": {
        "factory": swin_t,
        "weights": Swin_T_Weights.DEFAULT,
        "nodes": {"features.1": "c2", "features.3": "c3", "features.5": "c4", "features.7": "c5"},
        "channels": [96, 192, 384, 768],
        "nhwc": True,
    },
    "swin_s": {
        "factory": swin_s,
        "weights": Swin_S_Weights.DEFAULT,
        "nodes": {"features.1": "c2", "features.3": "c3", "features.5": "c4", "features.7": "c5"},
        "channels": [96, 192, 384, 768],
        "nhwc": True,
    },
}


class TorchvisionFeatureEncoder(Encoder):
    def __init__(self, name: str, pretrained: bool) -> None:
        super().__init__()
        spec = SPECS[name]
        weights = spec["weights"] if pretrained else None
        self.extractor = create_feature_extractor(spec["factory"](weights=weights), return_nodes=spec["nodes"])
        self.channels = spec["channels"]
        self.nhwc = bool(spec["nhwc"])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs = self.extractor(x)
        features = [outputs[name] for name in ("c2", "c3", "c4", "c5")]
        if self.nhwc:
            features = [feature.permute(0, 3, 1, 2).contiguous() for feature in features]
        return features

