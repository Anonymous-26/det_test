from __future__ import annotations

import torch
from torch import nn

from omnirgb.decoders import build_decoder
from omnirgb.encoders import build_encoder


class OmniRGBNet(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        decoder_name: str,
        out_channels: int,
        pretrained: bool = False,
        decoder_channels: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = build_encoder(encoder_name, pretrained=pretrained)
        self.decoder = build_decoder(decoder_name, self.encoder.channels, out_channels, decoder_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x), x.shape[-2:])


def build_model(
    encoder: str,
    decoder: str,
    out_channels: int,
    pretrained: bool = False,
    decoder_channels: int = 256,
) -> nn.Module:
    return OmniRGBNet(encoder, decoder, out_channels, pretrained=pretrained, decoder_channels=decoder_channels)

