from __future__ import annotations

from torch import nn

from omnirgb.decoders.bifpn import BiFPNDecoder
from omnirgb.decoders.fpn import FPNDecoder
from omnirgb.decoders.segformer import SegFormerDecoder
from omnirgb.decoders.simple import SimpleDecoder
from omnirgb.decoders.unet import UNetDecoder
from omnirgb.decoders.upernet import UPerNetDecoder


def build_decoder(name: str, channels: list[int], out_channels: int, decoder_channels: int) -> nn.Module:
    if name == "simple":
        return SimpleDecoder(channels, out_channels, decoder_channels)
    if name == "fpn":
        return FPNDecoder(channels, out_channels, decoder_channels)
    if name == "unet":
        return UNetDecoder(channels, out_channels, decoder_channels)
    if name == "bifpn":
        return BiFPNDecoder(channels, out_channels, decoder_channels)
    if name in {"segformer", "segformer_mlp"}:
        return SegFormerDecoder(channels, out_channels, decoder_channels)
    if name == "upernet":
        return UPerNetDecoder(channels, out_channels, decoder_channels)
    supported = ["simple", "fpn", "unet", "bifpn", "segformer", "upernet"]
    raise NotImplementedError(f"Unsupported decoder '{name}'. Supported decoders: {', '.join(supported)}")

