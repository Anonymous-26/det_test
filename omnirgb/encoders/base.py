from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class EncoderOutput:
    features: list[torch.Tensor]
    channels: list[int]


class Encoder(nn.Module):
    channels: list[int]

