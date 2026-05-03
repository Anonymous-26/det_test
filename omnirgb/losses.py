from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class OmniRGBLoss(nn.Module):
    def __init__(self, num_classes: int, center_weight: float = 1.0, size_weight: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.center_weight = center_weight
        self.size_weight = size_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        center_loss = F.mse_loss(pred[:, : self.num_classes], target[:, : self.num_classes])
        size_loss = F.mse_loss(pred[:, self.num_classes :], target[:, self.num_classes :])
        return self.center_weight * center_loss + self.size_weight * size_loss

