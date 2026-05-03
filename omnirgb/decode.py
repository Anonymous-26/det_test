from __future__ import annotations

import torch


def decode_tensor(pred: torch.Tensor, confidence: float, max_detections: int) -> list[list[dict[str, float | int]]]:
    from omnirgb.codec import decode_array

    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
    return [decode_array(item.detach().cpu().numpy(), confidence, max_detections) for item in pred]

