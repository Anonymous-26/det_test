from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    class_id: int = 0


def encode_boxes(
    boxes: list[Box],
    image_size: tuple[int, int],
    num_classes: int,
    min_sigma: float = 1.5,
) -> np.ndarray:
    height, width = image_size
    target = np.zeros((num_classes + 2, height, width), dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]

    for box in boxes:
        bw = max(1.0, box.xmax - box.xmin)
        bh = max(1.0, box.ymax - box.ymin)
        cx = (box.xmin + box.xmax) * 0.5
        cy = (box.ymin + box.ymax) * 0.5
        sigma = max(min_sigma, min(bw, bh) / 6.0)
        heatmap = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))

        cls = int(box.class_id)
        target[cls] = np.maximum(target[cls], heatmap)
        mask = heatmap > np.exp(-2.0)
        target[num_classes][mask] = bw / width
        target[num_classes + 1][mask] = bh / height

    return target


def decode_array(
    pred: np.ndarray,
    confidence: float,
    max_detections: int,
) -> list[dict[str, float | int]]:
    if pred.ndim != 3:
        raise ValueError("prediction must have shape (C, H, W)")

    channels, height, width = pred.shape
    num_classes = channels - 2
    heatmaps = pred[:num_classes]
    size_w = pred[num_classes]
    size_h = pred[num_classes + 1]
    detections: list[dict[str, float | int]] = []

    for class_id in range(num_classes):
        heatmap = heatmaps[class_id]
        padded = np.pad(heatmap, 1, mode="constant")
        local_max = np.zeros_like(heatmap, dtype=bool)
        for dy in range(3):
            for dx in range(3):
                local_max |= heatmap < padded[dy : dy + height, dx : dx + width]
        ys, xs = np.where((~local_max) & (heatmap >= confidence))
        for y, x in zip(ys, xs, strict=False):
            bw = float(size_w[y, x] * width)
            bh = float(size_h[y, x] * height)
            detections.append(
                {
                    "class_id": class_id,
                    "score": float(heatmap[y, x]),
                    "xmin": max(0.0, x - bw / 2.0),
                    "ymin": max(0.0, y - bh / 2.0),
                    "xmax": min(float(width), x + bw / 2.0),
                    "ymax": min(float(height), y + bh / 2.0),
                }
            )

    detections.sort(key=lambda item: float(item["score"]), reverse=True)
    return detections[:max_detections]

