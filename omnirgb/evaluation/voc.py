from __future__ import annotations

from collections import defaultdict

import numpy as np

from omnirgb.codec import Box


def iou(a: dict[str, float | int], b: Box) -> float:
    xmin = max(float(a["xmin"]), b.xmin)
    ymin = max(float(a["ymin"]), b.ymin)
    xmax = min(float(a["xmax"]), b.xmax)
    ymax = min(float(a["ymax"]), b.ymax)
    inter = max(0.0, xmax - xmin) * max(0.0, ymax - ymin)
    area_a = max(0.0, float(a["xmax"]) - float(a["xmin"])) * max(0.0, float(a["ymax"]) - float(a["ymin"]))
    area_b = max(0.0, b.xmax - b.xmin) * max(0.0, b.ymax - b.ymin)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def voc_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    ap = 0.0
    for threshold in np.arange(0.0, 1.1, 0.1):
        mask = recalls >= threshold
        ap += float(np.max(precisions[mask])) if np.any(mask) else 0.0
    return ap / 11.0


def evaluate_voc(
    predictions: dict[str, list[dict[str, float | int]]],
    ground_truths: dict[str, list[Box]],
    num_classes: int,
    iou_threshold: float = 0.5,
) -> dict[str, float | list[float]]:
    aps: list[float] = []
    for class_id in range(num_classes):
        class_preds = []
        total_gt = 0
        matched: dict[str, set[int]] = defaultdict(set)
        for image_id, boxes in ground_truths.items():
            total_gt += sum(1 for box in boxes if box.class_id == class_id)
            for pred in predictions.get(image_id, []):
                if int(pred["class_id"]) == class_id:
                    class_preds.append((image_id, pred))

        class_preds.sort(key=lambda item: float(item[1]["score"]), reverse=True)
        tp = np.zeros(len(class_preds), dtype=np.float32)
        fp = np.zeros(len(class_preds), dtype=np.float32)
        for idx, (image_id, pred) in enumerate(class_preds):
            candidates = [box for box in ground_truths[image_id] if box.class_id == class_id]
            overlaps = [iou(pred, box) for box in candidates]
            best = int(np.argmax(overlaps)) if overlaps else -1
            if best >= 0 and overlaps[best] >= iou_threshold and best not in matched[image_id]:
                tp[idx] = 1.0
                matched[image_id].add(best)
            else:
                fp[idx] = 1.0

        if total_gt == 0:
            aps.append(float("nan"))
            continue
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / total_gt
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        aps.append(voc_ap(recalls, precisions))

    valid = [ap for ap in aps if not np.isnan(ap)]
    return {"mAP": float(np.mean(valid)) if valid else 0.0, "AP": aps}
