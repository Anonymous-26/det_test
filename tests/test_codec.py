import numpy as np

from omnirgb.codec import Box, decode_array, encode_boxes
from omnirgb.evaluation.voc import evaluate_voc


def test_encode_boxes_sets_class_heatmap_and_size_channels():
    target = encode_boxes([Box(4, 6, 12, 18, class_id=1)], (24, 32), num_classes=3)

    assert target.shape == (5, 24, 32)
    assert target[1, 12, 8] == np.max(target[1])
    assert target[3, 12, 8] == 8 / 32
    assert target[4, 12, 8] == 12 / 24
    assert np.max(target[0]) == 0


def test_decode_array_returns_local_maximum_box():
    pred = np.zeros((3, 20, 20), dtype=np.float32)
    pred[0, 10, 11] = 0.9
    pred[1, 10, 11] = 0.4
    pred[2, 10, 11] = 0.5

    detections = decode_array(pred, confidence=0.3, max_detections=10)

    assert len(detections) == 1
    assert detections[0]["class_id"] == 0
    assert detections[0]["xmin"] == 7
    assert detections[0]["ymin"] == 5
    assert detections[0]["xmax"] == 15
    assert detections[0]["ymax"] == 15


def test_evaluate_voc_counts_matched_detection():
    predictions = {"a": [{"class_id": 0, "score": 0.9, "xmin": 1, "ymin": 1, "xmax": 9, "ymax": 9}]}
    ground_truths = {"a": [Box(1, 1, 9, 9, class_id=0)]}

    metrics = evaluate_voc(predictions, ground_truths, num_classes=1)

    assert metrics["mAP"] == 1.0
    assert metrics["AP"] == [1.0]
