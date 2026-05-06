from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from PIL import Image

from omnirgb.config import load_config
from omnirgb.data import VOCRGBDetection
from omnirgb.data.augment import resize
from omnirgb.data.voc import read_voc_annotation
from omnirgb.decode import decode_tensor
from omnirgb.evaluation import evaluate_voc
from omnirgb.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = VOCRGBDetection(
        cfg.data["dataset"]["root"],
        cfg.data["dataset"].get("eval_set", "val"),
        cfg.data["dataset"]["classes"],
        cfg.image_size,
        train=False,
        year=cfg.data["dataset"].get("year"),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=cfg.data["train"]["workers"])
    model = build_model(
        cfg.data["model"]["encoder"],
        cfg.data["model"]["decoder"],
        cfg.output_channels,
        pretrained=False,
        decoder_channels=int(cfg.data["model"].get("decoder_channels", 256)),
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
    model.eval()

    predictions = {}
    ground_truths = {}
    class_map = {name: idx for idx, name in enumerate(cfg.data["dataset"]["classes"])}
    with torch.no_grad():
        for batch in loader:
            pred = model(batch["image"].to(device))
            detections = decode_tensor(pred, cfg.data["decode"]["confidence"], cfg.data["decode"]["max_detections"])[0]
            image_id = batch["image_id"][0]
            predictions[image_id] = detections
            root = dataset.root
            image_path = root / "JPEGImages" / f"{image_id}.jpg"
            boxes = read_voc_annotation(root / "Annotations" / f"{image_id}.xml", class_map)
            image = Image.open(image_path)
            _, ground_truths[image_id] = resize(image, boxes, cfg.image_size)

    metrics = evaluate_voc(predictions, ground_truths, cfg.num_classes)
    for name, ap in zip(cfg.data["dataset"]["classes"], metrics["AP"], strict=False): # type: ignore
        if not math.isnan(ap):
            print(f"AP/{name}: {ap:.4f}")
    print(f"mAP: {metrics['mAP']:.4f}")


if __name__ == "__main__":
    main()
