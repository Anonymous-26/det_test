from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm

from omnirgb.config import load_config
from omnirgb.data import VOCRGBDetection
from omnirgb.data.augment import resize
from omnirgb.data.voc import read_voc_annotation
from omnirgb.decode import decode_tensor
from omnirgb.evaluation import evaluate_voc
from omnirgb.model import build_model


def build_eval_dataset(cfg) -> VOCRGBDetection:
    return VOCRGBDetection(
        cfg.data["dataset"]["root"],
        cfg.data["dataset"].get("eval_set", "val"),
        cfg.data["dataset"]["classes"],
        cfg.image_size,
        train=False,
        year=cfg.data["dataset"].get("year"),
    )


def evaluate_model(
    model: torch.nn.Module,
    cfg,
    device: torch.device,
    dataset: VOCRGBDetection | None = None,
    desc: str = "validation",
) -> dict[str, float | list[float]]:
    dataset = dataset or build_eval_dataset(cfg)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=cfg.data["train"]["workers"])
    predictions = {}
    ground_truths = {}
    class_map = {name: idx for idx, name in enumerate(cfg.data["dataset"]["classes"])}
    was_training = model.training
    model.eval()

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            pred = model(batch["image"].to(device))
            detections = decode_tensor(pred, cfg.data["decode"]["confidence"], cfg.data["decode"]["max_detections"])[0]
            image_id = batch["image_id"][0]
            predictions[image_id] = detections
            root = dataset.root
            image_path = root / "JPEGImages" / f"{image_id}.jpg"
            boxes = read_voc_annotation(root / "Annotations" / f"{image_id}.xml", class_map)
            image = Image.open(image_path)
            _, ground_truths[image_id] = resize(image, boxes, cfg.image_size)

    if was_training:
        model.train()
    return evaluate_voc(predictions, ground_truths, cfg.num_classes)


def print_metrics(metrics: dict[str, float | list[float]], classes: list[str]) -> None:
    aps = metrics["AP"]
    assert isinstance(aps, list)
    for name, ap in zip(classes, aps, strict=False):
        if not math.isnan(ap):
            print(f"AP/{name}: {ap:.4f}")
    print(f"mAP: {float(metrics['mAP']):.4f}")


def save_metrics(metrics: dict[str, float | list[float]], classes: list[str], path: Path) -> None:
    aps = metrics["AP"]
    assert isinstance(aps, list)
    serializable = {
        "mAP": float(metrics["mAP"]),
        "AP": {name: None if math.isnan(ap) else float(ap) for name, ap in zip(classes, aps, strict=False)},
    }
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        cfg.data["model"]["encoder"],
        cfg.data["model"]["decoder"],
        cfg.output_channels,
        pretrained=False,
        decoder_channels=int(cfg.data["model"].get("decoder_channels", 256)),
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
    metrics = evaluate_model(model, cfg, device)
    print_metrics(metrics, cfg.data["dataset"]["classes"])


if __name__ == "__main__":
    main()
