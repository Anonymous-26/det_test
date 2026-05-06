from __future__ import annotations

import argparse

import numpy as np
from PIL import Image
import torch

from omnirgb.config import load_config
from omnirgb.decode import decode_tensor
from omnirgb.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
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
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()

    height, width = cfg.image_size
    image = Image.open(args.image).convert("RGB").resize((width, height), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(tensor)
    detections = decode_tensor(pred, cfg.data["decode"]["confidence"], cfg.data["decode"]["max_detections"])[0]
    classes = cfg.data["dataset"]["classes"]
    for det in detections:
        print({**det, "class_name": classes[int(det["class_id"])]})


if __name__ == "__main__":
    main()
