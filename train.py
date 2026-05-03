from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from omnirgb.config import load_config
from omnirgb.data import VOCRGBDetection
from omnirgb.decode import decode_tensor
from omnirgb.losses import OmniRGBLoss
from omnirgb.model import build_model

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None


def make_loader(dataset: VOCRGBDetection, batch_size: int, workers: int, shuffle: bool, pin_memory: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().cpu().numpy()
    array = np.clip(array.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def draw_detections(image: Image.Image, detections: list[dict[str, float | int]], classes: list[str]) -> Image.Image:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    for det in detections:
        box = [float(det["xmin"]), float(det["ymin"]), float(det["xmax"]), float(det["ymax"])]
        label = f"{classes[int(det['class_id'])]} {float(det['score']):.2f}"
        draw.rectangle(box, outline="red", width=2)
        draw.text((box[0], max(0.0, box[1] - 10.0)), label, fill="red")
    return output


def run_periodic_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    cfg,
    epoch: int,
    output_dir: Path,
    writer,
) -> None:
    model.eval()
    inference_dir = output_dir / "inference" / f"epoch_{epoch:03d}"
    inference_dir.mkdir(parents=True, exist_ok=True)
    records = []
    samples = int(cfg.data["train"].get("inference_samples", 4))
    saved = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            detections_batch = decode_tensor(
                model(images),
                cfg.data["decode"]["confidence"],
                cfg.data["decode"]["max_detections"],
            )
            for idx, detections in enumerate(detections_batch):
                image_id = batch["image_id"][idx]
                image = tensor_to_image(batch["image"][idx])
                overlay = draw_detections(image, detections, cfg.data["dataset"]["classes"])
                overlay.save(inference_dir / f"{image_id}.jpg")
                records.append({"image_id": image_id, "detections": detections})
                if writer is not None and saved == 0:
                    writer.add_image("inference/sample", np.asarray(overlay), epoch, dataformats="HWC")
                saved += 1
                if saved >= samples:
                    (inference_dir / "predictions.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
                    model.train()
                    return

    (inference_dir / "predictions.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    model.train()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_cfg = cfg.data["train"]
    device = torch.device(train_cfg["device"] if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    dataset = VOCRGBDetection(
        cfg.data["dataset"]["root"],
        cfg.data["dataset"]["image_set"],
        cfg.data["dataset"]["classes"],
        cfg.image_size,
        train=True,
        year=cfg.data["dataset"].get("year"),
    )
    eval_dataset = VOCRGBDetection(
        cfg.data["dataset"]["root"],
        cfg.data["dataset"].get("eval_set", "val"),
        cfg.data["dataset"]["classes"],
        cfg.image_size,
        train=False,
        year=cfg.data["dataset"].get("year"),
    )
    loader = make_loader(dataset, train_cfg["batch_size"], train_cfg["workers"], shuffle=True, pin_memory=pin_memory)
    inference_loader = make_loader(
        eval_dataset,
        min(train_cfg["batch_size"], int(train_cfg.get("inference_samples", 4))),
        train_cfg["workers"],
        shuffle=False,
        pin_memory=pin_memory,
    )
    model = build_model(cfg.data["model"]["encoder"], cfg.data["model"]["decoder"], cfg.output_channels).to(device)
    loss_fn = OmniRGBLoss(cfg.num_classes, train_cfg["center_weight"], train_cfg["size_weight"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"])
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(output_dir / "tensorboard") if SummaryWriter is not None else None
    if writer is None:
        print("TensorBoard is not installed. Install requirements.txt to enable loss monitoring.")

    for epoch in range(train_cfg["epochs"]):
        model.train()
        running = 0.0
        progress = tqdm(loader, desc=f"epoch {epoch + 1}/{train_cfg['epochs']}")
        for step, batch in enumerate(progress):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            loss = loss_fn(model(images), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_value = float(loss.item())
            running += loss_value
            global_step = epoch * len(loader) + step
            if writer is not None:
                writer.add_scalar("loss/train_step", loss_value, global_step)
            progress.set_postfix(loss=f"{loss_value:.4f}")

        epoch_loss = running / max(1, len(loader))
        if writer is not None:
            writer.add_scalar("loss/train_epoch", epoch_loss, epoch + 1)
            writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch + 1)
        torch.save({"model": model.state_dict(), "config": cfg.data}, output_dir / "last.pt")
        if (epoch + 1) % int(train_cfg.get("inference_interval", 10)) == 0:
            run_periodic_inference(model, inference_loader, device, cfg, epoch + 1, output_dir, writer)
        print(f"epoch={epoch + 1} loss={epoch_loss:.6f}")

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
