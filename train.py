from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from omnirgb.config import load_config
from omnirgb.data import VOCRGBDetection
from omnirgb.decode import decode_tensor
from evaluate import evaluate_model, print_metrics, save_metrics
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


def heatmap_to_image(heatmap: np.ndarray) -> Image.Image:
    heatmap = np.clip(heatmap, 0.0, 1.0)
    red = np.clip(3.0 * heatmap - 1.0, 0.0, 1.0)
    green = np.clip(3.0 * heatmap, 0.0, 1.0) - np.clip(3.0 * heatmap - 2.0, 0.0, 1.0)
    blue = np.clip(1.0 - 3.0 * heatmap, 0.0, 1.0)
    rgb = np.stack([red, green, blue], axis=-1)
    return Image.fromarray((rgb * 255.0).astype(np.uint8))


def center_heatmap(pred: torch.Tensor, num_classes: int) -> np.ndarray:
    return pred[:num_classes].detach().cpu().amax(dim=0).numpy()


def blend_heatmap(image: Image.Image, heatmap_image: Image.Image, alpha: float = 0.45) -> Image.Image:
    return Image.blend(image.convert("RGB"), heatmap_image.convert("RGB"), alpha)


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
    original_dir = inference_dir / "original"
    heatmap_dir = inference_dir / "heatmap"
    heatmap_overlay_dir = inference_dir / "heatmap_overlay"
    original_dir.mkdir(exist_ok=True)
    heatmap_dir.mkdir(exist_ok=True)
    heatmap_overlay_dir.mkdir(exist_ok=True)
    records = []
    samples = int(cfg.data["train"].get("inference_samples", 8))
    saved = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            pred = model(images)
            detections_batch = decode_tensor(
                pred,
                cfg.data["decode"]["confidence"],
                cfg.data["decode"]["max_detections"],
            )
            for idx, detections in enumerate(detections_batch):
                image_id = batch["image_id"][idx]
                image = tensor_to_image(batch["image"][idx])
                heatmap_image = heatmap_to_image(center_heatmap(pred[idx], cfg.num_classes))
                overlay = draw_detections(image, detections, cfg.data["dataset"]["classes"])
                heatmap_overlay = blend_heatmap(image, heatmap_image)
                image.save(original_dir / f"{image_id}.jpg")
                overlay.save(inference_dir / f"{image_id}.jpg")
                heatmap_image.save(heatmap_dir / f"{image_id}.jpg")
                heatmap_overlay.save(heatmap_overlay_dir / f"{image_id}.jpg")
                records.append({"image_id": image_id, "detections": detections})
                if writer is not None and saved == 3:
                    writer.add_image("inference/sample", np.asarray(overlay), epoch, dataformats="HWC")
                    writer.add_image("inference/center_heatmap", np.asarray(heatmap_image), epoch, dataformats="HWC")
                    writer.add_image("inference/heatmap_overlay", np.asarray(heatmap_overlay), epoch, dataformats="HWC")
                saved += 1
                if saved >= samples:
                    (inference_dir / "predictions.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
                    model.train()
                    return

    (inference_dir / "predictions.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    model.train()


def resolve_checkpoint(output_dir: Path, resume: bool, checkpoint: str | None) -> Path | None:
    if checkpoint:
        return Path(checkpoint)
    if resume:
        return output_dir / "last.pt"
    return None


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> int:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    if "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    return int(state.get("epoch", 0))


def should_run_validation(epoch: int, start_epoch: int, interval: int) -> bool:
    if start_epoch <= 0 or epoch < start_epoch:
        return False
    if interval <= 0:
        return epoch == start_epoch
    return (epoch - start_epoch) % interval == 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--start-epoch", type=int)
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
        min(train_cfg["batch_size"], int(train_cfg.get("inference_samples", 8))),
        train_cfg["workers"],
        shuffle=False,
        pin_memory=pin_memory,
    )
    model = build_model(
        cfg.data["model"]["encoder"],
        cfg.data["model"]["decoder"],
        cfg.output_channels,
        pretrained=bool(cfg.data["model"].get("pretrained", False)),
        decoder_channels=int(cfg.data["model"].get("decoder_channels", 256)),
    ).to(device)
    loss_fn = OmniRGBLoss(cfg.num_classes, train_cfg["center_weight"], train_cfg["size_weight"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"])
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, output_dir / "config.yaml")
    start_epoch = 0
    checkpoint_path = resolve_checkpoint(output_dir, args.resume, args.checkpoint)
    if checkpoint_path is not None:
        start_epoch = load_checkpoint(checkpoint_path, model, optimizer, device)
        print(f"Loaded checkpoint: {checkpoint_path} (start_epoch={start_epoch})")
    if args.start_epoch is not None:
        start_epoch = args.start_epoch
        print(f"Using explicit start_epoch={start_epoch}")
    writer = SummaryWriter(output_dir / "tensorboard") if SummaryWriter is not None else None
    if writer is None:
        print("TensorBoard is not installed. Install requirements.txt to enable loss monitoring.")

    for epoch in range(start_epoch, train_cfg["epochs"]):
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
        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg.data,
            },
            output_dir / "last.pt",
        )
        if (epoch + 1) % int(train_cfg.get("inference_interval", 10)) == 0:
            run_periodic_inference(model, inference_loader, device, cfg, epoch + 1, output_dir, writer)
        if should_run_validation(
            epoch + 1,
            int(train_cfg.get("eval_start_epoch", 0)),
            int(train_cfg.get("eval_interval", 0)),
        ):
            metrics = evaluate_model(model, cfg, device, dataset=eval_dataset, desc=f"validation epoch {epoch + 1}")
            metrics_path = output_dir / f"metrics_epoch_{epoch + 1:03d}.json"
            save_metrics(metrics, cfg.data["dataset"]["classes"], metrics_path)
            print_metrics(metrics, cfg.data["dataset"]["classes"])
            if writer is not None:
                writer.add_scalar("validation/mAP", float(metrics["mAP"]), epoch + 1)
        print(f"epoch={epoch + 1} loss={epoch_loss:.6f}")

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
