from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from omnirgb.codec import Box, encode_boxes
from omnirgb.data.augment import random_horizontal_flip, resize


class VOCRGBDetection(Dataset):
    def __init__(
        self,
        root: str | Path,
        image_set: str,
        classes: list[str],
        image_size: tuple[int, int],
        train: bool,
        year: str | None = None,
    ) -> None:
        self.root = resolve_voc_root(Path(root), year)
        self.classes = {name: idx for idx, name in enumerate(classes)}
        self.image_size = image_size
        self.train = train
        split = self.root / "ImageSets" / "Main" / f"{image_set}.txt"
        if not split.exists():
            raise FileNotFoundError(f"VOC split file not found: {split}")
        self.ids = [line.strip().split()[0] for line in split.read_text(encoding="utf-8").splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        image_id = self.ids[index]
        image = Image.open(self.root / "JPEGImages" / f"{image_id}.jpg").convert("RGB")
        boxes = read_voc_annotation(self.root / "Annotations" / f"{image_id}.xml", self.classes)
        if self.train:
            image, boxes = random_horizontal_flip(image, boxes)
        image, boxes = resize(image, boxes, self.image_size)

        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        target = encode_boxes(boxes, self.image_size, len(self.classes))
        return {
            "image": torch.from_numpy(array),
            "target": torch.from_numpy(target),
            "image_id": image_id,
        }


def resolve_voc_root(root: Path, year: str | None = None) -> Path:
    if (root / "ImageSets" / "Main").exists():
        return root
    if (root / "VOCdevkit").exists():
        root = root / "VOCdevkit"
    candidates = [root / year] if year else [root / "VOC2012", root / "VOC2007"]
    for candidate in candidates:
        if candidate and (candidate / "ImageSets" / "Main").exists():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"VOC dataset root not found. Expected ImageSets/Main under: {root} or one of: {searched}")


def read_voc_annotation(path: Path, classes: dict[str, int]) -> list[Box]:
    root = ET.parse(path).getroot()
    boxes: list[Box] = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in classes:
            continue
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        xmin = float(bbox.findtext("xmin", "0")) - 1.0
        ymin = float(bbox.findtext("ymin", "0")) - 1.0
        xmax = float(bbox.findtext("xmax", "0")) - 1.0
        ymax = float(bbox.findtext("ymax", "0")) - 1.0
        boxes.append(Box(xmin, ymin, xmax, ymax, classes[name]))
    return boxes
