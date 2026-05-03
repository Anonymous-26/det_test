from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Config:
    data: dict[str, Any]

    @property
    def num_classes(self) -> int:
        return len(self.data["dataset"]["classes"])

    @property
    def output_channels(self) -> int:
        mode = self.data["model"].get("output_mode", "multiclass")
        return self.num_classes + 2 if mode == "multiclass" else 3

    @property
    def image_size(self) -> tuple[int, int]:
        h, w = self.data["model"]["input_size"]
        return int(h), int(w)


def load_config(path: str | Path) -> Config:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data["dataset"]["name"].lower() == "coco":
        raise NotImplementedError("COCO is selectable in config, but this implementation currently supports VOC only.")
    return Config(data)

