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
    data = _load_yaml_with_base(Path(path))
    if data["dataset"]["name"].lower() == "coco":
        raise NotImplementedError("COCO is selectable in config, but this implementation currently supports VOC only.")
    return Config(data)


def _load_yaml_with_base(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    base = data.pop("base", None)
    if base is None:
        return data
    base_data = _load_yaml_with_base(path.parent / base)
    return _deep_merge(base_data, data)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
