from __future__ import annotations

import random

from PIL import Image

from omnirgb.codec import Box


def resize(image: Image.Image, boxes: list[Box], size: tuple[int, int]) -> tuple[Image.Image, list[Box]]:
    height, width = size
    sx = width / image.width
    sy = height / image.height
    image = image.resize((width, height), Image.BILINEAR)
    scaled = [Box(b.xmin * sx, b.ymin * sy, b.xmax * sx, b.ymax * sy, b.class_id) for b in boxes]
    return image, scaled


def random_horizontal_flip(image: Image.Image, boxes: list[Box], p: float = 0.5) -> tuple[Image.Image, list[Box]]:
    if random.random() >= p:
        return image, boxes
    width = image.width
    flipped = [Box(width - b.xmax, b.ymin, width - b.xmin, b.ymax, b.class_id) for b in boxes]
    return image.transpose(Image.FLIP_LEFT_RIGHT), flipped

