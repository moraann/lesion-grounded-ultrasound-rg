"""Paired image/target transforms for lesion detection datasets."""

from __future__ import annotations

import torch
from torch import Tensor

Target = dict[str, Tensor]


class RandomHorizontalFlip:
    """Horizontally flip an image and its boxes/masks with probability ``p``."""

    def __init__(self, p: float = 0.5) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = p

    def __call__(self, image: Tensor, target: Target) -> tuple[Tensor, Target]:
        if torch.rand(()) >= self.p:
            return image, target

        width = image.shape[-1]
        image = image.flip(-1)
        target = {key: value.clone() for key, value in target.items()}

        boxes = target["boxes"]
        x1 = boxes[:, 0].clone()
        x2 = boxes[:, 2].clone()
        boxes[:, 0] = width - x2
        boxes[:, 2] = width - x1
        target["boxes"] = boxes
        target["masks"] = target["masks"].flip(-1)
        return image, target
