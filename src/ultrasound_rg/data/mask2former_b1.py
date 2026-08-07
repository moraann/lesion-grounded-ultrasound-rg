"""TN3K-to-Mask2Former training target adapter."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch import Tensor


def target_masks_to_instance_map(masks: Tensor) -> tuple[np.ndarray, dict[int, int]]:
    """Convert TN3K binary masks to instance IDs with one semantic lesion class."""
    if masks.ndim != 3:
        raise ValueError(f"Expected masks [N,H,W], got {tuple(masks.shape)}")
    if masks.shape[0] < 1:
        raise ValueError("B1 TN3K training requires at least one lesion mask")

    instance_map = torch.zeros(masks.shape[-2:], dtype=torch.int64)
    instance_to_class: dict[int, int] = {}
    for index, mask in enumerate(masks, start=1):
        foreground = mask.to(dtype=torch.bool, device="cpu")
        if not foreground.any():
            raise ValueError(f"Empty lesion mask at instance {index}")
        instance_map[foreground] = index
        instance_to_class[index] = 0

    return instance_map.numpy().astype(np.uint8), instance_to_class


class TN3KMask2FormerCollator:
    """Batch native-size TN3K samples with the local Mask2Former processor."""

    def __init__(self, processor) -> None:
        self.processor = processor

    def __call__(self, batch: Sequence[tuple[Tensor, dict[str, Tensor]]]):
        images = []
        instance_maps = []
        mappings = []
        for image, target in batch:
            images.append(TF.to_pil_image(image))
            instance_map, mapping = target_masks_to_instance_map(target["masks"])
            instance_maps.append(instance_map)
            mappings.append(mapping)

        encoded = self.processor(
            images=images,
            segmentation_maps=instance_maps,
            instance_id_to_semantic_id=mappings,
            ignore_index=0,
            reduce_labels=False,
            return_tensors="pt",
        )

        for labels in encoded["class_labels"]:
            if labels.numel() < 1 or not torch.all(labels == 0):
                raise RuntimeError(
                    "TN3K B1 expects every foreground instance to map to class id 0; "
                    f"got {labels.tolist()}"
                )
        return encoded
