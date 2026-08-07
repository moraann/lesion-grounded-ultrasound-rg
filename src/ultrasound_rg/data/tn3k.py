"""TN3K adapter for lesion detection and instance segmentation."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

MASK_THRESHOLD = 128
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

Split = Literal["train", "val", "trainval", "test"]
Target = dict[str, Tensor]
Transform = Callable[[Tensor, Target], tuple[Tensor, Target]]


def binarize_mask(mask: np.ndarray, threshold: int = MASK_THRESHOLD) -> Tensor:
    """Convert an 8-bit TN3K mask to a {0, 1} UInt8 tensor."""
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape={mask.shape}")
    if not 0 <= threshold <= 255:
        raise ValueError(f"threshold must be in [0, 255], got {threshold}")
    return torch.from_numpy((mask >= threshold).astype(np.uint8, copy=False))


def mask_to_box(mask: Tensor) -> Tensor:
    """Return a half-open XYXY box enclosing one binary lesion mask."""
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask tensor, got shape={tuple(mask.shape)}")

    y, x = torch.where(mask > 0)
    if x.numel() == 0:
        raise ValueError("Cannot derive a bounding box from an empty mask")

    # x2/y2 are exclusive pixel boundaries, which guarantees x1 < x2 and
    # y1 < y2 even for a one-pixel-wide foreground region.
    return torch.tensor(
        [x.min().item(), y.min().item(), x.max().item() + 1, y.max().item() + 1],
        dtype=torch.float32,
    )


def _numeric_path_key(path: Path) -> tuple[int, int | str]:
    try:
        return (0, int(path.stem))
    except ValueError:
        return (1, path.stem)


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing TN3K directory: {directory}")
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=_numeric_path_key,
    )


def _pair_by_stem(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    images = _list_images(image_dir)
    masks = _list_images(mask_dir)

    mask_by_stem = {path.stem: path for path in masks}
    if len(mask_by_stem) != len(masks):
        raise ValueError(f"Duplicate mask stems in {mask_dir}")

    image_stems = [path.stem for path in images]
    if len(set(image_stems)) != len(image_stems):
        raise ValueError(f"Duplicate image stems in {image_dir}")

    missing_masks = sorted(set(image_stems) - set(mask_by_stem))
    extra_masks = sorted(set(mask_by_stem) - set(image_stems))
    if missing_masks or extra_masks:
        raise ValueError(
            "TN3K image/mask pairing mismatch: "
            f"missing_masks={missing_masks[:5]}, extra_masks={extra_masks[:5]}"
        )

    return [(path, mask_by_stem[path.stem]) for path in images]


class TN3KDataset(Dataset[tuple[Tensor, Target]]):
    """TN3K as one-lesion-per-image TorchVision detection targets.

    Raw spatial resolution is preserved. Resizing and augmentation belong to
    the model/training pipeline so small-lesion experiments remain explicit.
    """

    def __init__(
        self,
        root: str | Path,
        split: Split,
        *,
        fold: int = 0,
        mask_threshold: int = MASK_THRESHOLD,
        transforms: Transform | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.fold = fold
        self.mask_threshold = mask_threshold
        self.transforms = transforms

        if split not in {"train", "val", "trainval", "test"}:
            raise ValueError(f"Unsupported TN3K split: {split!r}")
        if not 0 <= mask_threshold <= 255:
            raise ValueError(
                f"mask_threshold must be in [0, 255], got {mask_threshold}"
            )

        if split == "test":
            self.samples = _pair_by_stem(
                self.root / "test-image",
                self.root / "test-mask",
            )
            return

        trainval_samples = _pair_by_stem(
            self.root / "trainval-image",
            self.root / "trainval-mask",
        )

        if split == "trainval":
            self.samples = trainval_samples
            return

        fold_path = self.root / f"tn3k-trainval-fold{fold}.json"
        if not fold_path.is_file():
            raise FileNotFoundError(f"Missing TN3K fold file: {fold_path}")

        with fold_path.open("r", encoding="utf-8") as file:
            fold_data = json.load(file)

        if split not in fold_data:
            raise ValueError(f"Split {split!r} missing from {fold_path}")

        indices = fold_data[split]
        if not isinstance(indices, list) or not all(
            isinstance(index, int) for index in indices
        ):
            raise ValueError(f"Invalid indices for split {split!r} in {fold_path}")

        sample_count = len(trainval_samples)
        invalid_indices = [
            index for index in indices if index < 0 or index >= sample_count
        ]
        if invalid_indices:
            raise IndexError(
                f"Invalid TN3K fold indices in {fold_path}: {invalid_indices[:5]}"
            )

        self.samples = [trainval_samples[index] for index in indices]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Target]:
        image_path, mask_path = self.samples[index]

        with Image.open(image_path) as image_file:
            image_array = np.array(image_file.convert("RGB"), dtype=np.float32)
        with Image.open(mask_path) as mask_file:
            mask_array = np.array(mask_file.convert("L"), dtype=np.uint8)

        if image_array.shape[:2] != mask_array.shape:
            raise ValueError(
                f"Image/mask size mismatch for {image_path.name}: "
                f"image={image_array.shape[:2]}, mask={mask_array.shape}"
            )

        image = torch.from_numpy(image_array).permute(2, 0, 1) / 255.0
        mask = binarize_mask(mask_array, self.mask_threshold)
        box = mask_to_box(mask).unsqueeze(0)
        masks = mask.unsqueeze(0)

        area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
        target: Target = {
            "boxes": box,
            "labels": torch.ones((1,), dtype=torch.int64),
            "masks": masks,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((1,), dtype=torch.int64),
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target
