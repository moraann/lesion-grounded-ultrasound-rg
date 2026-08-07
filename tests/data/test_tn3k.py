import json

import numpy as np
import torch
from PIL import Image

from ultrasound_rg.data.tn3k import TN3KDataset, binarize_mask, mask_to_box


def _write_pair(root, directory_prefix: str, stem: str) -> None:
    image_dir = root / f"{directory_prefix}-image"
    mask_dir = root / f"{directory_prefix}-mask"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    image = np.full((10, 12, 3), 127, dtype=np.uint8)
    mask = np.zeros((10, 12), dtype=np.uint8)
    mask[2:6, 3:9] = 255

    Image.fromarray(image).save(image_dir / f"{stem}.png")
    Image.fromarray(mask).save(mask_dir / f"{stem}.png")


def test_binarize_mask_uses_midpoint_threshold() -> None:
    raw = np.array([[0, 1, 127, 128, 254, 255]], dtype=np.uint8)

    actual = binarize_mask(raw)

    expected = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.uint8)
    assert torch.equal(actual, expected)


def test_mask_to_box_uses_half_open_coordinates() -> None:
    mask = torch.zeros((10, 12), dtype=torch.uint8)
    mask[2:6, 3:9] = 1

    actual = mask_to_box(mask)

    assert torch.equal(actual, torch.tensor([3.0, 2.0, 9.0, 6.0]))


def test_test_split_returns_torchvision_target(tmp_path) -> None:
    _write_pair(tmp_path, "test", "1")

    dataset = TN3KDataset(tmp_path, "test")
    image, target = dataset[0]

    assert len(dataset) == 1
    assert image.shape == (3, 10, 12)
    assert image.dtype == torch.float32
    assert 0.0 <= image.min() <= image.max() <= 1.0
    assert target["boxes"].shape == (1, 4)
    assert torch.equal(
        target["boxes"], torch.tensor([[3.0, 2.0, 9.0, 6.0]])
    )
    assert target["labels"].dtype == torch.int64
    assert target["masks"].dtype == torch.uint8
    assert target["masks"].shape == (1, 10, 12)
    assert torch.equal(target["area"], torch.tensor([24.0]))


def test_official_fold_indices_select_numerically_sorted_samples(tmp_path) -> None:
    for stem in ("10", "2", "1"):
        _write_pair(tmp_path, "trainval", stem)

    fold = {"train": [0, 2], "val": [1]}
    with (tmp_path / "tn3k-trainval-fold0.json").open("w", encoding="utf-8") as file:
        json.dump(fold, file)

    train = TN3KDataset(tmp_path, "train", fold=0)
    val = TN3KDataset(tmp_path, "val", fold=0)

    assert [pair[0].stem for pair in train.samples] == ["1", "10"]
    assert [pair[0].stem for pair in val.samples] == ["2"]
