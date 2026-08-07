import torch

from ultrasound_rg.data.transforms import RandomHorizontalFlip


def test_horizontal_flip_updates_box_and_mask() -> None:
    image = torch.zeros((3, 4, 10), dtype=torch.float32)
    mask = torch.zeros((1, 4, 10), dtype=torch.uint8)
    mask[:, 1:3, 2:5] = 1
    target = {
        "boxes": torch.tensor([[2.0, 1.0, 5.0, 3.0]]),
        "labels": torch.tensor([1]),
        "masks": mask,
        "image_id": torch.tensor([0]),
        "area": torch.tensor([6.0]),
        "iscrowd": torch.tensor([0]),
    }

    _, flipped = RandomHorizontalFlip(p=1.0)(image, target)

    assert torch.equal(
        flipped["boxes"],
        torch.tensor([[5.0, 1.0, 8.0, 3.0]]),
    )
    assert flipped["masks"][:, 1:3, 5:8].all()
