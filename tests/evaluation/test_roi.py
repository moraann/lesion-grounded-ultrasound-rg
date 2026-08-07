import torch

from ultrasound_rg.evaluation.roi import binary_mask_dice_iou


def test_binary_mask_dice_iou() -> None:
    target = torch.tensor([[1, 1, 0], [0, 0, 0]], dtype=torch.uint8)
    prediction = torch.tensor([[1, 0, 1], [0, 0, 0]], dtype=torch.uint8)

    dice, iou = binary_mask_dice_iou(prediction, target)

    assert dice == 0.5
    assert iou == 1.0 / 3.0
