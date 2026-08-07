from types import SimpleNamespace

import torch

from ultrasound_rg.evaluation.roi import evaluate_mask2former_b1


class DummyProcessor:
    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        return {
            "pixel_values": torch.zeros((len(images), 3, 4, 4)),
            "pixel_mask": torch.ones((len(images), 4, 4), dtype=torch.int64),
        }


class DummyMask2Former(torch.nn.Module):
    def forward(self, *, pixel_values, pixel_mask):
        del pixel_mask
        batch_size = pixel_values.shape[0]
        class_logits = torch.tensor(
            [[[6.0, 0.0], [5.0, 0.0], [0.0, 6.0]]], dtype=torch.float32
        ).repeat(batch_size, 1, 1)
        masks = torch.full((batch_size, 3, 4, 4), -10.0)
        masks[:, 0, 1:3, 1:3] = 10.0
        masks[:, 1, 0:1, 0:1] = 10.0
        return SimpleNamespace(
            class_queries_logits=class_logits,
            masks_queries_logits=masks,
        )


def test_evaluate_mask2former_b1_matches_b0_metric_contract() -> None:
    image = torch.zeros((3, 4, 4), dtype=torch.float32)
    target_mask = torch.zeros((1, 4, 4), dtype=torch.uint8)
    target_mask[:, 1:3, 1:3] = 1
    target = {
        "boxes": torch.tensor([[1.0, 1.0, 3.0, 3.0]]),
        "masks": target_mask,
    }
    loader = [((image,), (target,))]

    metrics = evaluate_mask2former_b1(
        DummyMask2Former(),
        DummyProcessor(),
        loader,
        torch.device("cpu"),
    )

    assert metrics["top1_box_iou"] == 1.0
    assert metrics["top1_mask_dice"] == 1.0
    assert metrics["top1_mask_iou"] == 1.0
    assert metrics["recall@1_iou0.5"] == 1.0
    assert metrics["recall@3_iou0.5"] == 1.0
    assert metrics["recall@5_iou0.5"] == 1.0
    assert metrics["predictions_per_image@0.5"] == 2.0
    assert metrics["fp_per_image@0.5"] == 1.0
