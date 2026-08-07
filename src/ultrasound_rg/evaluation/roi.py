"""Lesion-level ROI metrics for detection and instance segmentation."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torchvision.ops import box_iou


def binary_mask_dice_iou(prediction: Tensor, target: Tensor) -> tuple[float, float]:
    """Compute Dice and IoU for two binary masks."""
    prediction = prediction.bool()
    target = target.bool()
    intersection = torch.logical_and(prediction, target).sum().item()
    pred_sum = prediction.sum().item()
    target_sum = target.sum().item()
    union = pred_sum + target_sum - intersection

    dice_denom = pred_sum + target_sum
    dice = 1.0 if dice_denom == 0 else (2.0 * intersection) / dice_denom
    iou = 1.0 if union == 0 else intersection / union
    return float(dice), float(iou)


@torch.inference_mode()
def evaluate_roi(
    model: nn.Module,
    data_loader: Iterable,
    device: torch.device,
    *,
    top_k: tuple[int, ...] = (1, 3, 5),
    match_iou_threshold: float = 0.5,
    mask_threshold: float = 0.5,
    fp_score_threshold: float = 0.5,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate one-lesion-per-image ROI predictions.

    Recall@K asks whether any of the top-K predicted boxes reaches the required
    IoU with the ground-truth lesion. Top-1 mask metrics evaluate the primary
    ranked prediction. False positives count additional/unmatched predictions
    above ``fp_score_threshold``.
    """
    if not top_k or min(top_k) < 1:
        raise ValueError("top_k must contain positive integers")

    metric_names = [
        "samples",
        "top1_box_iou_sum",
        "top1_mask_dice_sum",
        "top1_mask_iou_sum",
        "fp_sum",
        "prediction_sum",
        *[f"recall_{k}_hits" for k in top_k],
    ]
    totals = torch.zeros(len(metric_names), dtype=torch.float64, device=device)
    metric_index = {name: index for index, name in enumerate(metric_names)}

    model.eval()
    for batch_index, (images, targets) in enumerate(data_loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        images = [image.to(device, non_blocking=True) for image in images]
        outputs = model(images)

        for output, target in zip(outputs, targets):
            gt_box = target["boxes"][0].to(device)
            gt_mask = target["masks"][0].to(device).bool()

            labels = output["labels"]
            lesion_indices = torch.where(labels == 1)[0]
            scores = output["scores"][lesion_indices]
            order = torch.argsort(scores, descending=True)
            lesion_indices = lesion_indices[order]

            pred_boxes = output["boxes"][lesion_indices]
            pred_scores = output["scores"][lesion_indices]
            pred_masks = output.get("masks")
            if pred_masks is not None:
                pred_masks = pred_masks[lesion_indices]

            totals[metric_index["samples"]] += 1
            totals[metric_index["prediction_sum"]] += int(
                (pred_scores >= fp_score_threshold).sum().item()
            )

            if pred_boxes.numel() == 0:
                continue

            ious = box_iou(pred_boxes, gt_box.unsqueeze(0)).squeeze(1)
            totals[metric_index["top1_box_iou_sum"]] += ious[0].item()

            for k in top_k:
                if ious[:k].max().item() >= match_iou_threshold:
                    totals[metric_index[f"recall_{k}_hits"]] += 1

            high_score = pred_scores >= fp_score_threshold
            high_score_ious = ious[high_score]
            if high_score_ious.numel() > 0:
                true_positive_count = int(
                    high_score_ious.max().item() >= match_iou_threshold
                )
                totals[metric_index["fp_sum"]] += (
                    high_score_ious.numel() - true_positive_count
                )

            if pred_masks is not None and pred_masks.numel() > 0:
                top1_mask = pred_masks[0, 0] >= mask_threshold
                dice, mask_iou = binary_mask_dice_iou(top1_mask, gt_mask)
                totals[metric_index["top1_mask_dice_sum"]] += dice
                totals[metric_index["top1_mask_iou_sum"]] += mask_iou

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)

    values = {
        name: totals[index].item() for name, index in metric_index.items()
    }
    samples = values["samples"]
    if samples == 0:
        raise RuntimeError("ROI evaluation received zero samples")

    metrics = {
        "top1_box_iou": values["top1_box_iou_sum"] / samples,
        "top1_mask_dice": values["top1_mask_dice_sum"] / samples,
        "top1_mask_iou": values["top1_mask_iou_sum"] / samples,
        "fp_per_image@0.5": values["fp_sum"] / samples,
        "predictions_per_image@0.5": values["prediction_sum"] / samples,
    }
    for k in top_k:
        metrics[f"recall@{k}_iou0.5"] = values[f"recall_{k}_hits"] / samples
    return metrics
