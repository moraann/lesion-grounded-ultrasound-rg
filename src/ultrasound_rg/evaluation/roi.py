"""Lesion-level ROI metrics for detection and instance segmentation."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
import torchvision.transforms.functional as TF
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


def _binary_mask_box_iou(prediction: Tensor, target_box: Tensor) -> float:
    """Compute box IoU after deriving an XYXY box from a binary mask."""
    y, x = torch.where(prediction.bool())
    if x.numel() == 0:
        return 0.0
    predicted_box = torch.stack(
        (x.min(), y.min(), x.max() + 1, y.max() + 1)
    ).to(dtype=torch.float32)
    return float(box_iou(predicted_box.unsqueeze(0), target_box.unsqueeze(0))[0, 0])


@torch.inference_mode()
def evaluate_mask2former_b1(
    model: nn.Module,
    processor,
    data_loader: Iterable,
    device: torch.device,
    *,
    top_k: tuple[int, ...] = (1, 3, 5),
    match_iou_threshold: float = 0.5,
    mask_threshold: float = 0.5,
    fp_score_threshold: float = 0.5,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate TN3K Mask2Former lesion queries with the B0 ROI metric contract.

    Query masks are resized back to each native TN3K image size before masks and
    derived boxes are scored. Class channel 0 is the sole lesion class and the
    final channel is Mask2Former's no-object class.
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

        encoded = processor(
            images=[TF.to_pil_image(image) for image in images],
            return_tensors="pt",
        )
        pixel_values = encoded["pixel_values"].to(device, non_blocking=True)
        pixel_mask = encoded.get("pixel_mask")
        if pixel_mask is not None:
            pixel_mask = pixel_mask.to(device, non_blocking=True)

        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        class_logits = outputs.class_queries_logits.float()
        mask_logits = outputs.masks_queries_logits.float()
        if class_logits.ndim != 3 or mask_logits.ndim != 4:
            raise RuntimeError("Unexpected Mask2Former output rank")
        if class_logits.shape[:2] != mask_logits.shape[:2]:
            raise RuntimeError("Mask2Former class/mask query axes do not align")
        if class_logits.shape[-1] != 2:
            raise RuntimeError(
                "B1 evaluator expects [thyroid_nodule, no-object] class channels; "
                f"got {class_logits.shape[-1]}"
            )

        foreground_scores = class_logits.softmax(dim=-1)[..., 0]
        for sample_index, target in enumerate(targets):
            gt_box = target["boxes"][0].to(device)
            gt_mask = target["masks"][0].to(device).bool()
            scores = foreground_scores[sample_index]
            query_order = torch.argsort(scores, descending=True)

            totals[metric_index["samples"]] += 1
            high_score_ids = torch.where(scores >= fp_score_threshold)[0]
            totals[metric_index["prediction_sum"]] += high_score_ids.numel()

            # Score every query needed by either Top-K recall or FP accounting.
            max_k = min(max(top_k), query_order.numel())
            needed_ids = torch.unique(
                torch.cat((query_order[:max_k], high_score_ids)), sorted=False
            )
            if needed_ids.numel() == 0:
                continue
            resized_probs = F.interpolate(
                mask_logits[sample_index, needed_ids].unsqueeze(1),
                size=gt_mask.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).sigmoid()[:, 0]
            predicted_masks = resized_probs >= mask_threshold
            mask_by_query = {
                int(query_id): predicted_masks[index]
                for index, query_id in enumerate(needed_ids.tolist())
            }
            box_iou_by_query = {
                query_id: _binary_mask_box_iou(mask, gt_box)
                for query_id, mask in mask_by_query.items()
            }

            top1_id = int(query_order[0])
            top1_mask = mask_by_query[top1_id]
            top1_box_iou = box_iou_by_query[top1_id]
            dice, mask_iou = binary_mask_dice_iou(top1_mask, gt_mask)
            totals[metric_index["top1_box_iou_sum"]] += top1_box_iou
            totals[metric_index["top1_mask_dice_sum"]] += dice
            totals[metric_index["top1_mask_iou_sum"]] += mask_iou

            for k in top_k:
                ids = query_order[: min(k, query_order.numel())].tolist()
                best_iou = (
                    max(box_iou_by_query[int(query_id)] for query_id in ids)
                    if ids
                    else 0.0
                )
                if best_iou >= match_iou_threshold:
                    totals[metric_index[f"recall_{k}_hits"]] += 1

            high_score_ious = [
                box_iou_by_query[int(query_id)] for query_id in high_score_ids.tolist()
            ]
            true_positive_count = int(
                bool(high_score_ious) and max(high_score_ious) >= match_iou_threshold
            )
            totals[metric_index["fp_sum"]] += len(high_score_ious) - true_positive_count

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)

    values = {name: totals[index].item() for name, index in metric_index.items()}
    samples = values["samples"]
    if samples == 0:
        raise RuntimeError("B1 ROI evaluation received zero samples")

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
