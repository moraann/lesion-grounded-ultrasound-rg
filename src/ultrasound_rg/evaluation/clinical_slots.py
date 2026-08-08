"""Support-aware losses and leakage-safe metrics for B2 clinical slots."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_VALUES, decode_slot


def multitask_cross_entropy(
    logits: dict[str, Tensor],
    targets: dict[str, Tensor],
    class_weights: dict[str, Tensor] | None = None,
    active_classes: dict[str, Tensor] | None = None,
    *,
    label_smoothing: float = 0.05,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Average five slot losses while masking unlearnable singleton classes."""
    if set(logits) != set(VISUAL_SLOT_VALUES) or set(targets) != set(VISUAL_SLOT_VALUES):
        raise ValueError("B2.1 loss accepts exactly the five visual descriptor heads")
    losses = {}
    for slot in VISUAL_SLOT_VALUES:
        weight = None if class_weights is None else class_weights.get(slot)
        sample_losses = F.cross_entropy(
            logits[slot],
            targets[slot],
            weight=weight,
            reduction="none",
            label_smoothing=label_smoothing,
        )
        if active_classes is None:
            mask = torch.ones_like(sample_losses, dtype=torch.bool)
        else:
            mask = active_classes[slot][targets[slot]]
        if bool(mask.any()):
            losses[slot] = sample_losses[mask].mean()
        else:
            losses[slot] = logits[slot].sum() * 0.0
    return torch.stack(list(losses.values())).mean(), losses


def acr_level_from_points(total: int) -> int:
    if total <= 1:
        return 1
    if total == 2:
        return 2
    if total == 3:
        return 3
    if total <= 6:
        return 4
    return 5


def _confusion(predicted: list[int], target: list[int], classes: int) -> list[list[int]]:
    matrix = [[0 for _ in range(classes)] for _ in range(classes)]
    for truth, pred in zip(target, predicted):
        matrix[truth][pred] += 1
    return matrix


def _slot_metrics(
    predicted: list[int],
    target: list[int],
    classes: int,
    supported_classes: list[int] | None,
) -> dict[str, Any]:
    matrix = _confusion(predicted, target, classes)
    support = [sum(row) for row in matrix]
    recalls = [matrix[i][i] / support[i] if support[i] else None for i in range(classes)]
    f1 = []
    for index in range(classes):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(classes) if row != index)
        fn = sum(matrix[index][column] for column in range(classes) if column != index)
        denominator = 2 * tp + fp + fn
        f1.append(2 * tp / denominator if support[index] and denominator else None)
    present = [index for index in range(classes) if support[index] > 0]
    supported = present if supported_classes is None else [
        index for index in supported_classes if support[index] > 0
    ]
    if not supported:
        raise ValueError("No supported class is present in this validation split")
    return {
        "accuracy": sum(int(a == b) for a, b in zip(predicted, target)) / len(target),
        "balanced_accuracy_present_classes": sum(recalls[i] for i in present) / len(present),
        "macro_f1_present_classes": sum(f1[i] for i in present) / len(present),
        "balanced_accuracy_supported_classes": sum(recalls[i] for i in supported) / len(supported),
        "macro_f1_supported_classes": sum(f1[i] for i in supported) / len(supported),
        "supported_class_indices": supported,
        "support": support,
        "recall": recalls,
        "f1": f1,
        "confusion": matrix,
    }


def summarize_predictions(
    predicted: dict[str, list[int]],
    targets: dict[str, list[int]],
    *,
    released_tirads_levels: list[int] | None = None,
    supported_classes: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    if not targets or any(len(values) == 0 for values in targets.values()):
        raise ValueError("Cannot evaluate empty predictions")
    slots = {
        slot: _slot_metrics(
            predicted[slot],
            targets[slot],
            len(values),
            None if supported_classes is None else supported_classes[slot],
        )
        for slot, values in VISUAL_SLOT_VALUES.items()
    }
    result: dict[str, Any] = {
        "slots": slots,
        "mean_balanced_accuracy_supported_classes": sum(
            item["balanced_accuracy_supported_classes"] for item in slots.values()
        )
        / len(slots),
        "mean_macro_f1_supported_classes": sum(
            item["macro_f1_supported_classes"] for item in slots.values()
        )
        / len(slots),
        "mean_balanced_accuracy_present_classes": sum(
            item["balanced_accuracy_present_classes"] for item in slots.values()
        )
        / len(slots),
        "mean_macro_f1_present_classes": sum(
            item["macro_f1_present_classes"] for item in slots.values()
        )
        / len(slots),
    }
    if released_tirads_levels is not None:
        sample_count = len(released_tirads_levels)
        derived = []
        for index in range(sample_count):
            total = sum(decode_slot(slot, predicted[slot][index]) for slot in VISUAL_SLOT_VALUES)
            derived.append(acr_level_from_points(total))
        result["derived_rule_audit"] = {
            "acr_level_accuracy": sum(
                int(a == b) for a, b in zip(derived, released_tirads_levels)
            )
            / sample_count,
            "predicted_levels": derived,
            "released_levels": released_tirads_levels,
            "note": "Audit only; ACR level is not a learned head or model input.",
        }
    return result
