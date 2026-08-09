"""Evaluation helpers for B2.2 learned, Top-1, and GT-audit selection modes."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_VALUES, decode_slot
from ultrasound_rg.evaluation.clinical_slots import summarize_predictions


def _move(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    names = (
        "candidate_roi_features",
        "candidate_query_tokens",
        "candidate_scores",
        "candidate_valid",
        "candidate_ious",
        "frame_valid",
    )
    return {name: batch[name].to(device, non_blocking=True) for name in names}


def evaluate_b2_2_multiview(
    model,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
    workers: int,
    supported_classes: dict[str, list[int]],
    eval_views: int = 3,
) -> dict[str, Any]:
    modes = ("learned", "top1", "teacher")
    views = (1,) if eval_views == 1 else (0, 1, 2)
    sums = {mode: None for mode in modes}
    targets = None
    annot_ids = None
    released_tirads = None
    selector = {"learned_iou": [], "top1_iou": [], "best_topk_iou": [], "hit": []}
    model.eval()
    with torch.no_grad():
        for view in views:
            dataset.set_eval_view(view)
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=workers,
                pin_memory=device.type == "cuda",
                persistent_workers=False,
            )
            view_logits = {
                mode: {slot: [] for slot in VISUAL_SLOT_VALUES} for mode in modes
            }
            view_targets = {slot: [] for slot in VISUAL_SLOT_VALUES}
            ids: list[str] = []
            tirads: list[int] = []
            for batch in loader:
                moved = _move(batch, device)
                learned_outputs = None
                for mode in modes:
                    with torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        outputs = model(
                            moved["candidate_roi_features"],
                            moved["candidate_query_tokens"],
                            moved["candidate_scores"],
                            moved["candidate_valid"],
                            moved["frame_valid"],
                            selection_mode=mode,
                            teacher_ious=(
                                moved["candidate_ious"] if mode == "teacher" else None
                            ),
                        )
                    for slot in VISUAL_SLOT_VALUES:
                        view_logits[mode][slot].append(outputs["slot_logits"][slot].float().cpu())
                    if mode == "learned":
                        learned_outputs = outputs
                assert learned_outputs is not None
                chosen = learned_outputs["selector_logits"].argmax(dim=-1)
                ious = moved["candidate_ious"]
                learned_iou = ious.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
                top1 = moved["candidate_scores"].argmax(dim=-1)
                top1_iou = ious.gather(-1, top1.unsqueeze(-1)).squeeze(-1)
                best_iou, best_index = ious.max(dim=-1)
                valid_frames = moved["frame_valid"]
                selector["learned_iou"].extend(learned_iou[valid_frames].float().cpu().tolist())
                selector["top1_iou"].extend(top1_iou[valid_frames].float().cpu().tolist())
                selector["best_topk_iou"].extend(best_iou[valid_frames].float().cpu().tolist())
                selector["hit"].extend((chosen == best_index)[valid_frames].float().cpu().tolist())
                for slot in VISUAL_SLOT_VALUES:
                    view_targets[slot].append(batch["targets"][slot])
                ids.extend(batch["annot_id"])
                tirads.extend(int(value) for value in batch["audit_tirads_level"])

            combined = {
                mode: {slot: torch.cat(parts) for slot, parts in slots.items()}
                for mode, slots in view_logits.items()
            }
            if annot_ids is None:
                annot_ids = ids
                released_tirads = tirads
                targets = {slot: torch.cat(parts) for slot, parts in view_targets.items()}
                for mode in modes:
                    sums[mode] = combined[mode]
            else:
                if ids != annot_ids:
                    raise RuntimeError("Evaluation order changed across temporal views")
                for mode in modes:
                    for slot in VISUAL_SLOT_VALUES:
                        sums[mode][slot] += combined[mode][slot]
    assert annot_ids is not None and targets is not None and released_tirads is not None

    mode_metrics = {}
    mode_predictions = {}
    for mode in modes:
        averaged = {slot: sums[mode][slot] / len(views) for slot in VISUAL_SLOT_VALUES}
        predicted = {slot: averaged[slot].argmax(-1).tolist() for slot in VISUAL_SLOT_VALUES}
        truth = {slot: targets[slot].tolist() for slot in VISUAL_SLOT_VALUES}
        metrics = summarize_predictions(
            predicted,
            truth,
            released_tirads_levels=released_tirads,
            supported_classes=supported_classes,
        )
        metrics["selection_score"] = (
            metrics["mean_balanced_accuracy_supported_classes"]
            + metrics["mean_macro_f1_supported_classes"]
        ) / 2
        mode_metrics[mode] = metrics
        mode_predictions[mode] = predicted

    rows = []
    for index, annot_id in enumerate(annot_ids):
        rows.append(
            {
                "annot_id": annot_id,
                "predicted_class_index_by_mode": {
                    mode: {
                        slot: mode_predictions[mode][slot][index]
                        for slot in VISUAL_SLOT_VALUES
                    }
                    for mode in modes
                },
                "target_class_index": {
                    slot: int(targets[slot][index]) for slot in VISUAL_SLOT_VALUES
                },
                "predicted_point_value": {
                    slot: decode_slot(slot, mode_predictions["learned"][slot][index])
                    for slot in VISUAL_SLOT_VALUES
                },
            }
        )
    count = max(1, len(selector["hit"]))
    selector_audit = {
        "frame_observations": len(selector["hit"]),
        "best_candidate_index_accuracy": sum(selector["hit"]) / count,
        "mean_learned_selected_iou": sum(selector["learned_iou"]) / count,
        "mean_b1_top1_iou": sum(selector["top1_iou"]) / count,
        "mean_topk_oracle_iou": sum(selector["best_topk_iou"]) / count,
        "learned_recall_iou50": sum(value >= 0.5 for value in selector["learned_iou"]) / count,
        "top1_recall_iou50": sum(value >= 0.5 for value in selector["top1_iou"]) / count,
        "topk_recall_iou50": sum(value >= 0.5 for value in selector["best_topk_iou"]) / count,
    }
    return {
        "mode_metrics": mode_metrics,
        "selector_audit": selector_audit,
        "predictions": rows,
        "nodule_count": len(annot_ids),
        "temporal_views": len(views),
    }
