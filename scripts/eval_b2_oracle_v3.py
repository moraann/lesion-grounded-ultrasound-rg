#!/usr/bin/env python3
"""Evaluate a B2.1 v3 checkpoint with deterministic three-view temporal ensembling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ultrasound_rg.data.tuc_oracle import TUCOracleROIDataset, VISUAL_SLOT_VALUES, decode_slot
from ultrasound_rg.evaluation.clinical_slots import summarize_predictions
from ultrasound_rg.models.clinical.oracle_roi_b2 import OracleROIB2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("protocol") != "TUC_B2.1_oracle_slotquery_v3":
        raise RuntimeError("Not a B2.1 v3 checkpoint")
    config = checkpoint["config"]
    fold = int(config["fold"])
    frames = int(config["frames"])
    crop_size = int(config["crop_size"])
    dataset = TUCOracleROIDataset(
        args.hdf5,
        args.metadata,
        args.fold_manifest,
        split="val",
        fold=fold,
        frames_per_cine=frames,
        crop_size=crop_size,
    )
    model = OracleROIB2(
        backbone_weights=Path(config["backbone_weights"]), frames_per_cine=frames
    )
    model.load_state_dict(checkpoint["model"])
    with torch.no_grad():
        named = dict(model.named_parameters())
        for name, value in checkpoint["ema"]["shadow"].items():
            named[name].copy_(value)
    model.to(device).eval()
    sums = None
    targets = None
    annot_ids = None
    tirads = None
    with torch.no_grad():
        for view in (0, 1, 2):
            dataset.set_eval_view(view)
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.workers,
                pin_memory=device.type == "cuda",
            )
            logits_parts = {slot: [] for slot in VISUAL_SLOT_VALUES}
            target_parts = {slot: [] for slot in VISUAL_SLOT_VALUES}
            ids, released = [], []
            for batch in loader:
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    logits = model(
                        batch["frames"].to(device), batch["frame_valid"].to(device)
                    )
                for slot in VISUAL_SLOT_VALUES:
                    logits_parts[slot].append(logits[slot].float().cpu())
                    target_parts[slot].append(batch["targets"][slot])
                ids.extend(batch["annot_id"])
                released.extend(int(value) for value in batch["audit_tirads_level"])
            combined = {slot: torch.cat(value) for slot, value in logits_parts.items()}
            if sums is None:
                sums = combined
                targets = {slot: torch.cat(value) for slot, value in target_parts.items()}
                annot_ids = ids
                tirads = released
            else:
                if ids != annot_ids:
                    raise RuntimeError("Evaluation order changed across temporal views")
                for slot in VISUAL_SLOT_VALUES:
                    sums[slot] += combined[slot]
    assert sums is not None and targets is not None and annot_ids is not None and tirads is not None
    averaged = {slot: value / 3 for slot, value in sums.items()}
    predicted = {slot: averaged[slot].argmax(-1).tolist() for slot in VISUAL_SLOT_VALUES}
    truth = {slot: targets[slot].tolist() for slot in VISUAL_SLOT_VALUES}
    supported = {
        slot: audit["metric_supported_class_indices"]
        for slot, audit in checkpoint["support_policy"].items()
    }
    metrics = summarize_predictions(
        predicted, truth, released_tirads_levels=tirads, supported_classes=supported
    )
    rows = []
    for index, annot_id in enumerate(annot_ids):
        rows.append(
            {
                "annot_id": annot_id,
                "predicted_class_index": {slot: predicted[slot][index] for slot in VISUAL_SLOT_VALUES},
                "target_class_index": {slot: truth[slot][index] for slot in VISUAL_SLOT_VALUES},
                "predicted_point_value": {
                    slot: decode_slot(slot, predicted[slot][index]) for slot in VISUAL_SLOT_VALUES
                },
                "target_point_value": {
                    slot: decode_slot(slot, truth[slot][index]) for slot in VISUAL_SLOT_VALUES
                },
            }
        )
    result = {
        "protocol": "TUC_B2.1_oracle_slotquery_v3_heldout_eval",
        "fold": fold,
        "checkpoint": str(args.checkpoint.resolve()),
        "ema_applied": True,
        "temporal_views": 3,
        "metrics": metrics,
        "predictions": rows,
        "leakage_guard": {
            "learned_heads": list(VISUAL_SLOT_VALUES),
            "absolute_geometry_input": False,
            "acr_level_learned_head": False,
            "c_tirads_used": False,
            "histopathology_used": False,
            "b1_used_in_forward": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "fold": fold, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
