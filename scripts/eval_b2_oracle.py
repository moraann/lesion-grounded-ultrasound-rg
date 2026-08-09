#!/usr/bin/env python3
"""Evaluate one frozen B2.1 Oracle-ROI checkpoint on its held-out fold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ultrasound_rg.data.tuc_oracle import TUCOracleROIDataset, VISUAL_SLOT_VALUES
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
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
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
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = OracleROIB2(
        backbone_weights=Path(config["backbone_weights"]),
        frames_per_cine=frames,
        backbone_stage=checkpoint["backbone_stage"],
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    predicted = {slot: [] for slot in VISUAL_SLOT_VALUES}
    targets = {slot: [] for slot in VISUAL_SLOT_VALUES}
    tirads = []
    rows = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["frames"].to(device),
                batch["geometry"].to(device),
                batch["frame_valid"].to(device),
            )
            batch_predictions = {slot: value.argmax(-1).cpu() for slot, value in logits.items()}
            for item_index, annot_id in enumerate(batch["annot_id"]):
                row = {"annot_id": annot_id, "predicted_class_index": {}, "target_class_index": {}}
                for slot in VISUAL_SLOT_VALUES:
                    pred = int(batch_predictions[slot][item_index])
                    truth = int(batch["targets"][slot][item_index])
                    predicted[slot].append(pred)
                    targets[slot].append(truth)
                    row["predicted_class_index"][slot] = pred
                    row["target_class_index"][slot] = truth
                rows.append(row)
            tirads.extend(batch["audit_tirads_level"].tolist())
    result = {
        "protocol": "TUC_B2.1_oracle_roi_resnet34_heldout_evaluation_v2",
        "fold": fold,
        "checkpoint": str(args.checkpoint.resolve()),
        "metrics": summarize_predictions(
            predicted, targets, released_tirads_levels=[int(value) for value in tirads]
        ),
        "predictions": rows,
        "leakage_guard": {
            "learned_heads": list(VISUAL_SLOT_VALUES),
            "acr_level_learned_head": False,
            "c_tirads_used": False,
            "histopathology_used": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "fold": fold, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
