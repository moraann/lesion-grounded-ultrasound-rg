#!/usr/bin/env python3
"""Real-data forward/backward gate for the leakage-safe B2.1 Oracle model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ultrasound_rg.data.tuc_oracle import EXCLUDED_MODEL_FIELDS, TUCOracleROIDataset
from ultrasound_rg.evaluation.clinical_slots import multitask_cross_entropy
from ultrasound_rg.models.clinical.oracle_roi_b2 import OracleROIB2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone-weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset = TUCOracleROIDataset(
        args.hdf5,
        args.metadata,
        args.fold_manifest,
        split="train",
        fold=0,
        frames_per_cine=args.frames,
        crop_size=args.crop_size,
    )
    batch = next(iter(DataLoader(Subset(dataset, [0]), batch_size=1, num_workers=0)))
    if EXCLUDED_MODEL_FIELDS & set(batch["targets"]):
        raise RuntimeError("Excluded shortcut field reached B2 targets")

    model = OracleROIB2(
        backbone_weights=args.backbone_weights,
        frames_per_cine=args.frames,
        backbone_stage="frozen",
    ).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-3
    )
    frames = batch["frames"].to(device)
    geometry = batch["geometry"].to(device)
    frame_valid = batch["frame_valid"].to(device)
    targets = {key: value.to(device) for key, value in batch["targets"].items()}
    logits = model(frames, geometry, frame_valid)
    loss, per_slot = multitask_cross_entropy(logits, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    frozen_counts = model.parameter_counts()
    model.set_backbone_stage("layer4")
    layer4_counts = model.parameter_counts()
    model.set_backbone_stage("frozen")
    if not 28_000_000 <= frozen_counts["total"] <= 31_000_000:
        raise RuntimeError(f"Unexpected B2 parameter count: {frozen_counts}")
    if not 6_000_000 <= frozen_counts["trainable"] <= 9_000_000:
        raise RuntimeError(f"Unexpected frozen-stage trainable count: {frozen_counts}")
    if not 18_000_000 <= layer4_counts["trainable"] <= 23_000_000:
        raise RuntimeError(f"Unexpected layer4-stage trainable count: {layer4_counts}")

    result = {
        "status": "ok",
        "protocol": "B2.1_oracle_roi_real_data_smoke_v1",
        "annot_id": batch["annot_id"][0],
        "device": str(device),
        "frames_shape": list(frames.shape),
        "geometry_shape": list(geometry.shape),
        "visual_heads": sorted(logits),
        "excluded_model_fields": sorted(EXCLUDED_MODEL_FIELDS),
        "excluded_fields_in_targets": sorted(EXCLUDED_MODEL_FIELDS & set(targets)),
        "loss": float(loss.detach().cpu()),
        "per_slot_loss": {
            key: float(value.detach().cpu()) for key, value in per_slot.items()
        },
        "backbone_pretrained": True,
        "parameter_counts_frozen_stage": frozen_counts,
        "parameter_counts_layer4_stage": layer4_counts,
        "optimizer_step_performed": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
