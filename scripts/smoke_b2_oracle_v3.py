#!/usr/bin/env python3
"""Real TUC forward/backward, sampling, scale, and leakage gate for B2.1 v3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ultrasound_rg.data.tuc_oracle import EXCLUDED_MODEL_FIELDS, TUCOracleROIDataset
from ultrasound_rg.evaluation.clinical_slots import multitask_cross_entropy
from ultrasound_rg.models.clinical.oracle_roi_b2 import OracleROIB2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--backbone-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    dataset = TUCOracleROIDataset(
        args.hdf5,
        args.metadata,
        args.fold_manifest,
        split="train",
        fold=0,
        frames_per_cine=4,
        crop_size=128,
        augment=True,
    )
    dataset.set_epoch(1)
    first = dataset.sampling_audit(0)
    dataset.set_epoch(2)
    second = dataset.sampling_audit(0)
    if first == second:
        dataset.set_epoch(3)
        second = dataset.sampling_audit(0)
    if first == second and dataset.records[0].frame_count > 4:
        raise RuntimeError("Epoch-jittered sampler did not change its real-data clip")
    batch = next(iter(DataLoader(Subset(dataset, [0]), batch_size=1, num_workers=0)))
    if EXCLUDED_MODEL_FIELDS & set(batch["targets"]) or "geometry" in batch:
        raise RuntimeError("A shortcut field reached the v3 model batch")
    model = OracleROIB2(backbone_weights=args.backbone_weights, frames_per_cine=4).to(device)
    counts = model.parameter_counts()
    if not 22_000_000 <= counts["total"] <= 25_000_000:
        raise RuntimeError(f"Unexpected total parameter count: {counts}")
    if not 1_000_000 <= counts["trainable"] <= 3_500_000:
        raise RuntimeError(f"Unexpected trainable parameter count: {counts}")
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-4
    )
    frames = batch["frames"].to(device)
    valid = batch["frame_valid"].to(device)
    targets = {slot: value.to(device) for slot, value in batch["targets"].items()}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(frames, valid)
        loss, per_slot = multitask_cross_entropy(logits, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if any(parameter.grad is not None for parameter in model.backbone.parameters()):
        raise RuntimeError("Frozen backbone unexpectedly received gradients")
    result = {
        "status": "ok",
        "protocol": "B2.1_oracle_slotquery_v3_real_data_smoke",
        "annot_id": batch["annot_id"][0],
        "device": str(device),
        "frames_shape": list(frames.shape),
        "epoch1_frame_numbers": first,
        "later_epoch_frame_numbers": second,
        "visual_heads": sorted(logits),
        "absolute_geometry_input": False,
        "excluded_fields_in_targets": sorted(EXCLUDED_MODEL_FIELDS & set(targets)),
        "loss": float(loss.detach().cpu()),
        "per_slot_loss": {slot: float(value.detach().cpu()) for slot, value in per_slot.items()},
        "parameter_counts": counts,
        "frozen_backbone_gradient_count": 0,
        "optimizer_step_performed": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
