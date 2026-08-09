#!/usr/bin/env python3
"""Evaluate a B2.2 fold without GT in the primary candidate-selection path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ultrasound_rg.data.tuc_frozen_b1 import TUCFrozenB1FeatureDataset
from ultrasound_rg.evaluation.frozen_b1_slots import evaluate_b2_2_multiview
from ultrasound_rg.models.clinical.frozen_b1_slotquery_b2 import FrozenB1SlotQueryB2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("protocol") != "TUC_B2.2_frozen_B1_slotquery_v1":
        raise RuntimeError("Not a B2.2 v1 checkpoint")
    config = checkpoint["config"]
    fold = int(config["fold"])
    frames = int(config["frames"])
    dataset = TUCFrozenB1FeatureDataset(
        args.cache,
        args.metadata,
        args.fold_manifest,
        split="val",
        fold=fold,
        frames_per_cine=frames,
        augment=False,
    )
    model = FrozenB1SlotQueryB2(frames_per_cine=frames)
    model.load_state_dict(checkpoint["model"])
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in checkpoint["ema"]["shadow"].items():
            parameters[name].copy_(value)
    model.to(device).eval()
    supported = {
        slot: audit["metric_supported_class_indices"]
        for slot, audit in checkpoint["support_policy"].items()
    }
    evaluation = evaluate_b2_2_multiview(
        model,
        dataset,
        device=device,
        batch_size=args.batch_size,
        workers=args.workers,
        supported_classes=supported,
        eval_views=3,
    )
    result = {
        "protocol": "TUC_B2.2_frozen_B1_slotquery_v1_heldout_eval",
        "fold": fold,
        "checkpoint": str(args.checkpoint.resolve()),
        "ema_applied": True,
        **evaluation,
        "leakage_guard": checkpoint["leakage_guard"],
        "upstream_b1": checkpoint["upstream_b1"],
        "oracle_warm_start": checkpoint["oracle_warm_start"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "fold": fold, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
