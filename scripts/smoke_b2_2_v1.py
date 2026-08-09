#!/usr/bin/env python3
"""Real cached-feature forward/backward smoke for the B2.2 selector path."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import torch

from ultrasound_rg.models.clinical.frozen_b1_slotquery_b2 import FrozenB1SlotQueryB2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--oracle-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    oracle = torch.load(args.oracle_checkpoint, map_location="cpu", weights_only=False)
    if oracle.get("protocol") != "TUC_B2.1_oracle_slotquery_v3":
        raise RuntimeError("B2.2 smoke requires a B2.1 v3 Oracle checkpoint")
    frames = int(oracle["config"]["frames"])
    with h5py.File(args.cache, "r") as cache:
        if not bool(cache.attrs.get("complete", False)):
            raise RuntimeError("Smoke cache is incomplete")
        roi = torch.from_numpy(cache["candidate_roi_features"][:1].astype("float32"))[:, None]
        query = torch.from_numpy(cache["candidate_query_tokens"][:1].astype("float32"))[:, None]
        scores = torch.from_numpy(cache["candidate_scores"][:1].astype("float32"))[:, None]
        valid = torch.from_numpy(cache["candidate_valid"][:1])[:, None]
        ious = torch.from_numpy(cache["candidate_ious"][:1].astype("float32"))[:, None]
        cache_contract = {
            "b1_checkpoint_sha256": str(cache.attrs["b1_checkpoint_sha256"]),
            "rows": int(cache.attrs["rows"]),
            "top_k": int(cache.attrs["top_k"]),
        }
    oracle_state = dict(oracle["model"])
    for name, value in oracle["ema"]["shadow"].items():
        oracle_state[name] = value
    model = FrozenB1SlotQueryB2(frames_per_cine=frames).to(device).train()
    warm_start = model.load_oracle_downstream(oracle_state)
    warm_start["oracle_ema_applied"] = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    roi = roi.to(device)
    query = query.to(device)
    scores = scores.to(device)
    valid = valid.to(device)
    ious = ious.to(device)
    frame_valid = torch.ones(1, 1, dtype=torch.bool, device=device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(roi, query, scores, valid, frame_valid)
        teacher = ious / ious.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        selector_loss = -(teacher * output["selector_logits"].log_softmax(dim=-1)).sum()
        slot_probe = sum(value.float().square().mean() for value in output["slot_logits"].values())
        loss = selector_loss + 0.01 * slot_probe
    if not math.isfinite(float(loss.detach())):
        raise RuntimeError("Non-finite B2.2 smoke loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if not all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
        raise RuntimeError("Non-finite B2.2 parameter after smoke optimizer step")
    result = {
        "status": "ok",
        "protocol": "TUC_B2.2_frozen_B1_slotquery_v1_real_cache_smoke",
        "device": str(device),
        "precision": "bf16",
        "optimizer_step_performed": True,
        "loss": float(loss.detach()),
        "selector_loss": float(selector_loss.detach()),
        "parameter_counts": model.parameter_counts(),
        "warm_start": warm_start,
        "cache_contract": cache_contract,
        "gt_mask_used_in_model_forward": False,
        "candidate_iou_used_only_as_selector_training_target": True,
        "slot_shapes": {name: list(value.shape) for name, value in output["slot_logits"].items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
