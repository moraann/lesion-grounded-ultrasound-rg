"""Evaluate the frozen B1 Mask2Former checkpoint on official TN3K test once."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.evaluation.roi import evaluate_mask2former_b1
from ultrasound_rg.models.roi.mask2former_b1 import load_tn3k_b1_offline

EXPECTED_MISMATCH_KEYS = {
    "class_predictor.bias",
    "class_predictor.weight",
    "criterion.empty_weight",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def collate_raw(batch):
    return tuple(zip(*batch))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers non-negative")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    checkpoint_path = args.checkpoint.expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if int(checkpoint.get("epoch", -1)) != 12:
        print(
            "WARNING: B1 final protocol selected epoch 12 by fold0-val Dice; "
            f"loaded checkpoint epoch={checkpoint.get('epoch')}",
            flush=True,
        )

    processor, model, loading_info = load_tn3k_b1_offline(args.model_dir)
    mismatch_keys = {item[0] for item in loading_info.get("mismatched_keys", [])}
    if mismatch_keys != EXPECTED_MISMATCH_KEYS:
        raise RuntimeError(
            "Unexpected B1 base-weight mismatch keys: "
            f"expected={sorted(EXPECTED_MISMATCH_KEYS)}, got={sorted(mismatch_keys)}"
        )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    dataset = TN3KDataset(args.data_root, "test")
    if len(dataset) != 614:
        raise RuntimeError(f"Expected official TN3K test size 614, got {len(dataset)}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        collate_fn=collate_raw,
    )

    metrics = evaluate_mask2former_b1(model, processor, loader, device)
    nonfinite = [key for key, value in metrics.items() if not math.isfinite(float(value))]
    if nonfinite:
        raise RuntimeError(f"Non-finite official-test metrics: {nonfinite}")

    train_config = checkpoint.get("config", {})
    result = {
        "status": "ok",
        "protocol": "tn3k_official_test",
        "model": "B1_Mask2Former_Swin-S",
        "test_samples": len(dataset),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_best_val_top1_mask_dice": float(
            checkpoint.get("best_val_top1_mask_dice", float("nan"))
        ),
        "training_git_sha": checkpoint.get("git_sha", "unknown"),
        "evaluation_git_sha": git_sha(),
        "model_selection": "best fold0 validation top1_mask_dice; test never used for selection",
        "test_use_policy": "single frozen-checkpoint final evaluation; no post-test tuning",
        "train_config": train_config,
        "metrics": metrics,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
