"""Evaluate a frozen ROI B0 checkpoint on the official TN3K test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.evaluation.roi import evaluate_roi
from ultrasound_rg.models.roi.mask_rcnn import build_mask_rcnn_b0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def collate_fn(batch):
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
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    train_config = checkpoint["config"]
    model = build_mask_rcnn_b0(
        pretrained=False,
        min_size=int(train_config.get("min_size", 512)),
        max_size=int(train_config.get("max_size", 1024)),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    dataset = TN3KDataset(args.data_root, "test")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        collate_fn=collate_fn,
    )

    metrics = evaluate_roi(model, loader, device)
    result = {
        "protocol": "tn3k_official_test",
        "test_samples": len(dataset),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "training_git_sha": checkpoint.get("git_sha", "unknown"),
        "evaluation_git_sha": git_sha(),
        "model_selection": "best validation top1_mask_dice",
        "train_config": train_config,
        "metrics": metrics,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
