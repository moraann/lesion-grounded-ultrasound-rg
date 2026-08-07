"""Fail-fast acceptance check for the completed B1.2a one-epoch pilot."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-epoch", type=int, default=1)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def optimizer_step_range(optimizer_state: dict) -> tuple[int, int, int]:
    steps = []
    for state in optimizer_state.get("state", {}).values():
        step = state.get("step")
        if step is not None:
            steps.append(int(step.item()) if torch.is_tensor(step) else int(step))
    if not steps:
        return 0, 0, 0
    return len(steps), min(steps), max(steps)


def main() -> int:
    args = parse_args()
    summary_path = args.output_dir / "run_summary.json"
    config_path = args.output_dir / "config.json"
    metrics_path = args.output_dir / "metrics.jsonl"
    last_path = args.output_dir / "last.pt"
    best_path = args.output_dir / "best.pt"

    errors: list[str] = []
    required_paths = [summary_path, config_path, metrics_path, last_path, best_path]
    for path in required_paths:
        if not path.is_file():
            errors.append(f"missing artifact: {path}")
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1

    summary = load_json(summary_path)
    config = load_json(config_path)
    with metrics_path.open("r", encoding="utf-8") as file:
        metric_rows = [json.loads(line) for line in file if line.strip()]
    checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)

    expected_values = {
        "status": "ok",
        "precision": "bf16",
        "grad_scaler_used": False,
        "world_size": 2,
        "batch_size_per_gpu": 4,
        "global_batch_size": 8,
        "train_samples": 2303,
        "val_samples": 576,
        "completed_epoch": args.expected_epoch,
    }
    for key, expected in expected_values.items():
        if summary.get(key) != expected:
            errors.append(f"summary[{key!r}]={summary.get(key)!r}, expected {expected!r}")

    config_expected = {
        "fold": 0,
        "precision": "bf16",
        "grad_scaler_used": False,
        "world_size": 2,
        "batch_size": 4,
        "global_batch_size": 8,
        "train_samples": 2303,
        "val_samples": 576,
    }
    for key, expected in config_expected.items():
        if config.get(key) != expected:
            errors.append(f"config[{key!r}]={config.get(key)!r}, expected {expected!r}")

    if len(metric_rows) != args.expected_epoch:
        errors.append(
            f"metrics.jsonl has {len(metric_rows)} rows, expected {args.expected_epoch}"
        )
    if metric_rows:
        last_metrics = metric_rows[-1]
        if last_metrics.get("epoch") != args.expected_epoch:
            errors.append(
                f"last metric epoch={last_metrics.get('epoch')!r}, "
                f"expected {args.expected_epoch}"
            )
        bad_numeric = [
            key
            for key, value in last_metrics.items()
            if isinstance(value, (int, float)) and not math.isfinite(float(value))
        ]
        if bad_numeric:
            errors.append(f"non-finite metrics: {bad_numeric}")
        if float(last_metrics.get("train_loss", float("nan"))) <= 0:
            errors.append("train_loss must be finite and positive")
        if float(last_metrics.get("cuda_peak_memory_mib_max", 0.0)) <= 0:
            errors.append("CUDA peak-memory metric is missing or invalid")

    if checkpoint.get("epoch") != args.expected_epoch:
        errors.append(
            f"last.pt epoch={checkpoint.get('epoch')!r}, expected {args.expected_epoch}"
        )
    if checkpoint.get("precision") != "bf16" or checkpoint.get("grad_scaler_used") is not False:
        errors.append("last.pt does not record the frozen BF16/no-GradScaler protocol")
    for key in ("model", "optimizer", "scheduler", "config", "metrics"):
        if key not in checkpoint:
            errors.append(f"last.pt missing key: {key}")
    if "optimizer" in checkpoint:
        state_count, step_min, step_max = optimizer_step_range(checkpoint["optimizer"])
        if state_count == 0 or step_min <= 0 or step_min != step_max:
            errors.append(
                "optimizer state is not uniformly advanced: "
                f"count={state_count}, step_range=[{step_min}, {step_max}]"
            )

    if errors:
        print("B1.2a PILOT FAIL")
        for error in errors:
            print(f"- {error}")
        return 1

    last_metrics = metric_rows[-1]
    print("B1.2a PILOT PASS")
    print(
        json.dumps(
            {
                "epoch": args.expected_epoch,
                "train_loss": last_metrics["train_loss"],
                "top1_mask_dice": last_metrics["top1_mask_dice"],
                "top1_mask_iou": last_metrics["top1_mask_iou"],
                "recall@5_iou0.5": last_metrics["recall@5_iou0.5"],
                "cuda_peak_memory_mib_max": last_metrics["cuda_peak_memory_mib_max"],
                "optimizer_step_range": [step_min, step_max],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
