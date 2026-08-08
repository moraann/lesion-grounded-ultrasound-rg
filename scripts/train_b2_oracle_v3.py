#!/usr/bin/env python3
"""Train one TUC B2.1 v3 fold with jittered cine sampling and slot queries."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ultrasound_rg.data.tuc import read_metadata_csv
from ultrasound_rg.data.tuc_oracle import (
    TUCOracleROIDataset,
    VISUAL_SLOT_VALUES,
    visual_targets_from_row,
)
from ultrasound_rg.evaluation.clinical_slots import multitask_cross_entropy, summarize_predictions
from ultrasound_rg.models.clinical.oracle_roi_b2 import OracleROIB2

B1_FROZEN_SHA256 = "ae38e954968181a8e772ad5e0e3f8bda414849be34ed882527c16b84731e6720"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--backbone-weights", type=Path, required=True)
    parser.add_argument("--upstream-b1-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--min-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--min-train-class-support", type=int, default=2)
    parser.add_argument("--min-global-metric-support", type=int, default=5)
    parser.add_argument("--eval-views", type=int, default=3, choices=(1, 3))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 requested but unsupported")
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def atomic_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def json_safe_config(args: argparse.Namespace) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


class TrainableEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(parameter.detach(), 1.0 - self.decay)

    @contextmanager
    def average_parameters(self, model: nn.Module):
        backup = {}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in self.shadow:
                    backup[name] = parameter.detach().clone()
                    parameter.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in backup:
                        parameter.copy_(backup[name])

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.shadow = state["shadow"]

    def align_to_model(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name] = self.shadow[name].to(
                    device=parameter.device, dtype=parameter.dtype
                )


def build_support_policy(
    train_set: TUCOracleROIDataset,
    metadata_path: Path,
    device: torch.device,
    *,
    min_train_support: int,
    min_global_support: int,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, list[int]], dict[str, Any]]:
    train_counts = {
        slot: torch.zeros(len(values), dtype=torch.long) for slot, values in VISUAL_SLOT_VALUES.items()
    }
    for row in train_set.metadata_rows:
        for slot, index in visual_targets_from_row(row).items():
            train_counts[slot][index] += 1
    _, all_rows = read_metadata_csv(metadata_path)
    global_counts = {
        slot: torch.zeros(len(values), dtype=torch.long) for slot, values in VISUAL_SLOT_VALUES.items()
    }
    for row in all_rows:
        for slot, index in visual_targets_from_row(row).items():
            global_counts[slot][index] += 1
    weights: dict[str, Tensor] = {}
    active: dict[str, Tensor] = {}
    supported: dict[str, list[int]] = {}
    audit: dict[str, Any] = {}
    for slot in VISUAL_SLOT_VALUES:
        enabled = train_counts[slot] >= min_train_support
        if int(enabled.sum()) < 2:
            raise RuntimeError(f"Too few learnable classes for {slot}: {train_counts[slot].tolist()}")
        value = torch.zeros_like(train_counts[slot], dtype=torch.float32)
        value[enabled] = torch.sqrt(train_counts[slot][enabled].sum() / train_counts[slot][enabled].float())
        value[enabled] = value[enabled].clamp(0.5, 3.0)
        value[enabled] /= value[enabled].mean()
        weights[slot] = value.to(device)
        active[slot] = enabled.to(device)
        supported[slot] = torch.where(global_counts[slot] >= min_global_support)[0].tolist()
        audit[slot] = {
            "train_counts": train_counts[slot].tolist(),
            "global_counts": global_counts[slot].tolist(),
            "optimized_class_indices": torch.where(enabled)[0].tolist(),
            "metric_supported_class_indices": supported[slot],
        }
    return weights, active, supported, audit


def move_batch(batch: dict[str, Any], device: torch.device):
    inputs = {
        "frames": batch["frames"].to(device, non_blocking=True),
        "frame_valid": batch["frame_valid"].to(device, non_blocking=True),
    }
    targets = {key: value.to(device, non_blocking=True) for key, value in batch["targets"].items()}
    return inputs, targets


def learning_rate(epoch: int, epochs: int, base_lr: float) -> float:
    warmup_epochs = 5
    if epoch <= warmup_epochs:
        return base_lr * epoch / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
    return base_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def evaluate_multiview(
    model: nn.Module,
    ema: TrainableEMA,
    dataset: TUCOracleROIDataset,
    *,
    batch_size: int,
    workers: int,
    device: torch.device,
    precision: str,
    class_weights: dict[str, Tensor],
    active_classes: dict[str, Tensor],
    supported_classes: dict[str, list[int]],
    label_smoothing: float,
    eval_views: int,
) -> dict[str, Any]:
    views = (1,) if eval_views == 1 else (0, 1, 2)
    summed: dict[str, Tensor] | None = None
    targets_cpu: dict[str, Tensor] | None = None
    tirads: list[int] | None = None
    annot_ids: list[str] | None = None
    model.eval()
    with ema.average_parameters(model), torch.no_grad():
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
            view_logits = {slot: [] for slot in VISUAL_SLOT_VALUES}
            view_targets = {slot: [] for slot in VISUAL_SLOT_VALUES}
            view_tirads: list[int] = []
            view_ids: list[str] = []
            for batch in loader:
                inputs, batch_targets = move_batch(batch, device)
                with autocast_context(device, precision):
                    logits = model(**inputs)
                for slot in VISUAL_SLOT_VALUES:
                    view_logits[slot].append(logits[slot].float().cpu())
                    view_targets[slot].append(batch_targets[slot].cpu())
                view_tirads.extend(int(value) for value in batch["audit_tirads_level"])
                view_ids.extend(batch["annot_id"])
            concatenated = {slot: torch.cat(parts) for slot, parts in view_logits.items()}
            if summed is None:
                summed = concatenated
                targets_cpu = {slot: torch.cat(parts) for slot, parts in view_targets.items()}
                tirads = view_tirads
                annot_ids = view_ids
            else:
                if view_ids != annot_ids:
                    raise RuntimeError("Multi-view evaluation order changed")
                for slot in VISUAL_SLOT_VALUES:
                    summed[slot] += concatenated[slot]
    assert summed is not None and targets_cpu is not None and tirads is not None and annot_ids is not None
    averaged = {slot: value / len(views) for slot, value in summed.items()}
    cpu_weights = {slot: value.cpu() for slot, value in class_weights.items()}
    cpu_active = {slot: value.cpu() for slot, value in active_classes.items()}
    val_loss, _ = multitask_cross_entropy(
        averaged,
        targets_cpu,
        cpu_weights,
        cpu_active,
        label_smoothing=label_smoothing,
    )
    predicted = {slot: averaged[slot].argmax(-1).tolist() for slot in VISUAL_SLOT_VALUES}
    targets_list = {slot: targets_cpu[slot].tolist() for slot in VISUAL_SLOT_VALUES}
    metrics = summarize_predictions(
        predicted,
        targets_list,
        released_tirads_levels=tirads,
        supported_classes=supported_classes,
    )
    metrics["loss"] = float(val_loss)
    metrics["nodule_count"] = len(annot_ids)
    metrics["eval_views"] = len(views)
    metrics["selection_score"] = (
        metrics["mean_balanced_accuracy_supported_classes"]
        + metrics["mean_macro_f1_supported_classes"]
    ) / 2
    metrics["annot_ids"] = annot_ids
    return metrics


def main() -> None:
    args = parse_args()
    if sha256(args.upstream_b1_checkpoint) != B1_FROZEN_SHA256:
        raise RuntimeError("B1 checkpoint SHA256 does not match the frozen epoch-12 model")
    if args.min_epochs > args.epochs:
        raise ValueError("min-epochs cannot exceed epochs")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but unavailable")
    seed_all(args.seed + args.fold * 1000)
    model = OracleROIB2(backbone_weights=args.backbone_weights, frames_per_cine=args.frames).to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    ema = TrainableEMA(model, args.ema_decay)
    train_set = TUCOracleROIDataset(
        args.hdf5,
        args.metadata,
        args.fold_manifest,
        split="train",
        fold=args.fold,
        frames_per_cine=args.frames,
        crop_size=args.crop_size,
        augment=True,
        seed=args.seed + args.fold * 1000,
    )
    val_set = TUCOracleROIDataset(
        args.hdf5,
        args.metadata,
        args.fold_manifest,
        split="val",
        fold=args.fold,
        frames_per_cine=args.frames,
        crop_size=args.crop_size,
        augment=False,
        seed=args.seed,
    )
    class_weights, active_classes, supported_classes, support_audit = build_support_policy(
        train_set,
        args.metadata,
        device,
        min_train_support=args.min_train_class_support,
        min_global_support=args.min_global_metric_support,
    )
    start_epoch = 1
    best_score = -math.inf
    best_loss = math.inf
    epochs_without_improvement = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("protocol") != "TUC_B2.1_oracle_slotquery_v3":
            raise RuntimeError("Refusing to resume an incompatible training protocol")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        ema.load_state_dict(checkpoint["ema"])
        ema.align_to_model(model)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_selection_score"])
        best_loss = float(checkpoint["best_val_loss"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "metrics.jsonl"
    for epoch in range(start_epoch, args.epochs + 1):
        train_set.set_epoch(epoch)
        sampling_audit = {
            train_set.records[index].annot_id: train_set.sampling_audit(index)
            for index in range(min(3, len(train_set)))
        }
        generator = torch.Generator().manual_seed(args.seed + args.fold * 1000 + epoch)
        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=False,
        )
        lr = learning_rate(epoch, args.epochs, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        loss_sum = 0.0
        nodule_count = 0
        optimizer_steps = 0
        for batch in train_loader:
            inputs, targets = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.precision):
                logits = model(**inputs)
                loss, _ = multitask_cross_entropy(
                    logits,
                    targets,
                    class_weights,
                    active_classes,
                    label_smoothing=args.label_smoothing,
                )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                args.max_grad_norm,
                error_if_nonfinite=True,
            )
            optimizer.step()
            ema.update(model)
            count = inputs["frames"].shape[0]
            loss_sum += float(loss.detach()) * count
            nodule_count += count
            optimizer_steps += 1
        val_metrics = evaluate_multiview(
            model,
            ema,
            val_set,
            batch_size=args.batch_size,
            workers=args.workers,
            device=device,
            precision=args.precision,
            class_weights=class_weights,
            active_classes=active_classes,
            supported_classes=supported_classes,
            label_smoothing=args.label_smoothing,
            eval_views=args.eval_views,
        )
        score = float(val_metrics["selection_score"])
        improved = score > best_score + 1e-6 or (
            abs(score - best_score) <= 1e-6 and val_metrics["loss"] < best_loss
        )
        if improved:
            best_score = score
            best_loss = float(val_metrics["loss"])
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / nodule_count,
            "optimizer_steps": optimizer_steps,
            "lr": lr,
            "val": val_metrics,
            "improved": improved,
            "sampling_audit": sampling_audit,
            "parameter_counts": model.parameter_counts(),
            "gpu_peak_memory_gib": (
                torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
            ),
        }
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        payload = {
            "protocol": "TUC_B2.1_oracle_slotquery_v3",
            "epoch": epoch,
            "best_selection_score": best_score,
            "best_val_loss": best_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict(),
            "config": json_safe_config(args),
            "val_metrics": val_metrics,
            "support_policy": support_audit,
            "visual_slot_values": VISUAL_SLOT_VALUES,
            "git_sha": git_sha(),
            "upstream_b1": {
                "checkpoint": str(args.upstream_b1_checkpoint.resolve()),
                "sha256": B1_FROZEN_SHA256,
                "used_in_forward": False,
                "reason": "B2.1 isolates the Oracle-ROI upper bound; B2.2 uses frozen B1.",
            },
        }
        atomic_save(payload, args.output_dir / "latest.pt")
        if improved:
            atomic_save(payload, args.output_dir / "best.pt")
        print(json.dumps(row), flush=True)
        if epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
            print(f"early_stopping epoch={epoch} best_score={best_score:.6f}", flush=True)
            break


if __name__ == "__main__":
    main()
