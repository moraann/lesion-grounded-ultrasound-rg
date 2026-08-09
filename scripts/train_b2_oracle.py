#!/usr/bin/env python3
"""Train one stable TUC B2.1 Oracle-ROI fold with staged ResNet-34 tuning."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from ultrasound_rg.data.tuc_oracle import TUCOracleROIDataset, VISUAL_SLOT_VALUES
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
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2, help="Per GPU")
    parser.add_argument("--workers", type=int, default=2, help="Per GPU")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--unfreeze-epoch", type=int, default=13)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


class NoPaddingDistributedEvalSampler(Sampler[int]):
    def __init__(self, length: int, rank: int, world_size: int) -> None:
        self.length = length
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(range(self.rank, self.length, self.world_size))

    def __len__(self) -> int:
        return max(0, (self.length - self.rank + self.world_size - 1) // self.world_size)


def distributed_context() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        return rank, world_size, local_rank, torch.device("cuda", local_rank)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def seed_all(seed: int, rank: int) -> None:
    value = seed + rank
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def unwrap(model: nn.Module) -> OracleROIB2:
    return model.module if isinstance(model, DistributedDataParallel) else model


def autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 requested but unsupported")
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def move_batch(batch: dict[str, Any], device: torch.device):
    inputs = {
        "frames": batch["frames"].to(device, non_blocking=True),
        "geometry": batch["geometry"].to(device, non_blocking=True),
        "frame_valid": batch["frame_valid"].to(device, non_blocking=True),
    }
    targets = {key: value.to(device, non_blocking=True) for key, value in batch["targets"].items()}
    return inputs, targets


def class_weights(dataset: TUCOracleROIDataset, device: torch.device) -> dict[str, Tensor]:
    from ultrasound_rg.data.tuc_oracle import visual_targets_from_row

    counts = {
        slot: torch.zeros(len(values), dtype=torch.float32)
        for slot, values in VISUAL_SLOT_VALUES.items()
    }
    for row in dataset.metadata_rows:
        for slot, index in visual_targets_from_row(row).items():
            counts[slot][index] += 1
    result = {}
    for slot, slot_counts in counts.items():
        present = slot_counts > 0
        weights = torch.ones_like(slot_counts)
        weights[present] = torch.sqrt(slot_counts[present].sum() / slot_counts[present])
        weights = weights.clamp(0.5, 4.0)
        weights = weights / weights[present].mean()
        result[slot] = weights.to(device)
    return result


def evaluate(model, loader, device, precision, weights, world_size):
    model.eval()
    local = {
        "loss_sum": 0.0,
        "count": 0,
        "predicted": {slot: [] for slot in VISUAL_SLOT_VALUES},
        "targets": {slot: [] for slot in VISUAL_SLOT_VALUES},
        "tirads": [],
    }
    with torch.no_grad():
        for batch in loader:
            inputs, targets = move_batch(batch, device)
            with autocast_context(device, precision):
                logits = model(**inputs)
                loss, _ = multitask_cross_entropy(logits, targets, weights)
            count = inputs["frames"].shape[0]
            local["loss_sum"] += float(loss.detach().cpu()) * count
            local["count"] += count
            for slot in VISUAL_SLOT_VALUES:
                local["predicted"][slot].extend(logits[slot].argmax(-1).cpu().tolist())
                local["targets"][slot].extend(targets[slot].cpu().tolist())
            local["tirads"].extend(batch["audit_tirads_level"].tolist())

    gathered = [None] * world_size
    if dist.is_initialized():
        dist.all_gather_object(gathered, local)
    else:
        gathered = [local]
    merged = {
        "loss_sum": sum(item["loss_sum"] for item in gathered),
        "count": sum(item["count"] for item in gathered),
        "predicted": {slot: [] for slot in VISUAL_SLOT_VALUES},
        "targets": {slot: [] for slot in VISUAL_SLOT_VALUES},
        "tirads": [],
    }
    for item in gathered:
        for slot in VISUAL_SLOT_VALUES:
            merged["predicted"][slot].extend(item["predicted"][slot])
            merged["targets"][slot].extend(item["targets"][slot])
        merged["tirads"].extend(item["tirads"])
    metrics = summarize_predictions(
        merged["predicted"], merged["targets"], released_tirads_levels=merged["tirads"]
    )
    metrics["loss"] = merged["loss_sum"] / merged["count"]
    metrics["nodule_count"] = merged["count"]
    metrics["selection_score"] = (
        metrics["mean_balanced_accuracy_present_classes"]
        + metrics["mean_macro_f1_present_classes"]
    ) / 2
    return metrics


def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def set_epoch_learning_rates(
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    epochs: int,
    unfreeze_epoch: int,
    head_lr: float,
    backbone_lr: float,
) -> None:
    warmup = min(1.0, epoch / 3)
    head_progress = (epoch - 1) / max(1, epochs - 1)
    optimizer.param_groups[0]["lr"] = head_lr * warmup * 0.5 * (
        1.0 + math.cos(math.pi * head_progress)
    )
    if epoch < unfreeze_epoch:
        optimizer.param_groups[1]["lr"] = 0.0
    else:
        progress = (epoch - unfreeze_epoch) / max(1, epochs - unfreeze_epoch)
        optimizer.param_groups[1]["lr"] = backbone_lr * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )


def json_safe_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def main() -> None:
    args = parse_args()
    if sha256(args.upstream_b1_checkpoint) != B1_FROZEN_SHA256:
        raise RuntimeError("B1 checkpoint SHA256 does not match the frozen epoch-12 model")
    if not 1 <= args.unfreeze_epoch <= args.epochs:
        raise ValueError("unfreeze_epoch must fall within the training schedule")

    rank, world_size, local_rank, device = distributed_context()
    seed_all(args.seed, rank)

    checkpoint = None
    start_epoch = 1
    best_score = -math.inf
    best_loss = math.inf
    epochs_without_improvement = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_selection_score"])
        best_loss = float(checkpoint["best_val_loss"])
        epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))

    initial_stage = "layer4" if start_epoch >= args.unfreeze_epoch else "frozen"
    raw_model = OracleROIB2(
        backbone_weights=args.backbone_weights,
        frames_per_cine=args.frames,
        backbone_stage=initial_stage,
    )
    if checkpoint:
        raw_model.load_state_dict(checkpoint["model"])
    raw_model.to(device)
    model: nn.Module = raw_model
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank])

    head_parameters = [
        parameter
        for name, parameter in raw_model.named_parameters()
        if not name.startswith("backbone.")
    ]
    layer4_parameters = list(raw_model.backbone.layer4.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": head_parameters, "lr": args.head_lr, "name": "b2_new_modules"},
            {"params": layer4_parameters, "lr": 0.0, "name": "resnet34_layer4"},
        ],
        weight_decay=args.weight_decay,
    )
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    train_set = TUCOracleROIDataset(
        args.hdf5,
        args.metadata,
        args.fold_manifest,
        split="train",
        fold=args.fold,
        frames_per_cine=args.frames,
        crop_size=args.crop_size,
        augment=True,
    )
    val_set = TUCOracleROIDataset(
        args.hdf5,
        args.metadata,
        args.fold_manifest,
        split="val",
        fold=args.fold,
        frames_per_cine=args.frames,
        crop_size=args.crop_size,
    )
    train_sampler = (
        DistributedSampler(train_set, shuffle=True, seed=args.seed) if world_size > 1 else None
    )
    val_sampler = NoPaddingDistributedEvalSampler(len(val_set), rank, world_size)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    weights = class_weights(train_set, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "metrics.jsonl"

    for epoch in range(start_epoch, args.epochs + 1):
        if epoch == args.unfreeze_epoch and unwrap(model).backbone_stage != "layer4":
            if dist.is_initialized():
                dist.barrier()
            raw_model = unwrap(model)
            raw_model.set_backbone_stage("layer4")
            model = raw_model
            if world_size > 1:
                model = DistributedDataParallel(model, device_ids=[local_rank])
        set_epoch_learning_rates(
            optimizer,
            epoch=epoch,
            epochs=args.epochs,
            unfreeze_epoch=args.unfreeze_epoch,
            head_lr=args.head_lr,
            backbone_lr=args.backbone_lr,
        )
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        count = 0
        for batch in train_loader:
            inputs, targets = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.precision):
                logits = model(**inputs)
                loss, _ = multitask_cross_entropy(logits, targets, weights)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                args.max_grad_norm,
                error_if_nonfinite=True,
            )
            optimizer.step()
            batch_count = inputs["frames"].shape[0]
            loss_sum += float(loss.detach().cpu()) * batch_count
            count += batch_count

        val_metrics = evaluate(model, val_loader, device, args.precision, weights, world_size)
        local_totals = torch.tensor([loss_sum, count], dtype=torch.float64, device=device)
        if dist.is_initialized():
            dist.all_reduce(local_totals)
        train_loss = float(local_totals[0] / local_totals[1])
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
            "train_loss": train_loss,
            "val": val_metrics,
            "lr": {group["name"]: group["lr"] for group in optimizer.param_groups},
            "backbone_stage": unwrap(model).backbone_stage,
            "parameter_counts": unwrap(model).parameter_counts(),
            "improved": improved,
        }
        if rank == 0:
            with history_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row) + "\n")
            payload = {
                "protocol": "TUC_B2.1_oracle_roi_resnet34_fold_v2",
                "epoch": epoch,
                "best_selection_score": best_score,
                "best_val_loss": best_loss,
                "epochs_without_improvement": epochs_without_improvement,
                "model": unwrap(model).state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": json_safe_config(args),
                "val_metrics": val_metrics,
                "visual_slot_values": VISUAL_SLOT_VALUES,
                "backbone_stage": unwrap(model).backbone_stage,
                "git_sha": git_sha(),
                "upstream_b1": {
                    "checkpoint": str(args.upstream_b1_checkpoint.resolve()),
                    "sha256": B1_FROZEN_SHA256,
                    "used_in_forward": False,
                    "reason": "B2.1 is the Oracle-ROI upper-bound isolation stage.",
                },
            }
            atomic_save(payload, args.output_dir / "latest.pt")
            if improved:
                atomic_save(payload, args.output_dir / "best.pt")
            print(json.dumps(row), flush=True)

        stop = epochs_without_improvement >= args.early_stopping_patience
        stop_tensor = torch.tensor(int(stop), device=device)
        if dist.is_initialized():
            dist.broadcast(stop_tensor, src=0)
            dist.barrier()
        if bool(stop_tensor.item()):
            if rank == 0:
                print(f"early_stopping epoch={epoch} best_score={best_score:.6f}", flush=True)
            break

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
