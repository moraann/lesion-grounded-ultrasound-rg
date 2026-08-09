#!/usr/bin/env python3
"""Train one B2.2 fold from cached frozen-B1 Top-K candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ultrasound_rg.data.tuc import read_metadata_csv
from ultrasound_rg.data.tuc_frozen_b1 import TUCFrozenB1FeatureDataset
from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_VALUES, visual_targets_from_row
from ultrasound_rg.evaluation.clinical_slots import multitask_cross_entropy
from ultrasound_rg.evaluation.frozen_b1_slots import evaluate_b2_2_multiview
from ultrasound_rg.models.clinical.frozen_b1_slotquery_b2 import FrozenB1SlotQueryB2

B1_FROZEN_SHA256 = "ae38e954968181a8e772ad5e0e3f8bda414849be34ed882527c16b84731e6720"
PROTOCOL = "TUC_B2.2_frozen_B1_slotquery_v1"
IMMUTABLE_FIELDS = (
    "cache",
    "metadata",
    "fold_manifest",
    "oracle_checkpoint",
    "fold",
    "batch_size",
    "frames",
    "selector_lr",
    "downstream_lr",
    "weight_decay",
    "selector_loss_weight",
    "seed",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--oracle-checkpoint", type=Path, required=True)
    parser.add_argument("--b1-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--selector-lr", type=float, default=2e-4)
    parser.add_argument("--downstream-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--selector-loss-weight", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--min-train-class-support", type=int, default=2)
    parser.add_argument("--min-global-metric-support", type=int, default=5)
    parser.add_argument("--eval-views", type=int, default=3, choices=(1, 3))
    parser.add_argument("--seed", type=int, default=42)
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
    torch.cuda.manual_seed_all(seed)


def atomic_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def json_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


class TrainableEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone() for name, parameter in model.named_parameters()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            self.shadow[name].lerp_(parameter.detach(), 1.0 - self.decay)

    @contextmanager
    def average_parameters(self, model: nn.Module):
        backup = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    parameter.copy_(backup[name])

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any], model: nn.Module) -> None:
        self.decay = float(state["decay"])
        parameters = dict(model.named_parameters())
        self.shadow = {
            name: value.to(parameters[name].device, parameters[name].dtype)
            for name, value in state["shadow"].items()
        }


def build_support_policy(
    train_set: TUCFrozenB1FeatureDataset,
    metadata_path: Path,
    device: torch.device,
    *,
    min_train_support: int,
    min_global_support: int,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, list[int]], dict[str, Any]]:
    train_counts = {
        slot: torch.zeros(len(values), dtype=torch.long)
        for slot, values in VISUAL_SLOT_VALUES.items()
    }
    for row in train_set.metadata_rows:
        for slot, index in visual_targets_from_row(row).items():
            train_counts[slot][index] += 1
    _, rows = read_metadata_csv(metadata_path)
    global_counts = {
        slot: torch.zeros(len(values), dtype=torch.long)
        for slot, values in VISUAL_SLOT_VALUES.items()
    }
    for row in rows:
        for slot, index in visual_targets_from_row(row).items():
            global_counts[slot][index] += 1
    weights = {}
    active = {}
    supported = {}
    audit = {}
    for slot in VISUAL_SLOT_VALUES:
        enabled = train_counts[slot] >= min_train_support
        value = torch.zeros_like(train_counts[slot], dtype=torch.float32)
        value[enabled] = torch.sqrt(
            train_counts[slot][enabled].sum() / train_counts[slot][enabled].float()
        )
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
    names = (
        "candidate_roi_features",
        "candidate_query_tokens",
        "candidate_scores",
        "candidate_valid",
        "candidate_ious",
        "frame_valid",
    )
    inputs = {name: batch[name].to(device, non_blocking=True) for name in names}
    targets = {
        slot: value.to(device, non_blocking=True)
        for slot, value in batch["targets"].items()
    }
    return inputs, targets


def selector_teacher_loss(
    selector_logits: Tensor,
    candidate_ious: Tensor,
    candidate_valid: Tensor,
    frame_valid: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    ious = candidate_ious.masked_fill(~candidate_valid, 0.0)
    total = ious.sum(dim=-1)
    supervised = (total > 0) & frame_valid
    if not bool(supervised.any()):
        return selector_logits.sum() * 0.0, {"supervised_frame_fraction": 0.0}
    teacher = ious / total.clamp_min(1e-8).unsqueeze(-1)
    loss_by_frame = -(teacher * selector_logits.log_softmax(dim=-1)).sum(dim=-1)
    loss = loss_by_frame[supervised].mean()
    chosen = selector_logits.argmax(dim=-1)
    best = ious.argmax(dim=-1)
    hit = (chosen == best)[supervised].float().mean()
    selected_iou = ious.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)[supervised].mean()
    best_iou = ious.max(dim=-1).values[supervised].mean()
    return loss, {
        "supervised_frame_fraction": float(supervised.sum() / frame_valid.sum().clamp_min(1)),
        "selector_best_index_accuracy": float(hit),
        "selector_selected_iou": float(selected_iou),
        "selector_best_topk_iou": float(best_iou),
    }


def lr_factor(epoch: int, epochs: int) -> float:
    warmup = 4
    if epoch <= warmup:
        return epoch / warmup
    progress = (epoch - warmup) / max(1, epochs - warmup)
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))


def resume_mismatches(previous: dict[str, Any], current: dict[str, Any]) -> list[str]:
    return [
        f"{field}: checkpoint={previous.get(field)!r}, current={current.get(field)!r}"
        for field in IMMUTABLE_FIELDS
        if previous.get(field) != current.get(field)
    ]


def main() -> None:
    args = parse_args()
    if args.min_epochs > args.epochs:
        raise ValueError("min-epochs cannot exceed epochs")
    if sha256(args.b1_checkpoint) != B1_FROZEN_SHA256:
        raise RuntimeError("B1 checkpoint hash mismatch")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("B2.2 training requires CUDA BF16")
    with h5py.File(args.cache, "r") as cache:
        if not bool(cache.attrs.get("complete", False)):
            raise RuntimeError("B2.2 cache is incomplete")
        if str(cache.attrs.get("b1_checkpoint_sha256")) != B1_FROZEN_SHA256:
            raise RuntimeError("B2.2 cache was not generated by the frozen B1 checkpoint")
        cache_hashes = {
            key: str(cache.attrs[key])
            for key in (
                "source_hdf5_sha256",
                "metadata_sha256",
                "b1_checkpoint_sha256",
                "resnet34_weights_sha256",
            )
        }
    seed_all(args.seed + args.fold * 1000)
    oracle = torch.load(args.oracle_checkpoint, map_location="cpu", weights_only=False)
    if oracle.get("protocol") != "TUC_B2.1_oracle_slotquery_v3":
        raise RuntimeError("Oracle warm-start checkpoint protocol mismatch")
    if int(oracle["config"]["fold"]) != args.fold:
        raise RuntimeError("Oracle warm-start fold mismatch")
    oracle_hash = sha256(args.oracle_checkpoint)

    oracle_state = dict(oracle["model"])
    for name, value in oracle["ema"]["shadow"].items():
        oracle_state[name] = value
    model = FrozenB1SlotQueryB2(frames_per_cine=args.frames).to(device)
    warm_start = model.load_oracle_downstream(oracle_state)
    warm_start["oracle_ema_applied"] = True
    selector_parameters = []
    downstream_parameters = []
    for name, parameter in model.named_parameters():
        if "selector" in name:
            selector_parameters.append(parameter)
        else:
            downstream_parameters.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": selector_parameters, "lr": args.selector_lr, "base_lr": args.selector_lr},
            {
                "params": downstream_parameters,
                "lr": args.downstream_lr,
                "base_lr": args.downstream_lr,
            },
        ],
        weight_decay=args.weight_decay,
    )
    ema = TrainableEMA(model, args.ema_decay)
    train_set = TUCFrozenB1FeatureDataset(
        args.cache,
        args.metadata,
        args.fold_manifest,
        split="train",
        fold=args.fold,
        frames_per_cine=args.frames,
        augment=True,
        seed=args.seed + args.fold * 1000,
    )
    val_set = TUCFrozenB1FeatureDataset(
        args.cache,
        args.metadata,
        args.fold_manifest,
        split="val",
        fold=args.fold,
        frames_per_cine=args.frames,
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
    config = json_config(args)
    start_epoch = 1
    best_score = -math.inf
    epochs_without_improvement = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("protocol") != PROTOCOL:
            raise RuntimeError("Refusing incompatible B2.2 resume checkpoint")
        mismatches = resume_mismatches(checkpoint["config"], config)
        if mismatches:
            raise RuntimeError("Resume config mismatch: " + "; ".join(mismatches))
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        ema.load_state_dict(checkpoint["ema"], model)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_selection_score"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = args.output_dir / "metrics.jsonl"
    for epoch in range(start_epoch, args.epochs + 1):
        train_set.set_epoch(epoch)
        sampling_audit = {
            train_set.records[index].annot_id: train_set.sampling_audit(index)
            for index in range(min(3, len(train_set)))
        }
        generator = torch.Generator().manual_seed(args.seed + args.fold * 1000 + epoch)
        loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=False,
        )
        factor = lr_factor(epoch, args.epochs)
        for group in optimizer.param_groups:
            group["lr"] = float(group["base_lr"]) * factor
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        totals = {"loss": 0.0, "slot": 0.0, "selector": 0.0, "nodules": 0, "steps": 0}
        for batch in loader:
            inputs, targets = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(
                    inputs["candidate_roi_features"],
                    inputs["candidate_query_tokens"],
                    inputs["candidate_scores"],
                    inputs["candidate_valid"],
                    inputs["frame_valid"],
                )
                slot_loss, _ = multitask_cross_entropy(
                    outputs["slot_logits"],
                    targets,
                    class_weights,
                    active_classes,
                    label_smoothing=args.label_smoothing,
                )
                selector_loss, _ = selector_teacher_loss(
                    outputs["selector_logits"],
                    inputs["candidate_ious"],
                    inputs["candidate_valid"],
                    inputs["frame_valid"],
                )
                loss = slot_loss + args.selector_loss_weight * selector_loss
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite B2.2 loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            ema.update(model)
            count = int(inputs["frame_valid"].shape[0])
            totals["loss"] += float(loss.detach()) * count
            totals["slot"] += float(slot_loss.detach()) * count
            totals["selector"] += float(selector_loss.detach()) * count
            totals["nodules"] += count
            totals["steps"] += 1
        if not all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
            raise RuntimeError("Non-finite B2.2 parameter after epoch")
        with ema.average_parameters(model):
            validation = evaluate_b2_2_multiview(
                model,
                val_set,
                device=device,
                batch_size=args.batch_size,
                workers=args.workers,
                supported_classes=supported_classes,
                eval_views=args.eval_views,
            )
        score = float(validation["mode_metrics"]["learned"]["selection_score"])
        improved = score > best_score + 1e-6
        if improved:
            best_score = score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / totals["nodules"],
            "train_slot_loss": totals["slot"] / totals["nodules"],
            "train_selector_loss": totals["selector"] / totals["nodules"],
            "optimizer_steps": totals["steps"],
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
            "val": validation,
            "improved": improved,
            "best_selection_score": best_score,
            "epochs_without_improvement": epochs_without_improvement,
            "sampling_audit": sampling_audit,
            "parameter_counts": model.parameter_counts(),
            "gpu_peak_memory_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        }
        with history.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        payload = {
            "protocol": PROTOCOL,
            "epoch": epoch,
            "best_selection_score": best_score,
            "epochs_without_improvement": epochs_without_improvement,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict(),
            "config": config,
            "val": validation,
            "support_policy": support_audit,
            "visual_slot_values": VISUAL_SLOT_VALUES,
            "git_sha": git_sha(),
            "cache_hashes": cache_hashes,
            "upstream_b1": {
                "checkpoint": str(args.b1_checkpoint.resolve()),
                "sha256": B1_FROZEN_SHA256,
                "used_in_forward": True,
                "frozen": True,
            },
            "oracle_warm_start": {
                "checkpoint": str(args.oracle_checkpoint.resolve()),
                "sha256": oracle_hash,
                "fold": args.fold,
                **warm_start,
            },
            "leakage_guard": {
                "gt_mask_used_in_model_forward": False,
                "gt_candidate_iou_used_only_as_training_selector_target": True,
                "validation_primary_selection_mode": "learned_without_gt",
                "teacher_selection_mode_audit_only": True,
                "absolute_geometry_input": False,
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
