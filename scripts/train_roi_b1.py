"""Train TN3K B1 Mask2Former on fold0 with BF16 and optional 2-GPU DDP resume."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler

from ultrasound_rg.data.mask2former_b1 import TN3KMask2FormerCollator
from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.data.transforms import RandomHorizontalFlip
from ultrasound_rg.evaluation.roi import evaluate_mask2former_b1
from ultrasound_rg.models.roi.mask2former_b1 import (
    DEFAULT_B1_MODEL_DIR,
    load_tn3k_b1_offline,
)

EXPECTED_MISMATCH_KEYS = {
    "class_predictor.bias",
    "class_predictor.weight",
    "criterion.empty_weight",
}
IMMUTABLE_RESUME_FIELDS = (
    "fold",
    "batch_size",
    "world_size",
    "lr",
    "weight_decay",
    "max_grad_norm",
    "lr_milestones",
    "lr_gamma",
    "seed",
    "model_dir",
    "data_root",
    "hflip",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_B1_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4, help="Per GPU")
    parser.add_argument("--workers", type=int, default=4, help="Per GPU")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=0.01)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[20, 27])
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-hflip", action="store_true")
    parser.add_argument("--expected-world-size", type=int, default=2)
    return parser.parse_args()


def distributed_context() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    else:
        rank = 0
        world_size = 1
        local_rank = 0
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    if not torch.cuda.is_available():
        raise RuntimeError("B1 training requires CUDA")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("B1 training requires CUDA BF16 support")
    return rank, world_size, local_rank, torch.device("cuda", local_rank)


def seed_everything(seed: int, rank: int) -> None:
    effective_seed = seed + rank
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    torch.cuda.manual_seed_all(effective_seed)


def seed_epoch(seed: int, rank: int, epoch: int) -> None:
    """Make stochastic model operations reproducible across epoch-boundary resume."""
    effective_seed = seed + 1_000_003 * epoch + rank
    torch.manual_seed(effective_seed)
    torch.cuda.manual_seed(effective_seed)


class DistributedEvalSampler(Sampler[int]):
    """Shard validation without DistributedSampler padding/duplication."""

    def __init__(self, dataset: Dataset, rank: int, world_size: int) -> None:
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self) -> int:
        remaining = len(self.dataset) - self.rank
        return max(0, (remaining + self.world_size - 1) // self.world_size)


def collate_raw(batch):
    return tuple(zip(*batch))


def move_training_batch(batch, device: torch.device) -> dict:
    moved = {
        "pixel_values": batch["pixel_values"].to(device, non_blocking=True),
        "mask_labels": [item.to(device) for item in batch["mask_labels"]],
        "class_labels": [item.to(device) for item in batch["class_labels"]],
    }
    pixel_mask = batch.get("pixel_mask")
    if pixel_mask is not None:
        moved["pixel_mask"] = pixel_mask.to(device, non_blocking=True)
    return moved


def autocast_bf16():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)


def finite_scalar(value: torch.Tensor) -> float:
    result = float(value.detach().float().cpu())
    if not math.isfinite(result):
        raise RuntimeError(f"Non-finite scalar encountered: {result}")
    return result


def reduce_scalar(value: float, device: torch.device, op: dist.ReduceOp) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=op)
    return float(tensor.item())


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def all_parameters_finite(model: nn.Module, device: torch.device) -> bool:
    local_ok = all(
        bool(torch.isfinite(parameter.detach()).all())
        for parameter in unwrap_model(model).parameters()
    )
    value = 1.0 if local_ok else 0.0
    return bool(reduce_scalar(value, device, dist.ReduceOp.MIN))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    max_grad_norm: float,
    rank: int,
) -> dict[str, float]:
    model.train()
    loss_sum = 0.0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    batch_count = 0

    for step, batch in enumerate(loader, start=1):
        moved = move_training_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_bf16():
            outputs = model(**moved)
            loss = outputs.loss
        if loss is None:
            raise RuntimeError("Mask2Former did not return supervised loss")
        loss_value = finite_scalar(loss)
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm,
            error_if_nonfinite=True,
        )
        grad_norm_value = finite_scalar(grad_norm)
        optimizer.step()

        loss_sum += loss_value
        grad_norm_sum += grad_norm_value
        grad_norm_max = max(grad_norm_max, grad_norm_value)
        batch_count += 1
        if rank == 0 and (step == 1 or step % 50 == 0 or step == len(loader)):
            print(
                f"  step={step}/{len(loader)} loss={loss_value:.4f} "
                f"grad_norm_preclip={grad_norm_value:.2f}",
                flush=True,
            )

    if batch_count == 0:
        raise RuntimeError("Training loader produced zero batches")
    if not all_parameters_finite(model, device):
        raise RuntimeError("Non-finite model parameter detected after training epoch")

    global_loss_sum = reduce_scalar(loss_sum, device, dist.ReduceOp.SUM)
    global_grad_sum = reduce_scalar(grad_norm_sum, device, dist.ReduceOp.SUM)
    global_batches = reduce_scalar(float(batch_count), device, dist.ReduceOp.SUM)
    global_grad_max = reduce_scalar(grad_norm_max, device, dist.ReduceOp.MAX)
    return {
        "train_loss": global_loss_sum / global_batches,
        "grad_norm_before_clip_mean": global_grad_sum / global_batches,
        "grad_norm_before_clip_max": global_grad_max,
        "train_batches_global": global_batches,
    }


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def resume_config_mismatches(previous: dict, current: dict) -> list[str]:
    mismatches = []
    for field in IMMUTABLE_RESUME_FIELDS:
        if previous.get(field) != current.get(field):
            mismatches.append(
                f"{field}: checkpoint={previous.get(field)!r}, current={current.get(field)!r}"
            )
    return mismatches


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    epoch: int,
    best_dice: float,
    config: dict,
    metrics: dict,
) -> None:
    atomic_torch_save(
        {
            "protocol": "B1.2_fold0_mask2former_training",
            "precision": "bf16",
            "grad_scaler_used": False,
            "epoch": epoch,
            "best_val_top1_mask_dice": best_dice,
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": config,
            "metrics": metrics,
            "git_sha": git_sha(),
        },
        path,
    )


def write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")


def repair_metrics_history(
    path: Path,
    *,
    completed_epoch: int,
    checkpoint_metrics: dict,
) -> None:
    """Repair the one safe interruption case: checkpoint saved just before metrics append."""
    rows = []
    if path.is_file():
        with path.open("r", encoding="utf-8") as file:
            rows = [json.loads(line) for line in file if line.strip()]
    epochs = [int(row.get("epoch", -1)) for row in rows]
    expected = list(range(1, completed_epoch + 1))
    if epochs == expected:
        return
    if epochs == expected[:-1] and int(checkpoint_metrics.get("epoch", -1)) == completed_epoch:
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(checkpoint_metrics, ensure_ascii=False) + "\n")
        return
    raise RuntimeError(
        "metrics.jsonl is inconsistent with the resume checkpoint: "
        f"logged_epochs={epochs}, checkpoint_epoch={completed_epoch}"
    )


def validate_numeric_metrics(metrics: dict) -> None:
    bad = [
        key
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not math.isfinite(float(value))
    ]
    if bad:
        raise RuntimeError(f"Non-finite epoch metrics: {bad}")


def main() -> int:
    args = parse_args()
    rank, world_size, local_rank, device = distributed_context()
    try:
        if args.fold != 0:
            raise ValueError("B1.2 protocol is frozen to TN3K fold0")
        if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
            raise ValueError("epochs/batch-size must be positive and workers non-negative")
        if args.expected_world_size != world_size:
            raise RuntimeError(
                f"Expected world_size={args.expected_world_size}, got {world_size}; "
                "launch B1.2 with torchrun --nproc_per_node=2"
            )

        seed_everything(args.seed, rank)
        torch.cuda.reset_peak_memory_stats(device)

        processor, raw_model, loading_info = load_tn3k_b1_offline(args.model_dir)
        mismatch_keys = {item[0] for item in loading_info.get("mismatched_keys", [])}
        if mismatch_keys != EXPECTED_MISMATCH_KEYS:
            raise RuntimeError(
                "Unexpected B1 reinitialized keys: "
                f"expected={sorted(EXPECTED_MISMATCH_KEYS)}, got={sorted(mismatch_keys)}"
            )
        model: nn.Module = raw_model.to(device)
        if world_size > 1:
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
            )

        train_transform = None if args.no_hflip else RandomHorizontalFlip(0.5)
        train_dataset = TN3KDataset(
            args.data_root,
            "train",
            fold=0,
            transforms=train_transform,
        )
        val_dataset = TN3KDataset(args.data_root, "val", fold=0)
        train_sampler = (
            DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=args.seed,
            )
            if world_size > 1
            else None
        )
        val_sampler = (
            DistributedEvalSampler(val_dataset, rank, world_size)
            if world_size > 1
            else None
        )

        train_generator = torch.Generator()
        loader_kwargs = {
            "num_workers": args.workers,
            "pin_memory": True,
            "persistent_workers": False,
        }
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            shuffle=train_sampler is None,
            collate_fn=TN3KMask2FormerCollator(processor),
            generator=train_generator,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            sampler=val_sampler,
            shuffle=False,
            collate_fn=collate_raw,
            **loader_kwargs,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=args.lr_milestones,
            gamma=args.lr_gamma,
        )

        config = {
            "protocol": "B1.2_fold0_mask2former_training",
            "split_policy": "fold0_train__fold0_val__official_test_unused",
            "precision": "bf16",
            "grad_scaler_used": False,
            "fold": 0,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "global_batch_size": args.batch_size * world_size,
            "workers": args.workers,
            "world_size": world_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "lr_milestones": list(args.lr_milestones),
            "lr_gamma": args.lr_gamma,
            "seed": args.seed,
            "hflip": not args.no_hflip,
            "model_dir": str(args.model_dir.expanduser().resolve()),
            "data_root": str(args.data_root.expanduser().resolve()),
            "output_dir": str(args.output_dir.expanduser().resolve()),
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "git_sha": git_sha(),
        }

        start_epoch = 1
        best_dice = -1.0
        if args.resume is not None:
            checkpoint = torch.load(
                args.resume.expanduser().resolve(), map_location="cpu", weights_only=False
            )
            mismatches = resume_config_mismatches(checkpoint["config"], config)
            if mismatches:
                raise RuntimeError("Resume configuration mismatch: " + "; ".join(mismatches))
            unwrap_model(model).load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = int(checkpoint["epoch"]) + 1
            best_dice = float(checkpoint["best_val_top1_mask_dice"])
            config["resumed_from"] = str(args.resume.expanduser().resolve())
            config["resume_checkpoint_epoch"] = start_epoch - 1
            if start_epoch > args.epochs:
                raise ValueError(
                    f"Checkpoint already completed epoch {start_epoch - 1}, "
                    f"but target epochs={args.epochs}"
                )
        elif (
            (args.output_dir / "metrics.jsonl").exists()
            or (args.output_dir / "last.pt").exists()
        ):
            raise FileExistsError(
                f"Existing B1 training artifacts in {args.output_dir}; "
                "use --resume last.pt or choose a new output directory"
            )

        if rank == 0:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            if args.resume is not None:
                repair_metrics_history(
                    args.output_dir / "metrics.jsonl",
                    completed_epoch=start_epoch - 1,
                    checkpoint_metrics=checkpoint["metrics"],
                )
            write_json(args.output_dir / "config.json", config)
            print(
                "B1.2: "
                f"train={len(train_dataset)} val={len(val_dataset)} "
                f"world_size={world_size} batch/GPU={args.batch_size} "
                f"global_batch={args.batch_size * world_size} precision=bf16 "
                f"epochs={start_epoch}..{args.epochs}",
                flush=True,
            )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        last_metrics: dict = {}
        for epoch in range(start_epoch, args.epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch - 1)
            seed_epoch(args.seed, rank, epoch)
            train_generator.manual_seed(args.seed + 10_007 * epoch + rank)
            lr_used = float(optimizer.param_groups[0]["lr"])

            if rank == 0:
                print(f"epoch={epoch}/{args.epochs} lr={lr_used:.8g}", flush=True)
            train_stats = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                max_grad_norm=args.max_grad_norm,
                rank=rank,
            )
            val_metrics = evaluate_mask2former_b1(
                unwrap_model(model),
                processor,
                val_loader,
                device,
            )
            current_dice = float(val_metrics["top1_mask_dice"])
            is_best = current_dice > best_dice
            if is_best:
                best_dice = current_dice

            scheduler.step()
            peak_mib_local = torch.cuda.max_memory_allocated(device) / (1024**2)
            peak_mib_max = reduce_scalar(peak_mib_local, device, dist.ReduceOp.MAX)
            last_metrics = {
                "epoch": epoch,
                "lr": lr_used,
                "next_lr": float(optimizer.param_groups[0]["lr"]),
                **train_stats,
                **val_metrics,
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
                "world_size": world_size,
                "batch_size_per_gpu": args.batch_size,
                "global_batch_size": args.batch_size * world_size,
                "precision": "bf16",
                "cuda_peak_memory_mib_max": peak_mib_max,
            }
            validate_numeric_metrics(last_metrics)

            if rank == 0:
                print(json.dumps(last_metrics, ensure_ascii=False, sort_keys=True), flush=True)
                if is_best:
                    save_checkpoint(
                        args.output_dir / "best.pt",
                        model,
                        optimizer,
                        scheduler,
                        epoch=epoch,
                        best_dice=best_dice,
                        config=config,
                        metrics=last_metrics,
                    )
                save_checkpoint(
                    args.output_dir / "last.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    best_dice=best_dice,
                    config=config,
                    metrics=last_metrics,
                )
                with (args.output_dir / "metrics.jsonl").open(
                    "a", encoding="utf-8"
                ) as file:
                    file.write(json.dumps(last_metrics, ensure_ascii=False) + "\n")
            if dist.is_available() and dist.is_initialized():
                dist.barrier()

        if rank == 0:
            summary = {
                "status": "ok",
                "protocol": "B1.2_fold0_mask2former_training",
                "split_policy": "fold0_train__fold0_val__official_test_unused",
                "precision": "bf16",
                "grad_scaler_used": False,
                "world_size": world_size,
                "batch_size_per_gpu": args.batch_size,
                "global_batch_size": args.batch_size * world_size,
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
                "completed_epoch": args.epochs,
                "best_val_top1_mask_dice": best_dice,
                "last_metrics": last_metrics,
                "last_checkpoint": str((args.output_dir / "last.pt").resolve()),
                "best_checkpoint": str((args.output_dir / "best.pt").resolve()),
                "git_sha": git_sha(),
            }
            write_json(args.output_dir / "run_summary.json", summary)
        return 0
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
