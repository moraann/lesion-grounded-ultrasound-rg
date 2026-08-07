"""Train the TN3K Mask R-CNN B0 baseline with optional multi-GPU DDP."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler

from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.data.transforms import RandomHorizontalFlip
from ultrasound_rg.evaluation.roi import evaluate_roi
from ultrasound_rg.models.roi.mask_rcnn import build_mask_rcnn_b0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2, help="Per GPU")
    parser.add_argument("--workers", type=int, default=4, help="Per GPU")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[12, 16])
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-hflip", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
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

    if not torch.cuda.is_available():
        raise RuntimeError("ROI B0 training requires a CUDA GPU")
    return rank, world_size, local_rank, torch.device("cuda", local_rank)


def seed_everything(seed: int, rank: int) -> None:
    effective_seed = seed + rank
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    torch.cuda.manual_seed_all(effective_seed)


def collate_fn(batch):
    return tuple(zip(*batch))


class DistributedEvalSampler(Sampler[int]):
    """Shard evaluation without padding or duplicating samples."""

    def __init__(self, dataset: Dataset, rank: int, world_size: int) -> None:
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self) -> int:
        return (len(self.dataset) - self.rank + self.world_size - 1) // self.world_size


def move_targets(targets, device: torch.device) -> list[dict[str, Tensor]]:
    return [
        {key: value.to(device, non_blocking=True) for key, value in target.items()}
        for target in targets
    ]


def reduce_sum(value: float, device: torch.device) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    amp_enabled: bool,
    rank: int,
    max_batches: int | None,
) -> float:
    model.train()
    loss_sum = 0.0
    batch_count = 0

    for step, (images, targets) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        images = [image.to(device, non_blocking=True) for image in images]
        targets = move_targets(targets, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss: {loss.item()}")

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_sum += loss.item()
        batch_count += 1
        if rank == 0 and (step + 1) % 50 == 0:
            print(f"  step={step + 1}/{len(loader)} loss={loss.item():.4f}")

    global_loss_sum = reduce_sum(loss_sum, device)
    global_batch_count = reduce_sum(float(batch_count), device)
    return global_loss_sum / max(global_batch_count, 1.0)


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_dice: float,
    config: dict,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_top1_mask_dice": best_dice,
            "config": config,
            "git_sha": git_sha(),
        },
        path,
    )


def main() -> int:
    args = parse_args()
    rank, world_size, local_rank, device = distributed_context()
    seed_everything(args.seed, rank)

    train_transform = None if args.no_hflip else RandomHorizontalFlip(0.5)
    train_dataset = TN3KDataset(
        args.data_root,
        "train",
        fold=args.fold,
        transforms=train_transform,
    )
    val_dataset = TN3KDataset(args.data_root, "val", fold=args.fold)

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

    loader_kwargs = {
        "num_workers": args.workers,
        "pin_memory": True,
        "collate_fn": collate_fn,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        sampler=val_sampler,
        shuffle=False,
        **loader_kwargs,
    )

    model = build_mask_rcnn_b0(
        min_size=args.min_size,
        max_size=args.max_size,
        pretrained=True,
    ).to(device)
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank])

    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=args.lr_milestones,
        gamma=args.lr_gamma,
    )
    amp_enabled = not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    config = vars(args).copy()
    config["data_root"] = str(args.data_root.resolve())
    config["output_dir"] = str(args.output_dir.resolve())
    config["world_size"] = world_size
    config["git_sha"] = git_sha()

    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "config.json").open("w", encoding="utf-8") as file:
            json.dump(config, file, indent=2, ensure_ascii=False)
        print(
            f"B0: train={len(train_dataset)} val={len(val_dataset)} "
            f"world_size={world_size} batch/GPU={args.batch_size} device={device}"
        )

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    best_dice = -1.0
    max_train_batches = args.max_train_batches or None
    max_eval_batches = args.max_eval_batches or None

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            amp_enabled=amp_enabled,
            rank=rank,
            max_batches=max_train_batches,
        )
        scheduler.step()

        metrics = evaluate_roi(
            unwrap_model(model),
            val_loader,
            device,
            max_batches=max_eval_batches,
        )
        metrics["train_loss"] = train_loss
        metrics["epoch"] = epoch + 1
        metrics["lr"] = optimizer.param_groups[0]["lr"]

        if rank == 0:
            print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))
            with (args.output_dir / "metrics.jsonl").open(
                "a", encoding="utf-8"
            ) as file:
                file.write(json.dumps(metrics, ensure_ascii=False) + "\n")

            current_dice = metrics["top1_mask_dice"]
            if current_dice > best_dice:
                best_dice = current_dice
                save_checkpoint(
                    args.output_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch + 1,
                    best_dice,
                    config,
                )

            save_checkpoint(
                args.output_dir / "last.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch + 1,
                best_dice,
                config,
            )

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
