"""B1.1c BF16 overfit, checkpoint/resume, and fold-validation smoke protocol."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ultrasound_rg.data.mask2former_b1 import TN3KMask2FormerCollator
from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.evaluation.roi import evaluate_mask2former_b1
from ultrasound_rg.models.roi.mask2former_b1 import (
    DEFAULT_B1_MODEL_DIR,
    load_tn3k_b1_offline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_B1_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--subset-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--overfit-steps", type=int, default=20)
    parser.add_argument("--resume-steps", type=int, default=2)
    parser.add_argument("--val-max-batches", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def autocast_bf16(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True)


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


def finite_scalar(value: torch.Tensor) -> float:
    result = float(value.detach().float().cpu())
    if not math.isfinite(result):
        raise RuntimeError(f"Non-finite scalar encountered: {result}")
    return result


@torch.inference_mode()
def mean_supervised_loss(model, loader: DataLoader, device: torch.device) -> float:
    """Measure deterministic supervised loss over the fixed overfit subset."""
    model.eval()
    loss_sum = 0.0
    batch_count = 0
    for batch in loader:
        moved = move_training_batch(batch, device)
        with autocast_bf16(device):
            outputs = model(**moved)
        if outputs.loss is None:
            raise RuntimeError("Mask2Former did not return supervised loss")
        loss_sum += finite_scalar(outputs.loss)
        batch_count += 1
    if batch_count == 0:
        raise RuntimeError("Overfit loader produced zero batches")
    return loss_sum / batch_count


def train_steps(
    model,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    steps: int,
    max_grad_norm: float,
) -> tuple[list[float], list[float]]:
    """Run exactly ``steps`` BF16 AdamW updates with pre-clip finite checks."""
    model.train()
    iterator = iter(loader)
    losses: list[float] = []
    grad_norms: list[float] = []
    for _ in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        moved = move_training_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_bf16(device):
            outputs = model(**moved)
            loss = outputs.loss
        if loss is None:
            raise RuntimeError("Mask2Former did not return supervised loss")
        losses.append(finite_scalar(loss))
        loss.backward()

        bad_gradients = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
            and not bool(torch.isfinite(parameter.grad).all())
        ]
        if bad_gradients:
            raise RuntimeError(
                "Non-finite gradients before clipping; first names: "
                f"{bad_gradients[:20]}"
            )

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=max_grad_norm
        )
        grad_norms.append(finite_scalar(grad_norm))
        optimizer.step()

        bad_parameters = [
            name
            for name, parameter in model.named_parameters()
            if not bool(torch.isfinite(parameter.detach()).all())
        ]
        if bad_parameters:
            raise RuntimeError(
                "Non-finite parameters after AdamW step; first names: "
                f"{bad_parameters[:20]}"
            )
    return losses, grad_norms


def save_resume_checkpoint(
    path: Path,
    model,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    config: dict,
) -> None:
    torch.save(
        {
            "protocol": "B1.1c_resume_smoke",
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(next(model.parameters()).device),
            "config": config,
            "git_sha": git_sha(),
        },
        path,
    )


def model_states_match_exactly(model, expected_state: dict[str, torch.Tensor]) -> bool:
    actual_state = model.state_dict()
    if list(actual_state) != list(expected_state):
        return False
    return all(
        torch.equal(actual_state[name].detach().cpu(), expected.detach().cpu())
        for name, expected in expected_state.items()
    )


def optimizer_step_range(optimizer: torch.optim.Optimizer) -> tuple[int, int, int]:
    values = []
    for state in optimizer.state.values():
        step = state.get("step")
        if step is not None:
            values.append(int(step.item()) if torch.is_tensor(step) else int(step))
    if not values:
        return 0, 0, 0
    return len(values), min(values), max(values)


def collate_raw(batch):
    return tuple(zip(*batch))


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("B1.1c requires the CUDA BF16 training path")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("B1.1c requires CUDA BF16 support")
    if args.fold != 0:
        raise ValueError("B1.1c acceptance protocol is frozen to TN3K fold0")
    if args.subset_size < 1 or args.batch_size < 1:
        raise ValueError("subset-size and batch-size must be positive")
    if args.overfit_steps < 1 or args.resume_steps < 1:
        raise ValueError("overfit-steps and resume-steps must be positive")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats(device)

    processor, model, loading_info = load_tn3k_b1_offline(args.model_dir)
    model = model.to(device)
    train_dataset = TN3KDataset(args.data_root, "train", fold=0)
    if args.subset_size > len(train_dataset):
        raise ValueError(
            f"subset-size={args.subset_size} exceeds fold0 train size={len(train_dataset)}"
        )
    subset_indices = list(range(args.subset_size))
    overfit_loader = DataLoader(
        Subset(train_dataset, subset_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=TN3KMask2FormerCollator(processor),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    loss_before = mean_supervised_loss(model, overfit_loader, device)
    train_losses, grad_norms = train_steps(
        model,
        overfit_loader,
        optimizer,
        device,
        steps=args.overfit_steps,
        max_grad_norm=args.max_grad_norm,
    )
    loss_after = mean_supervised_loss(model, overfit_loader, device)
    loss_decreased = loss_after < loss_before

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "b1_1c_resume.pt"
    config = {
        "fold": 0,
        "precision": "bf16",
        "grad_scaler_used": False,
        "subset_indices": subset_indices,
        "batch_size": args.batch_size,
        "overfit_steps": args.overfit_steps,
        "resume_steps": args.resume_steps,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
        "model_dir": str(args.model_dir.resolve()),
        "data_root": str(args.data_root.resolve()),
    }
    save_resume_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        step=args.overfit_steps,
        config=config,
    )

    # Reinstantiate from the offline COCO checkpoint to prove resume is real.
    resume_processor, resumed_model, _ = load_tn3k_b1_offline(args.model_dir)
    resumed_model = resumed_model.to(device)
    resumed_optimizer = torch.optim.AdamW(
        resumed_model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    resumed_model.load_state_dict(checkpoint["model"], strict=True)
    checkpoint_model_exact_match = model_states_match_exactly(
        resumed_model, checkpoint["model"]
    )
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng_state"], device)
    optimizer_state_count, optimizer_step_min, optimizer_step_max = optimizer_step_range(
        resumed_optimizer
    )
    optimizer_state_restored = (
        optimizer_state_count > 0
        and optimizer_step_min == args.overfit_steps
        and optimizer_step_max == args.overfit_steps
    )

    resume_losses, resume_grad_norms = train_steps(
        resumed_model,
        overfit_loader,
        resumed_optimizer,
        device,
        steps=args.resume_steps,
        max_grad_norm=args.max_grad_norm,
    )
    _, resumed_step_min, resumed_step_max = optimizer_step_range(resumed_optimizer)
    expected_resumed_step = args.overfit_steps + args.resume_steps
    resume_advanced = (
        resumed_step_min == expected_resumed_step
        and resumed_step_max == expected_resumed_step
    )

    # Validation is fold0 only. This protocol never constructs TN3KDataset(..., "test").
    val_dataset = TN3KDataset(args.data_root, "val", fold=0)
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_raw,
    )
    val_max_batches = args.val_max_batches or None
    val_metrics = evaluate_mask2former_b1(
        resumed_model,
        resume_processor,
        val_loader,
        device,
        max_batches=val_max_batches,
    )
    evaluated_val_samples = (
        min(len(val_dataset), args.val_max_batches)
        if args.val_max_batches
        else len(val_dataset)
    )

    mismatch_keys = [item[0] for item in loading_info.get("mismatched_keys", [])]
    expected_mismatch_keys = {
        "class_predictor.bias",
        "class_predictor.weight",
        "criterion.empty_weight",
    }
    mismatch_keys_expected = set(mismatch_keys) == expected_mismatch_keys
    val_metrics_finite = all(math.isfinite(value) for value in val_metrics.values())
    accepted = all(
        (
            loss_decreased,
            checkpoint_model_exact_match,
            optimizer_state_restored,
            resume_advanced,
            mismatch_keys_expected,
            val_metrics_finite,
        )
    )
    result = {
        "status": "ok" if accepted else "failed",
        "protocol": "B1.1c_bf16_overfit_resume_fold0_val_smoke",
        "split_policy": "fold0_train_for_overfit__fold0_val_for_eval__official_test_unused",
        "precision": "bf16",
        "grad_scaler_used": False,
        "fold": 0,
        "train_samples": len(train_dataset),
        "overfit_subset_indices": subset_indices,
        "loss_before_overfit": loss_before,
        "loss_after_overfit": loss_after,
        "loss_decreased": loss_decreased,
        "train_step_losses": train_losses,
        "train_grad_norms_before_clip": grad_norms,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_step": int(checkpoint["step"]),
        "checkpoint_model_exact_match_after_reload": checkpoint_model_exact_match,
        "optimizer_state_parameter_count": optimizer_state_count,
        "optimizer_step_range_after_reload": [optimizer_step_min, optimizer_step_max],
        "optimizer_state_restored": optimizer_state_restored,
        "resume_step_losses": resume_losses,
        "resume_grad_norms_before_clip": resume_grad_norms,
        "optimizer_step_range_after_resume": [resumed_step_min, resumed_step_max],
        "resume_advanced_optimizer_step": resume_advanced,
        "val_samples_total": len(val_dataset),
        "val_samples_evaluated": evaluated_val_samples,
        "val_metrics": val_metrics,
        "val_metrics_all_finite": val_metrics_finite,
        "reinitialized_mismatched_keys": mismatch_keys,
        "reinitialized_mismatch_keys_expected": mismatch_keys_expected,
        "max_grad_norm": args.max_grad_norm,
        "cuda_peak_memory_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        "git_sha": git_sha(),
    }
    result_path = args.output_dir / "b1_1c_result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not accepted:
        raise RuntimeError(
            "B1.1c acceptance failed; inspect "
            f"{result_path} before proceeding to full fold0 training"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
