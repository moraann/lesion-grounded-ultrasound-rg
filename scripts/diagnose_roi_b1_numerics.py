"""Diagnose B1 Mask2Former forward/backward numerics without updating weights."""

from __future__ import annotations

import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from ultrasound_rg.data.mask2former_b1 import TN3KMask2FormerCollator
from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.models.roi.mask2former_b1 import (
    DEFAULT_B1_MODEL_DIR,
    load_tn3k_b1_offline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_B1_MODEL_DIR))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16-init-scale", type=float, default=65536.0)
    parser.add_argument("--detect-anomaly", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensor_stats(tensor: Tensor | None) -> dict[str, object] | None:
    if tensor is None:
        return None
    detached = tensor.detach()
    finite = torch.isfinite(detached)
    finite_values = detached[finite]
    return {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "all_finite": bool(finite.all().item()),
        "nan_count": int(torch.isnan(detached).sum().item()),
        "inf_count": int(torch.isinf(detached).sum().item()),
        "max_abs_finite": (
            float(finite_values.abs().max().float().cpu()) if finite_values.numel() else None
        ),
    }


def gradient_stats(model: torch.nn.Module) -> dict[str, object]:
    nonfinite: list[dict[str, object]] = []
    grad_tensors = 0
    max_abs = 0.0
    sum_squared_norms = 0.0

    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if grad is None:
            continue
        grad_tensors += 1
        detached = grad.detach()
        finite = torch.isfinite(detached)
        if not bool(finite.all().item()):
            nonfinite.append(
                {
                    "name": name,
                    "shape": list(detached.shape),
                    "dtype": str(detached.dtype),
                    "nan_count": int(torch.isnan(detached).sum().item()),
                    "inf_count": int(torch.isinf(detached).sum().item()),
                }
            )
            continue

        local_max = float(detached.abs().max().float().cpu()) if detached.numel() else 0.0
        max_abs = max(max_abs, local_max)
        local_norm = float(detached.float().norm(2).cpu())
        sum_squared_norms += local_norm * local_norm

    return {
        "gradient_tensor_count": grad_tensors,
        "all_gradients_finite": not nonfinite,
        "nonfinite_gradient_tensor_count": len(nonfinite),
        "first_nonfinite_gradients": nonfinite[:20],
        "global_grad_norm": math.sqrt(sum_squared_norms) if not nonfinite else None,
        "max_abs_finite_gradient": max_abs,
    }


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=True)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cuda":
        raise RuntimeError("This diagnostic is intended for the CUDA B1 training path")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 requested but torch.cuda.is_bf16_supported() is false")

    seed_everything(args.seed)
    processor, model, loading_info = load_tn3k_b1_offline(args.model_dir)
    model = model.to(device).train()

    dataset = TN3KDataset(args.data_root, "train", fold=0)
    if not 0 <= args.sample_index < len(dataset):
        raise IndexError(
            f"sample-index {args.sample_index} outside dataset of length {len(dataset)}"
        )
    loader = DataLoader(
        Subset(dataset, [args.sample_index]),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=TN3KMask2FormerCollator(processor),
    )
    batch = next(iter(loader))

    pixel_values = batch["pixel_values"].to(device)
    pixel_mask = batch.get("pixel_mask")
    if pixel_mask is not None:
        pixel_mask = pixel_mask.to(device)
    mask_labels = [item.to(device) for item in batch["mask_labels"]]
    class_labels = [item.to(device) for item in batch["class_labels"]]

    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    scaler = None
    scale_before = None
    if args.precision == "fp16":
        scaler = torch.amp.GradScaler(
            "cuda",
            init_scale=args.fp16_init_scale,
            enabled=True,
        )
        scale_before = float(scaler.get_scale())

    with autocast_context(device, args.precision):
        outputs = model(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            mask_labels=mask_labels,
            class_labels=class_labels,
            output_hidden_states=True,
        )
        loss = outputs.loss

    if loss is None:
        raise RuntimeError("Mask2Former returned loss=None")

    loss_is_finite = math.isfinite(float(loss.detach().float().cpu()))
    backward_error = None
    if loss_is_finite:
        try:
            anomaly_context = (
                torch.autograd.detect_anomaly(check_nan=True)
                if args.detect_anomaly
                else nullcontext()
            )
            with anomaly_context:
                if scaler is None:
                    loss.backward()
                else:
                    # A throwaway optimizer is used only because GradScaler.unscale_
                    # operates on optimizer-owned gradients. No optimizer step occurs.
                    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
        except RuntimeError as exc:
            backward_error = repr(exc)

    grads = gradient_stats(model)
    final_class = outputs.class_queries_logits
    final_masks = outputs.masks_queries_logits
    final_tokens = outputs.transformer_decoder_last_hidden_state
    mismatched = [item[0] for item in loading_info.get("mismatched_keys", [])]

    status = "ok"
    if not loss_is_finite:
        status = "nonfinite_loss"
    elif backward_error is not None:
        status = "backward_error"
    elif not grads["all_gradients_finite"]:
        status = "nonfinite_gradients"

    result = {
        "status": status,
        "protocol": "B1.1_numeric_backward_diagnostic_no_optimizer_step",
        "precision": args.precision,
        "sample_index": args.sample_index,
        "seed": args.seed,
        "torch": torch.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_capability": list(torch.cuda.get_device_capability(device)),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "pixel_values": tensor_stats(pixel_values),
        "mask_label_shapes": [list(item.shape) for item in mask_labels],
        "class_labels": [item.tolist() for item in class_labels],
        "loss": float(loss.detach().float().cpu()),
        "loss_is_finite": loss_is_finite,
        "class_queries_logits": tensor_stats(final_class),
        "masks_queries_logits": tensor_stats(final_masks),
        "query_tokens": tensor_stats(final_tokens),
        "gradients": grads,
        "backward_error": backward_error,
        "fp16_scale_before_backward": scale_before,
        "reinitialized_mismatched_keys": mismatched,
        "cuda_peak_memory_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        "optimizer_step_performed": False,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
