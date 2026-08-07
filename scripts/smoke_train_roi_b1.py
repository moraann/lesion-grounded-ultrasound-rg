"""One-sample BF16/FP32 B1 optimizer-step smoke test on TN3K fold0."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

import scipy
import torch
from torch.utils.data import DataLoader, Subset

from ultrasound_rg.data.mask2former_b1 import TN3KMask2FormerCollator
from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.models.roi.mask2former_b1 import (
    DEFAULT_B1_MODEL_DIR,
    decode_topk_queries,
    load_tn3k_b1_offline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_B1_MODEL_DIR))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True)


def nonfinite_gradient_names(model: torch.nn.Module) -> list[str]:
    names = []
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            names.append(name)
    return names


def nonfinite_parameter_names(model: torch.nn.Module) -> list[str]:
    return [
        name
        for name, parameter in model.named_parameters()
        if not bool(torch.isfinite(parameter.detach()).all())
    ]


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cuda":
        raise RuntimeError("B1.1b smoke currently targets the CUDA training path")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 requested but not supported by this CUDA device")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    processor, model, loading_info = load_tn3k_b1_offline(args.model_dir)
    model = model.to(device).train()
    dataset = TN3KDataset(args.data_root, "train", fold=0)
    loader = DataLoader(
        Subset(dataset, [0]),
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

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    probe_names = {
        "class_predictor.weight",
        "model.pixel_level_module.encoder.embeddings.patch_embeddings.projection.weight",
    }
    probe_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name in probe_names
    }
    if set(probe_before) != probe_names:
        missing = sorted(probe_names - set(probe_before))
        raise RuntimeError(f"Cannot find update-probe parameters: {missing}")

    with autocast_context(device, args.precision):
        outputs = model(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            mask_labels=mask_labels,
            class_labels=class_labels,
            output_hidden_states=True,
        )
        loss = outputs.loss

    if loss is None or not math.isfinite(float(loss.detach().float().cpu())):
        raise RuntimeError(f"Non-finite B1 training loss: {loss}")

    loss.backward()
    bad_gradients = nonfinite_gradient_names(model)
    if bad_gradients:
        raise RuntimeError(
            "Non-finite gradients before clipping; first names: "
            f"{bad_gradients[:20]}"
        )

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=args.max_grad_norm
    )
    grad_norm_value = float(grad_norm.detach().float().cpu())
    if not math.isfinite(grad_norm_value):
        raise RuntimeError(f"Non-finite gradient norm: {grad_norm_value}")

    optimizer.step()

    bad_parameters = nonfinite_parameter_names(model)
    if bad_parameters:
        raise RuntimeError(
            "Non-finite parameters after optimizer step; first names: "
            f"{bad_parameters[:20]}"
        )

    parameters = dict(model.named_parameters())
    probe_update_max_abs = {
        name: float((parameters[name].detach() - before).abs().max().float().cpu())
        for name, before in probe_before.items()
    }
    if any(delta <= 0.0 for delta in probe_update_max_abs.values()):
        raise RuntimeError(f"Optimizer failed to update a probe: {probe_update_max_abs}")

    class_logits = outputs.class_queries_logits.detach()
    mask_logits = outputs.masks_queries_logits.detach()
    query_tokens = outputs.transformer_decoder_last_hidden_state.detach()
    if class_logits.shape[-1] != 2:
        raise RuntimeError(
            "B1 TN3K head must output [thyroid_nodule, no-object]; "
            f"got {class_logits.shape[-1]} channels"
        )
    decoded = decode_topk_queries(
        class_logits.float(), mask_logits.float(), query_tokens.float(), top_k=args.top_k
    )

    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    mismatched = [item[0] for item in loading_info.get("mismatched_keys", [])]

    result = {
        "status": "ok",
        "protocol": "B1.1b_one_sample_one_optimizer_step",
        "precision": args.precision,
        "split": "tn3k_fold0_train",
        "sample_index": 0,
        "seed": args.seed,
        "torch": torch.__version__,
        "scipy": scipy.__version__,
        "device": str(device),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "pixel_values_shape": list(pixel_values.shape),
        "pixel_mask_shape": list(pixel_mask.shape) if pixel_mask is not None else None,
        "mask_label_shapes": [list(item.shape) for item in mask_labels],
        "class_labels": [item.tolist() for item in class_labels],
        "loss": float(loss.detach().float().cpu()),
        "all_gradients_finite_before_clip": True,
        "grad_norm_before_clip": grad_norm_value,
        "max_grad_norm": args.max_grad_norm,
        "all_parameters_finite_after_step": True,
        "probe_update_max_abs": probe_update_max_abs,
        "optimizer": "AdamW",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_scaler_used": False,
        "optimizer_step_performed": True,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "class_query_shape": list(class_logits.shape),
        "mask_logit_shape": list(mask_logits.shape),
        "query_token_shape": list(query_tokens.shape),
        "topk_query_ids": decoded["query_ids"][0].cpu().tolist(),
        "topk_token_shape": list(decoded["query_tokens"].shape),
        "reinitialized_mismatched_keys": mismatched,
        "cuda_peak_memory_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
