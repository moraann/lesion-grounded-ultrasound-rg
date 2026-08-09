#!/usr/bin/env python3
"""Cache frozen B1 Top-K query identity and predicted-ROI ResNet features for TUC."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ultrasound_rg.models.clinical.oracle_roi_b2 import build_resnet34_backbone
from ultrasound_rg.models.roi.mask2former_b1 import (
    DEFAULT_B1_MODEL_DIR,
    decode_topk_queries,
    load_tn3k_b1_offline,
)

B1_FROZEN_SHA256 = "ae38e954968181a8e772ad5e0e3f8bda414849be34ed882527c16b84731e6720"
PROTOCOL = "TUC_B2.2_frozen_B1_topk_feature_cache_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--b1-checkpoint", type=Path, required=True)
    parser.add_argument("--b1-model-dir", type=Path, default=DEFAULT_B1_MODEL_DIR)
    parser.add_argument("--backbone-weights", type=Path, required=True)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--output-audit", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--context-fraction", type=float, default=0.20)
    parser.add_argument("--max-rows", type=int)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def binary_metrics(predicted: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    intersection = float((predicted & target).sum())
    pred_sum = float(predicted.sum())
    target_sum = float(target.sum())
    union = pred_sum + target_sum - intersection
    dice = 2.0 * intersection / max(1.0, pred_sum + target_sum)
    iou = intersection / max(1.0, union)
    return dice, iou


def mask_box(mask: torch.Tensor) -> tuple[int, int, int, int] | None:
    y, x = torch.where(mask)
    if x.numel() == 0:
        return None
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def box_iou(
    first: tuple[int, int, int, int] | None,
    second: tuple[int, int, int, int] | None,
) -> float:
    if first is None or second is None:
        return 0.0
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / max(1, area_first + area_second - intersection)


def candidate_crop(
    image: np.ndarray,
    mask: torch.Tensor,
    *,
    crop_size: int,
    context_fraction: float,
) -> torch.Tensor:
    image_tensor = torch.from_numpy(np.asarray(image, dtype=np.uint8)).float() / 255.0
    height, width = image_tensor.shape
    box = mask_box(mask)
    if box is None:
        x1, y1, x2, y2 = 0, 0, width, height
    else:
        x1, y1, x2, y2 = box
        pad_x = max(1, round((x2 - x1) * context_fraction))
        pad_y = max(1, round((y2 - y1) * context_fraction))
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    image_crop = image_tensor[y1:y2, x1:x2][None, None]
    mask_crop = mask[y1:y2, x1:x2].float()[None, None]
    image_crop = F.interpolate(
        image_crop, size=(crop_size, crop_size), mode="bilinear", align_corners=False
    )[0]
    mask_crop = F.interpolate(mask_crop, size=(crop_size, crop_size), mode="nearest")[0]
    rgb = image_crop.repeat(3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return torch.cat(((rgb - mean) / std, mask_crop), dim=0)


def create_cache(
    path: Path,
    source: h5py.File,
    *,
    rows: int,
    top_k: int,
    attributes: dict[str, str | int | float | bool],
) -> h5py.File:
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = h5py.File(path, "w")
    for name, value in attributes.items():
        cache.attrs[name] = value
    cache.attrs["complete"] = False
    cache.attrs["completed_rows"] = 0
    cache.create_dataset("annot_id", data=source["annot_id"][:rows])
    cache.create_dataset("frame_num", data=source["frame_num"][:rows])
    cache.create_dataset(
        "candidate_query_ids", (rows, top_k), dtype="i2", chunks=True, compression="lzf"
    )
    cache.create_dataset(
        "candidate_scores", (rows, top_k), dtype="f2", chunks=True, compression="lzf"
    )
    cache.create_dataset(
        "candidate_query_tokens",
        (rows, top_k, 256),
        dtype="f2",
        chunks=(min(64, rows), top_k, 256),
        compression="lzf",
    )
    cache.create_dataset(
        "candidate_roi_features",
        (rows, top_k, 512),
        dtype="f2",
        chunks=(min(32, rows), top_k, 512),
        compression="lzf",
    )
    for name in ("candidate_ious", "candidate_dice", "candidate_box_iou"):
        cache.create_dataset(name, (rows, top_k), dtype="f2", chunks=True, compression="lzf")
    cache.create_dataset(
        "candidate_valid", (rows, top_k), dtype="?", chunks=True, compression="lzf"
    )
    return cache


def write_audit(cache: h5py.File, output: Path) -> dict:
    ious = cache["candidate_ious"][:].astype(np.float32)
    dice = cache["candidate_dice"][:].astype(np.float32)
    boxes = cache["candidate_box_iou"][:].astype(np.float32)
    top_k = ious.shape[1]
    metrics = {
        "frame_count": int(ious.shape[0]),
        "nodule_count": int(len(set(str(value) for value in cache["annot_id"][:]))),
        "top1_mask_dice": float(dice[:, 0].mean()),
        "top1_mask_iou": float(ious[:, 0].mean()),
        "top1_box_iou": float(boxes[:, 0].mean()),
        "recall_at_1_iou50": float((ious[:, :1].max(axis=1) >= 0.5).mean()),
        "recall_at_3_iou50": float((ious[:, : min(3, top_k)].max(axis=1) >= 0.5).mean()),
        "recall_at_5_iou50": float((ious[:, : min(5, top_k)].max(axis=1) >= 0.5).mean()),
        "mean_best_topk_iou": float(ious.max(axis=1).mean()),
        "empty_candidate_fraction": float((~cache["candidate_valid"][:]).mean()),
    }
    payload = {
        "status": "ok",
        "protocol": PROTOCOL,
        "cache": str(Path(cache.filename).resolve()),
        "complete": bool(cache.attrs["complete"]),
        "metrics": metrics,
        "cache_contract": {
            "b1_used_in_forward": True,
            "b1_frozen": True,
            "top_k": int(cache.attrs["top_k"]),
            "gt_mask_used_only_for_candidate_iou_teacher_and_roi_audit": True,
            "gt_mask_used_in_candidate_features": False,
            "absolute_geometry_used_by_b2_model": False,
        },
        "hashes": {
            "source_hdf5_sha256": str(cache.attrs["source_hdf5_sha256"]),
            "metadata_sha256": str(cache.attrs["metadata_sha256"]),
            "b1_checkpoint_sha256": str(cache.attrs["b1_checkpoint_sha256"]),
            "resnet34_weights_sha256": str(cache.attrs["resnet34_weights_sha256"]),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.top_k not in {3, 5}:
        raise ValueError("batch-size must be positive and top-k must be 3 or 5")
    if sha256(args.b1_checkpoint) != B1_FROZEN_SHA256:
        raise RuntimeError("B1 checkpoint hash is not the frozen epoch-12 model")
    hashes = {
        "source_hdf5_sha256": sha256(args.hdf5),
        "metadata_sha256": sha256(args.metadata),
        "b1_checkpoint_sha256": B1_FROZEN_SHA256,
        "resnet34_weights_sha256": sha256(args.backbone_weights),
    }
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Frozen-B1 cache generation requires CUDA")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Frozen-B1 cache generation requires BF16 support")

    with h5py.File(args.hdf5, "r") as source:
        source_rows = len(source["image"])
        rows = min(source_rows, args.max_rows) if args.max_rows else source_rows
        attributes: dict[str, str | int | float | bool] = {
            "protocol": PROTOCOL,
            "top_k": args.top_k,
            "rows": rows,
            "source_total_rows": source_rows,
            "crop_size": args.crop_size,
            "context_fraction": args.context_fraction,
            **hashes,
        }
        if args.output_cache.exists():
            cache = h5py.File(args.output_cache, "r+")
            for name, value in attributes.items():
                if str(cache.attrs.get(name)) != str(value):
                    cache.close()
                    raise RuntimeError(f"Existing cache contract mismatch for {name}")
            start = int(cache.attrs["completed_rows"])
            if bool(cache.attrs["complete"]):
                payload = write_audit(cache, args.output_audit)
                cache.close()
                print(json.dumps(payload, indent=2))
                return
        else:
            cache = create_cache(
                args.output_cache,
                source,
                rows=rows,
                top_k=args.top_k,
                attributes=attributes,
            )
            start = 0

        processor, b1, loading_info = load_tn3k_b1_offline(args.b1_model_dir)
        allowed = {
            "class_predictor.bias",
            "class_predictor.weight",
            "criterion.empty_weight",
        }
        mismatched = {item[0] for item in loading_info.get("mismatched_keys", [])}
        if mismatched != allowed:
            raise RuntimeError(f"Unexpected B1 initialization mismatch: {sorted(mismatched)}")
        checkpoint = torch.load(args.b1_checkpoint, map_location="cpu", weights_only=False)
        if checkpoint.get("protocol") != "B1.2_fold0_mask2former_training":
            raise RuntimeError("Unexpected frozen B1 checkpoint protocol")
        b1.load_state_dict(checkpoint["model"], strict=True)
        b1.requires_grad_(False).to(device).eval()
        backbone = build_resnet34_backbone(args.backbone_weights).to(device).eval()

        for batch_start in range(start, rows, args.batch_size):
            batch_end = min(rows, batch_start + args.batch_size)
            images_np = [
                np.asarray(source["image"][index], dtype=np.uint8)
                for index in range(batch_start, batch_end)
            ]
            masks_np = [
                np.asarray(source["mask"][index]) > 0
                for index in range(batch_start, batch_end)
            ]
            pil_images = [Image.fromarray(image).convert("RGB") for image in images_np]
            processed = processor(images=pil_images, return_tensors="pt")
            pixel_values = processed["pixel_values"].to(device)
            pixel_mask = processed.get("pixel_mask")
            if pixel_mask is not None:
                pixel_mask = pixel_mask.to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = b1(
                    pixel_values=pixel_values,
                    pixel_mask=pixel_mask,
                    output_hidden_states=True,
                )
            decoded = decode_topk_queries(
                outputs.class_queries_logits.float(),
                outputs.masks_queries_logits.float(),
                outputs.transformer_decoder_last_hidden_state.float(),
                top_k=args.top_k,
            )
            if decoded["query_tokens"].shape[-1] != 256:
                raise RuntimeError("Frozen B1 query token dimension is not 256")

            all_crops = []
            batch_iou = []
            batch_dice = []
            batch_box = []
            batch_valid = []
            mask_height, mask_width = decoded["mask_probs"].shape[-2:]
            process_height, process_width = pixel_values.shape[-2:]
            for local, (image, target_np) in enumerate(zip(images_np, masks_np)):
                height, width = image.shape
                if pixel_mask is None:
                    valid_h, valid_w = process_height, process_width
                else:
                    valid_h = int(pixel_mask[local].any(dim=1).sum())
                    valid_w = int(pixel_mask[local].any(dim=0).sum())
                valid_mask_h = max(1, round(valid_h * mask_height / process_height))
                valid_mask_w = max(1, round(valid_w * mask_width / process_width))
                probabilities = decoded["mask_probs"][local, :, :valid_mask_h, :valid_mask_w]
                probabilities = F.interpolate(
                    probabilities[:, None],
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                predicted_masks = probabilities >= 0.5
                target = torch.from_numpy(target_np).to(device)
                target_box = mask_box(target)
                local_iou = []
                local_dice = []
                local_box = []
                local_valid = []
                for candidate in range(args.top_k):
                    predicted = predicted_masks[candidate]
                    dice, iou = binary_metrics(predicted, target)
                    valid = bool(predicted.any())
                    local_dice.append(dice)
                    local_iou.append(iou)
                    local_box.append(box_iou(mask_box(predicted), target_box))
                    local_valid.append(valid)
                    all_crops.append(
                        candidate_crop(
                            image,
                            predicted.cpu(),
                            crop_size=args.crop_size,
                            context_fraction=args.context_fraction,
                        )
                    )
                if not any(local_valid):
                    local_valid[0] = True
                batch_iou.append(local_iou)
                batch_dice.append(local_dice)
                batch_box.append(local_box)
                batch_valid.append(local_valid)

            crops = torch.stack(all_crops).to(device)
            feature_parts = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for crop_start in range(0, len(crops), max(1, args.batch_size * args.top_k)):
                    feature_parts.append(
                        backbone(crops[crop_start : crop_start + args.batch_size * args.top_k])
                    )
            features = torch.cat(feature_parts).reshape(batch_end - batch_start, args.top_k, 512)
            selection = slice(batch_start, batch_end)
            cache["candidate_query_ids"][selection] = (
                decoded["query_ids"].cpu().numpy().astype(np.int16)
            )
            cache["candidate_scores"][selection] = (
                decoded["scores"].cpu().numpy().astype(np.float16)
            )
            cache["candidate_query_tokens"][selection] = (
                decoded["query_tokens"].cpu().numpy().astype(np.float16)
            )
            cache["candidate_roi_features"][selection] = (
                features.float().cpu().numpy().astype(np.float16)
            )
            cache["candidate_ious"][selection] = np.asarray(batch_iou, dtype=np.float16)
            cache["candidate_dice"][selection] = np.asarray(batch_dice, dtype=np.float16)
            cache["candidate_box_iou"][selection] = np.asarray(batch_box, dtype=np.float16)
            cache["candidate_valid"][selection] = np.asarray(batch_valid, dtype=np.bool_)
            cache.attrs["completed_rows"] = batch_end
            if batch_end % 200 == 0 or batch_end == rows:
                cache.flush()
                print(f"cache_rows={batch_end}/{rows}", flush=True)

        cache.attrs["complete"] = True
        cache.flush()
        payload = write_audit(cache, args.output_audit)
        cache.close()
    if not math.isfinite(float(payload["metrics"]["mean_best_topk_iou"])):
        raise RuntimeError("Non-finite frozen-B1 ROI audit")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
