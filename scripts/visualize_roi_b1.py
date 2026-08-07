"""Render deterministic TN3K test examples for the frozen B1 checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw
from torchvision.ops import box_iou

from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.evaluation.roi import binary_mask_dice_iou
from ultrasound_rg.models.roi.mask2former_b1 import load_tn3k_b1_offline

DEFAULT_INDICES = [0, 68, 136, 204, 272, 340, 408, 476, 544, 613]
BOX_COLORS = ["#ff3b30", "#ff9500", "#007aff", "#af52de", "#5ac8fa"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--indices", type=int, nargs="+", default=DEFAULT_INDICES)
    return parser.parse_args()


def tensor_image_to_pil(image: torch.Tensor) -> Image.Image:
    array = (
        image.detach()
        .cpu()
        .permute(1, 2, 0)
        .clamp(0, 1)
        .mul(255)
        .byte()
        .numpy()
    )
    return Image.fromarray(array)


def overlay_mask(
    image: Image.Image,
    mask: torch.Tensor,
    color: tuple[int, int, int],
    alpha: int,
) -> Image.Image:
    mask_array = mask.detach().cpu().bool().numpy()
    alpha_array = np.where(mask_array, alpha, 0).astype(np.uint8)
    overlay = Image.new("RGBA", image.size, (*color, 0))
    overlay.putalpha(Image.fromarray(alpha_array))
    return Image.alpha_composite(image.convert("RGBA"), overlay)


def mask_to_box(mask: torch.Tensor) -> torch.Tensor | None:
    y, x = torch.where(mask.bool())
    if x.numel() == 0:
        return None
    return torch.stack((x.min(), y.min(), x.max() + 1, y.max() + 1)).float()


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: torch.Tensor,
    color: str,
    label: str,
) -> None:
    x1, y1, x2, y2 = [float(value) for value in box.detach().cpu()]
    draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
    draw.text((x1 + 3, max(0, y1 - 13)), label, fill=color)


def main() -> int:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be >= 1")

    device = torch.device(args.device)
    checkpoint = torch.load(
        args.checkpoint.expanduser().resolve(),
        map_location="cpu",
        weights_only=False,
    )
    processor, model, _ = load_tn3k_b1_offline(args.model_dir)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    dataset = TN3KDataset(args.data_root, "test")
    if len(dataset) != 614:
        raise RuntimeError(f"Expected official TN3K test size 614, got {len(dataset)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index in args.indices:
            if not 0 <= index < len(dataset):
                raise IndexError(f"Test index out of range: {index}")

            image, target = dataset[index]
            encoded = processor(
                images=[TF.to_pil_image(image)],
                return_tensors="pt",
            )
            pixel_values = encoded["pixel_values"].to(device)
            pixel_mask = encoded.get("pixel_mask")
            if pixel_mask is not None:
                pixel_mask = pixel_mask.to(device)
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)

            class_logits = outputs.class_queries_logits[0].float()
            mask_logits = outputs.masks_queries_logits[0].float()
            scores = class_logits.softmax(dim=-1)[:, 0]
            query_ids = torch.argsort(scores, descending=True)[: args.top_k]
            ranked_scores = scores[query_ids]
            mask_probs = F.interpolate(
                mask_logits[query_ids].unsqueeze(1),
                size=target["masks"][0].shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).sigmoid()[:, 0]
            masks = mask_probs >= 0.5
            boxes = [mask_to_box(mask) for mask in masks]

            canvas = tensor_image_to_pil(image)
            canvas = overlay_mask(canvas, target["masks"][0], (52, 199, 89), 70)
            if masks.shape[0] > 0:
                canvas = overlay_mask(canvas, masks[0], (255, 59, 48), 70)

            draw = ImageDraw.Draw(canvas)
            draw_box(draw, target["boxes"][0], "#34c759", "GT")
            for rank, (box, score) in enumerate(zip(boxes, ranked_scores), start=1):
                if box is not None:
                    color = BOX_COLORS[(rank - 1) % len(BOX_COLORS)]
                    draw_box(draw, box, color, f"P{rank} {score.item():.3f}")

            summary = "no Top-1 mask"
            if boxes and boxes[0] is not None:
                top1_box_iou = box_iou(
                    boxes[0].to(device).unsqueeze(0),
                    target["boxes"].to(device),
                )[0, 0].item()
                dice, mask_iou = binary_mask_dice_iou(
                    masks[0],
                    target["masks"][0].to(device),
                )
                summary = (
                    f"boxIoU={top1_box_iou:.3f} "
                    f"Dice={dice:.3f} maskIoU={mask_iou:.3f}"
                )
            draw.text((5, 5), summary, fill="white", stroke_width=2, stroke_fill="black")

            image_stem = dataset.samples[index][0].stem
            output_path = args.output_dir / f"{index:04d}_{image_stem}.png"
            canvas.convert("RGB").save(output_path, quality=95)
            print(output_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
