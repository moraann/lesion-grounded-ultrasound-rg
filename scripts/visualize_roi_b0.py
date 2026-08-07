"""Render deterministic TN3K test examples with GT and Top-K ROI predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_iou

from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.evaluation.roi import binary_mask_dice_iou
from ultrasound_rg.models.roi.mask_rcnn import build_mask_rcnn_b0

DEFAULT_INDICES = [0, 68, 136, 204, 272, 340, 408, 476, 544, 613]
BOX_COLORS = ["#ff3b30", "#ff9500", "#007aff", "#af52de", "#5ac8fa"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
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
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    train_config = checkpoint["config"]
    model = build_mask_rcnn_b0(
        pretrained=False,
        min_size=int(train_config.get("min_size", 512)),
        max_size=int(train_config.get("max_size", 1024)),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    dataset = TN3KDataset(args.data_root, "test")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index in args.indices:
            if not 0 <= index < len(dataset):
                raise IndexError(f"Test index out of range: {index}")

            image, target = dataset[index]
            output = model([image.to(device)])[0]
            lesion_indices = torch.where(output["labels"] == 1)[0]
            lesion_scores = output["scores"][lesion_indices]
            order = torch.argsort(lesion_scores, descending=True)
            lesion_indices = lesion_indices[order][: args.top_k]

            boxes = output["boxes"][lesion_indices]
            scores = output["scores"][lesion_indices]
            masks = output["masks"][lesion_indices, 0] >= 0.5

            canvas = tensor_image_to_pil(image)
            canvas = overlay_mask(canvas, target["masks"][0], (52, 199, 89), 70)
            if masks.shape[0] > 0:
                canvas = overlay_mask(canvas, masks[0], (255, 59, 48), 70)

            draw = ImageDraw.Draw(canvas)
            draw_box(draw, target["boxes"][0], "#34c759", "GT")
            for rank, (box, score) in enumerate(zip(boxes, scores), start=1):
                color = BOX_COLORS[(rank - 1) % len(BOX_COLORS)]
                draw_box(draw, box, color, f"P{rank} {score.item():.3f}")

            summary = "no prediction"
            if boxes.shape[0] > 0:
                top1_box_iou = box_iou(
                    boxes[0].unsqueeze(0),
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
