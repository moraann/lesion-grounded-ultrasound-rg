#!/usr/bin/env python3
"""Export frozen B1 Top-3 masks for the existing KMVE 50-case medical audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ultrasound_rg.models.roi.mask2former_b1 import decode_topk_queries, load_tn3k_b1_offline

B1_SHA256 = "ae38e954968181a8e772ad5e0e3f8bda414849be34ed882527c16b84731e6720"


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def box_for(mask: np.ndarray) -> list[int] | None:
    y, x = np.where(mask)
    if len(x) == 0:
        return None
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def main() -> None:
    config = args()
    if config.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite ROI export: {config.output_dir}")
    if digest(config.checkpoint) != B1_SHA256:
        raise RuntimeError("Frozen B1 checkpoint hash mismatch")
    source = json.loads(config.annotations.read_text(encoding="utf-8"))
    records = source["records"]
    if len(records) != 50 or any(r.get("source_split") != "train" for r in records):
        raise ValueError("Expected exactly 50 KMVE training-split records")
    paths = []
    for record in records:
        if len(record["images"]) != 2 or len(record["image_references"]) != 2:
            raise ValueError(f"Unexpected image count: {record['display_id']}")
        for image, ref in zip(record["images"], record["image_references"]):
            if Path(ref).name != ref or not image["relative_path"].endswith(
                f"/{image['image_id']}.jpeg"
            ):
                raise ValueError("Unsafe or ambiguous image mapping")
            path = config.image_root / ref
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append((record, image, path))

    device = torch.device(config.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this frozen-B1 export")
    processor, model, loading = load_tn3k_b1_offline(config.model_dir)
    allowed = {"class_predictor.bias", "class_predictor.weight", "criterion.empty_weight"}
    if {item[0] for item in loading.get("mismatched_keys", [])} != allowed:
        raise RuntimeError("Unexpected base-weight mismatch")
    checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("epoch") != 12:
        raise RuntimeError("Not the frozen epoch-12 B1 checkpoint")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval().requires_grad_(False)

    config.output_dir.mkdir(parents=True)
    output = {
        "protocol": "b2.review50.frozen-b1-roi.v1",
        "b1_checkpoint_sha256": B1_SHA256,
        "source_split": "train",
        "records": [],
    }
    for index in range(0, len(paths), 2):
        pair = paths[index : index + 2]
        pil = [Image.open(path).convert("RGB") for _, _, path in pair]
        processed = processor(images=pil, return_tensors="pt")
        pixels = processed["pixel_values"].to(device)
        pixel_mask = processed.get("pixel_mask")
        if pixel_mask is not None:
            pixel_mask = pixel_mask.to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(
                pixel_values=pixels, pixel_mask=pixel_mask, output_hidden_states=True
            )
        decoded = decode_topk_queries(
            result.class_queries_logits.float(),
            result.masks_queries_logits.float(),
            result.transformer_decoder_last_hidden_state.float(),
            top_k=3,
        )
        mask_height, mask_width = decoded["mask_probs"].shape[-2:]
        process_height, process_width = pixels.shape[-2:]
        for local, (record, image, path) in enumerate(pair):
            width, height = pil[local].size
            if pixel_mask is None:
                valid_height, valid_width = process_height, process_width
            else:
                valid_height = int(pixel_mask[local].any(dim=1).sum())
                valid_width = int(pixel_mask[local].any(dim=0).sum())
            vh = max(1, round(valid_height * mask_height / process_height))
            vw = max(1, round(valid_width * mask_width / process_width))
            probs = F.interpolate(
                decoded["mask_probs"][local, :, :vh, :vw][:, None],
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            candidate_rows = []
            for rank in range(3):
                mask = (probs[rank] >= 0.5).byte().cpu().numpy() * 255
                relative = (
                    f"cases/{record['display_id']}/roi/{image['image_id']}-b1-{rank + 1}.png"
                )
                destination = config.output_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask, mode="L").save(destination, optimize=True)
                candidate_rows.append(
                    {
                        "rank": rank + 1,
                        "query_id": int(decoded["query_ids"][local, rank]),
                        "score": float(decoded["scores"][local, rank]),
                        "box_xyxy": box_for(mask > 0),
                        "mask_path": relative,
                    }
                )
            output["records"].append(
                {
                    "report_id": record["report_id"],
                    "display_id": record["display_id"],
                    "image_id": image["image_id"],
                    "source_image_sha256": digest(path),
                    "width": width,
                    "height": height,
                    "candidates": candidate_rows,
                }
            )
        print(f"images={index + len(pair)}/{len(paths)}", flush=True)
    (config.output_dir / "roi_manifest.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"records": len(records), "images": len(output["records"])}))


if __name__ == "__main__":
    main()
