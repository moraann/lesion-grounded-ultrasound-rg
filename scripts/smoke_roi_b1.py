"""Single-GPU offline B1 interface smoke test on one TN3K image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
import transformers

from ultrasound_rg.data.tn3k import TN3KDataset
from ultrasound_rg.models.roi.mask2former_b1 import (
    DEFAULT_B1_MODEL_DIR,
    decode_topk_queries,
    load_pretrained_b1_offline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_B1_MODEL_DIR))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    processor, model = load_pretrained_b1_offline(args.model_dir)
    model = model.to(device).eval()

    dataset = TN3KDataset(args.data_root, "val", fold=0)
    image, _ = dataset[0]
    pil_image = TF.to_pil_image(image)
    inputs = processor(images=pil_image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    with torch.inference_mode():
        outputs = model(pixel_values=pixel_values, output_hidden_states=True)

    class_logits = outputs.class_queries_logits
    mask_logits = outputs.masks_queries_logits
    query_tokens = outputs.transformer_decoder_last_hidden_state
    decoded = decode_topk_queries(
        class_logits, mask_logits, query_tokens, top_k=args.top_k
    )

    total_params = sum(parameter.numel() for parameter in model.parameters())
    result = {
        "status": "ok",
        "offline_model_dir": str(Path(args.model_dir).expanduser().resolve()),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "total_parameters": total_params,
        "num_queries": int(class_logits.shape[1]),
        "num_class_channels_including_null": int(class_logits.shape[2]),
        "query_token_dim": int(query_tokens.shape[-1]),
        "mask_logit_shape": list(mask_logits.shape),
        "topk_query_ids": decoded["query_ids"][0].tolist(),
        "topk_scores": decoded["scores"][0].tolist(),
        "topk_token_shape": list(decoded["query_tokens"].shape),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

