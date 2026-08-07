"""Offline Mask2Former B1 helpers and lesion-query interface."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

DEFAULT_B1_MODEL_DIR = Path(
    "/home/lianyu/models/huggingface/facebook-mask2former-swin-small-coco-instance"
)


def enable_huggingface_offline_mode() -> None:
    """Prevent accidental Hub access during B1 experiments."""
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"


def load_pretrained_b1_offline(model_dir: str | Path = DEFAULT_B1_MODEL_DIR):
    """Load the untouched COCO instance checkpoint strictly from local files."""
    enable_huggingface_offline_mode()
    model_path = Path(model_dir).expanduser().resolve()
    required = ("config.json", "preprocessor_config.json", "model.safetensors")
    missing = [name for name in required if not (model_path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete B1 checkpoint at {model_path}; missing: {', '.join(missing)}"
        )

    processor = AutoImageProcessor.from_pretrained(
        str(model_path), local_files_only=True
    )
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        str(model_path), local_files_only=True
    )
    return processor, model


def decode_topk_queries(
    class_logits: Tensor,
    mask_logits: Tensor,
    query_tokens: Tensor,
    top_k: int = 3,
) -> dict[str, Tensor]:
    """Keep Top-K foreground queries while preserving query/mask/token identity.

    Mask2Former reserves the last class-logit channel for the no-object class.
    Returned indices are the canonical query IDs used to index both masks and
    decoder tokens.
    """
    if class_logits.ndim != 3 or mask_logits.ndim != 4 or query_tokens.ndim != 3:
        raise ValueError("Expected class [B,Q,C+1], mask [B,Q,H,W], token [B,Q,D]")
    if not (
        class_logits.shape[:2]
        == mask_logits.shape[:2]
        == query_tokens.shape[:2]
    ):
        raise ValueError("Query dimension must align across logits, masks and tokens")
    if class_logits.shape[-1] < 2:
        raise ValueError("Class logits must contain foreground and no-object channels")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    foreground = class_logits.softmax(dim=-1)[..., :-1]
    scores, labels = foreground.max(dim=-1)
    k = min(top_k, scores.shape[1])
    top_scores, query_ids = scores.topk(k, dim=1)
    batch_ids = torch.arange(scores.shape[0], device=scores.device)[:, None]

    return {
        "query_ids": query_ids,
        "scores": top_scores,
        "labels": labels[batch_ids, query_ids],
        "mask_probs": mask_logits.sigmoid()[batch_ids, query_ids],
        "query_tokens": query_tokens[batch_ids, query_ids],
    }

