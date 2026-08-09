"""B2.2 slot-query model over frozen B1 Top-K lesion candidates."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_VALUES
from ultrasound_rg.models.clinical.oracle_roi_b2 import ResidualFeatureAdapter, sinusoidal_position


class FrozenB1SlotQueryB2(nn.Module):
    """Learn a GT-free candidate selector and reuse the B2.1 downstream contract."""

    slot_order = tuple(VISUAL_SLOT_VALUES)

    def __init__(
        self,
        *,
        frames_per_cine: int = 16,
        d_model: int = 256,
        temporal_layers: int = 2,
        temporal_heads: int = 4,
        feedforward: int = 768,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.query_selector = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout)
        )
        self.roi_selector = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(), nn.Dropout(dropout)
        )
        self.score_selector = nn.Sequential(nn.Linear(1, 32), nn.GELU())
        self.selector_head = nn.Sequential(
            nn.Linear(288, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1)
        )
        self.adapter = ResidualFeatureAdapter(dropout=dropout)
        self.frame_projection = nn.Sequential(
            nn.Linear(512, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.register_buffer(
            "position", sinusoidal_position(frames_per_cine, d_model).unsqueeze(0), persistent=True
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=temporal_heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=temporal_layers)
        self.slot_queries = nn.Parameter(torch.empty(1, len(self.slot_order), d_model))
        nn.init.trunc_normal_(self.slot_queries, std=0.02)
        self.slot_attention = nn.MultiheadAttention(
            d_model, temporal_heads, dropout=dropout, batch_first=True
        )
        self.slot_norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleDict(
            {
                slot: nn.Sequential(
                    nn.Linear(d_model, 128),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(128, len(values)),
                )
                for slot, values in VISUAL_SLOT_VALUES.items()
            }
        )

    def parameter_counts(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        selector = sum(
            parameter.numel()
            for name, parameter in self.named_parameters()
            if "selector" in name
        )
        return {"total": total, "trainable": total, "selector": selector}

    def load_oracle_downstream(self, oracle_state: dict[str, Tensor]) -> dict[str, Any]:
        """Warm-start only modules shared exactly with the frozen B2.1 fold."""
        own = self.state_dict()
        selector_prefixes = (
            "query_selector.",
            "roi_selector.",
            "score_selector.",
            "selector_head.",
        )
        loaded = []
        missing = []
        for name, value in own.items():
            if name.startswith(selector_prefixes):
                continue
            source = oracle_state.get(name)
            if source is None or source.shape != value.shape:
                missing.append(name)
                continue
            value.copy_(source)
            loaded.append(name)
        if missing:
            raise RuntimeError(f"Oracle downstream warm-start mismatch: {missing}")
        return {"loaded_tensor_count": len(loaded), "selector_random_init": True}

    def _selector_logits(
        self,
        roi_features: Tensor,
        query_tokens: Tensor,
        scores: Tensor,
        candidate_valid: Tensor,
    ) -> Tensor:
        query = self.query_selector(query_tokens)
        roi = self.roi_selector(roi_features)
        score = self.score_selector(scores.unsqueeze(-1))
        logits = self.selector_head(torch.cat((query, roi, score), dim=-1)).squeeze(-1)
        return logits.masked_fill(~candidate_valid, -1e4)

    def forward(
        self,
        candidate_roi_features: Tensor,
        candidate_query_tokens: Tensor,
        candidate_scores: Tensor,
        candidate_valid: Tensor,
        frame_valid: Tensor,
        *,
        selection_mode: str = "learned",
        teacher_ious: Tensor | None = None,
    ) -> dict[str, Any]:
        if candidate_roi_features.ndim != 4 or candidate_roi_features.shape[-1] != 512:
            raise ValueError("candidate_roi_features must be [B,T,K,512]")
        if candidate_query_tokens.shape != (*candidate_roi_features.shape[:3], 256):
            raise ValueError("candidate_query_tokens must align as [B,T,K,256]")
        if candidate_scores.shape != candidate_roi_features.shape[:3]:
            raise ValueError("candidate_scores shape mismatch")
        if candidate_valid.shape != candidate_scores.shape:
            raise ValueError("candidate_valid shape mismatch")
        batch, time, candidates = candidate_scores.shape
        if frame_valid.shape != (batch, time):
            raise ValueError("frame_valid shape mismatch")
        if time > self.position.shape[1]:
            raise ValueError("Sequence exceeds configured frames_per_cine")
        if not bool(candidate_valid.any(dim=-1).all()):
            raise ValueError("Every frame must contain at least one valid candidate")

        selector_logits = self._selector_logits(
            candidate_roi_features, candidate_query_tokens, candidate_scores, candidate_valid
        )
        if selection_mode == "learned":
            weights = selector_logits.softmax(dim=-1)
        elif selection_mode == "top1":
            indices = candidate_scores.masked_fill(~candidate_valid, -1e4).argmax(dim=-1)
            weights = torch.nn.functional.one_hot(indices, candidates).to(candidate_scores.dtype)
        elif selection_mode == "teacher":
            if teacher_ious is None or teacher_ious.shape != candidate_scores.shape:
                raise ValueError("teacher mode requires aligned teacher_ious")
            indices = teacher_ious.masked_fill(~candidate_valid, -1.0).argmax(dim=-1)
            weights = torch.nn.functional.one_hot(indices, candidates).to(candidate_scores.dtype)
        else:
            raise ValueError(f"Unknown selection_mode: {selection_mode}")

        selected_roi = (weights.unsqueeze(-1) * candidate_roi_features).sum(dim=2)
        visual = self.adapter(selected_roi)
        tokens = self.frame_projection(visual) + self.position[:, :time].to(visual.dtype)
        tokens = self.temporal(tokens, src_key_padding_mask=~frame_valid)
        queries = self.slot_queries.expand(batch, -1, -1)
        selected, _ = self.slot_attention(
            queries, tokens, tokens, key_padding_mask=~frame_valid, need_weights=False
        )
        selected = self.slot_norm(selected + queries)
        slot_logits = {
            slot: self.heads[slot](selected[:, index])
            for index, slot in enumerate(self.slot_order)
        }
        return {
            "slot_logits": slot_logits,
            "selector_logits": selector_logits,
            "selector_weights": weights,
        }
