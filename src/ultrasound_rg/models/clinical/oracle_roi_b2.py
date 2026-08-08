"""Mask-guided slot-query cine model for five TUC visual descriptors."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torchvision.models import resnet34

from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_VALUES


def _unwrap_state_dict(payload: object) -> dict[str, Tensor]:
    if not isinstance(payload, dict):
        raise ValueError("Backbone checkpoint must contain a state dictionary")
    for key in ("state_dict", "model", "model_state_dict"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            payload = nested
            break
    result = {}
    for key, value in payload.items():
        if not isinstance(value, Tensor):
            continue
        clean = str(key)
        for prefix in ("module.", "backbone."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        result[clean] = value
    return result


def build_resnet34_backbone(weights_path: str | Path) -> nn.Module:
    """Load explicit local ImageNet weights; never trigger implicit network I/O."""
    path = Path(weights_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ResNet-34 weights not found: {path}")
    backbone = resnet34(weights=None)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = backbone.load_state_dict(_unwrap_state_dict(payload), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"ResNet-34 mismatch: missing={missing}, unexpected={unexpected}")
    old = backbone.conv1
    replacement = nn.Conv2d(
        4,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=False,
    )
    with torch.no_grad():
        replacement.weight[:, :3].copy_(old.weight)
        replacement.weight[:, 3:4].copy_(old.weight.mean(dim=1, keepdim=True))
    backbone.conv1 = replacement
    backbone.fc = nn.Identity()
    backbone.requires_grad_(False)
    backbone.eval()
    return backbone


def sinusoidal_position(length: int, width: int) -> Tensor:
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    divisor = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
    encoding = torch.zeros(length, width)
    encoding[:, 0::2] = torch.sin(position * divisor)
    encoding[:, 1::2] = torch.cos(position * divisor)
    return encoding


class ResidualFeatureAdapter(nn.Module):
    """Small trainable ultrasound-domain adapter over frozen ImageNet features."""

    def __init__(self, width: int = 512, bottleneck: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.down = nn.Linear(width, bottleneck)
        self.up = nn.Linear(bottleneck, width)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, value: Tensor) -> Tensor:
        residual = self.up(self.dropout(torch.nn.functional.gelu(self.down(self.norm(value)))))
        return value + torch.sigmoid(self.gate) * residual


class OracleROIB2(nn.Module):
    """Frozen ResNet-34 + compact temporal encoder + descriptor-specific queries.

    Total scale remains engineering-sized (~23M parameters), while the trainable
    budget is kept near 2M because the independent sample size is 192 nodules.
    Absolute ROI coordinates and released clinical fields are not accepted.
    """

    slot_order = tuple(VISUAL_SLOT_VALUES)

    def __init__(
        self,
        *,
        backbone_weights: str | Path,
        frames_per_cine: int = 16,
        d_model: int = 256,
        temporal_layers: int = 2,
        temporal_heads: int = 4,
        feedforward: int = 768,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.backbone = build_resnet34_backbone(backbone_weights)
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

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def parameter_counts(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        backbone = sum(parameter.numel() for parameter in self.backbone.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "frozen_backbone": backbone,
            "trainable_fraction_ppm": round(1_000_000 * trainable / total),
        }

    def _encode_frames(self, frames: Tensor) -> Tensor:
        with torch.no_grad():
            features = self.backbone(frames)
        return self.adapter(features)

    def forward(self, frames: Tensor, frame_valid: Tensor) -> dict[str, Tensor]:
        if frames.ndim != 5 or frames.shape[2] != 4:
            raise ValueError("frames must have shape [B,T,4,H,W]")
        batch, time = frames.shape[:2]
        if frame_valid.shape != (batch, time):
            raise ValueError("frame_valid shape does not match frames")
        if time > self.position.shape[1]:
            raise ValueError("Input sequence exceeds configured frames_per_cine")
        flat = frames.reshape(batch * time, *frames.shape[2:])
        visual = self._encode_frames(flat).reshape(batch, time, -1)
        tokens = self.frame_projection(visual) + self.position[:, :time].to(visual.dtype)
        tokens = self.temporal(tokens, src_key_padding_mask=~frame_valid)
        queries = self.slot_queries.expand(batch, -1, -1)
        selected, _ = self.slot_attention(
            queries, tokens, tokens, key_padding_mask=~frame_valid, need_weights=False
        )
        selected = self.slot_norm(selected + queries)
        return {
            slot: self.heads[slot](selected[:, index])
            for index, slot in enumerate(self.slot_order)
        }
