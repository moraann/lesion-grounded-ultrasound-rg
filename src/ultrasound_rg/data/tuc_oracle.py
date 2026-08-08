"""Leakage-safe Oracle-ROI cine data adapter for TUC B2.1 v3."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset

from ultrasound_rg.data.tuc import build_cine_index, canonical_annot_id, read_metadata_csv

VISUAL_SLOT_VALUES: dict[str, tuple[int, ...]] = {
    "composition": (0, 1, 2),
    "echogenicity": (0, 1, 2, 3),
    "shape": (0, 3),
    "margin": (0, 2, 3),
    "echogenic_foci": (0, 1, 2, 3, 4),
}

VISUAL_SLOT_COLUMNS = {
    "composition": "ti_rads_composition",
    "echogenicity": "ti_rads_echogenicity",
    "shape": "ti_rads_shape",
    "margin": "ti_rads_margin",
    "echogenic_foci": "ti_rads_echogenicfoci",
}

EXCLUDED_MODEL_FIELDS = {
    "age",
    "sex",
    "location",
    "size_x",
    "size_y",
    "size_z",
    "ti_rads_level",
    "histopath_diagnosis",
}

Split = Literal["train", "val", "all"]
SamplingMode = Literal["train_jitter", "eval"]


def encode_slot(slot: str, point_value: int) -> int:
    values = VISUAL_SLOT_VALUES[slot]
    try:
        return values.index(point_value)
    except ValueError as exc:
        raise ValueError(f"Unsupported {slot} point value: {point_value}") from exc


def decode_slot(slot: str, class_index: int) -> int:
    values = VISUAL_SLOT_VALUES[slot]
    if not 0 <= class_index < len(values):
        raise ValueError(f"Invalid {slot} class index: {class_index}")
    return values[class_index]


def _integer(row: dict[str, str], column: str) -> int:
    raw = row.get(column, "")
    if raw == "":
        raise ValueError(f"Missing required TUC value: {column}")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Non-numeric TUC value for {column}: {raw!r}") from exc
    if not value.is_integer():
        raise ValueError(f"Expected integer-coded {column}, got {raw!r}")
    return int(value)


def visual_targets_from_row(row: dict[str, str]) -> dict[str, int]:
    """Return only the five visual targets; prohibited shortcut fields stay out."""
    return {
        slot: encode_slot(slot, _integer(row, column))
        for slot, column in VISUAL_SLOT_COLUMNS.items()
    }


def _stable_seed(base_seed: int, epoch: int, annot_id: str, salt: str) -> int:
    text = f"{base_seed}:{epoch}:{annot_id}:{salt}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def stratified_temporal_positions(
    frame_count: int,
    sample_count: int,
    *,
    mode: SamplingMode,
    seed: int = 0,
    eval_view: int = 1,
) -> tuple[list[int], list[bool]]:
    """Take one ordered frame per temporal stratum.

    Training draws a deterministic epoch-specific random position from each
    stratum. Evaluation uses one of three deterministic positions (20/50/80%).
    Short cine clips expose every real frame and mask repeated padding.
    """
    if frame_count < 1 or sample_count < 1:
        raise ValueError("frame_count and sample_count must be positive")
    if mode not in {"train_jitter", "eval"}:
        raise ValueError(f"Unsupported sampling mode: {mode}")
    if eval_view not in {0, 1, 2}:
        raise ValueError("eval_view must be 0, 1, or 2")
    if frame_count < sample_count:
        positions = list(range(frame_count)) + [frame_count - 1] * (sample_count - frame_count)
        valid = [True] * frame_count + [False] * (sample_count - frame_count)
        return positions, valid

    edges = np.linspace(0, frame_count, sample_count + 1)
    rng = random.Random(seed)
    fractions = (0.2, 0.5, 0.8)
    positions: list[int] = []
    for index in range(sample_count):
        low = int(np.floor(edges[index]))
        high = int(np.floor(edges[index + 1])) - 1
        high = max(low, min(frame_count - 1, high))
        if mode == "train_jitter":
            position = rng.randint(low, high)
        else:
            fraction = fractions[eval_view]
            position = low + int(round((high - low) * fraction))
        positions.append(position)
    if positions != sorted(positions) or len(set(positions)) != sample_count:
        raise RuntimeError("Stratified temporal sampler violated order/uniqueness")
    return positions, [True] * sample_count


def _balance_tokens(row: dict[str, str]) -> tuple[str, ...]:
    tokens = [
        f"{slot}={_integer(row, column)}"
        for slot, column in VISUAL_SLOT_COLUMNS.items()
    ]
    # Outcome is used only to balance folds; it is never returned as model input/target.
    tokens.append(f"histopath={_integer(row, 'histopath_diagnosis')}")
    return tuple(tokens)


def make_balanced_fold_assignments(
    rows: Sequence[dict[str, str]], *, n_splits: int = 5, seed: int = 42
) -> dict[str, int]:
    """Deterministically balance marginal slot/outcome counts across folds."""
    if n_splits < 2 or len(rows) < n_splits:
        raise ValueError("Invalid number of folds")
    ids = [canonical_annot_id(row["annot_id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate annot_id values in metadata")
    tokens_by_id = {annot_id: _balance_tokens(row) for annot_id, row in zip(ids, rows)}
    totals = Counter(token for tokens in tokens_by_id.values() for token in tokens)
    rng = random.Random(seed)
    jitter = {annot_id: rng.random() for annot_id in ids}
    ordered = sorted(
        ids,
        key=lambda annot_id: (
            -sum(1.0 / totals[token] for token in tokens_by_id[annot_id]),
            jitter[annot_id],
            int(annot_id) if annot_id.isdigit() else annot_id,
        ),
    )
    base, remainder = divmod(len(rows), n_splits)
    fold_order = list(range(n_splits))
    rng.shuffle(fold_order)
    capacities = {fold: base + (index < remainder) for index, fold in enumerate(fold_order)}
    sizes = Counter()
    counts = {fold: Counter() for fold in range(n_splits)}
    assignments: dict[str, int] = {}
    for annot_id in ordered:
        tokens = tokens_by_id[annot_id]
        candidates = [fold for fold in range(n_splits) if sizes[fold] < capacities[fold]]
        fold = min(
            candidates,
            key=lambda candidate: (
                sum(
                    ((counts[candidate][token] + 1) / (totals[token] / n_splits + 0.5)) ** 2
                    for token in tokens
                ),
                (sizes[candidate] + 1) / capacities[candidate],
                candidate,
            ),
        )
        assignments[annot_id] = fold
        sizes[fold] += 1
        counts[fold].update(tokens)
    return assignments


def write_fold_manifest(
    metadata_path: str | Path,
    output_path: str | Path,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    _, rows = read_metadata_csv(metadata_path)
    assignments = make_balanced_fold_assignments(rows, n_splits=n_splits, seed=seed)
    payload: dict[str, Any] = {
        "protocol": "tuc_b2_1_nodule_level_balanced_five_fold_v1",
        "seed": seed,
        "n_splits": n_splits,
        "patient_grouped": False,
        "limitation": "Public metadata has no patient identifier; patient leakage cannot be excluded.",
        "balance_only_not_model_input": ["histopath_diagnosis"],
        "assignments": assignments,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _oracle_crop(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    crop_size: int,
    context_fraction: float,
    brightness: float,
    contrast: float,
    gamma: float,
) -> Tensor:
    image_tensor = torch.from_numpy(np.asarray(image, dtype=np.uint8)).float() / 255.0
    mask_tensor = torch.from_numpy((np.asarray(mask) > 0).astype(np.uint8)).bool()
    if image_tensor.ndim != 2 or mask_tensor.ndim != 2:
        raise ValueError("TUC image and mask must both be two-dimensional")
    if image_tensor.shape != mask_tensor.shape:
        raise ValueError("TUC image/mask spatial mismatch")
    y, x = torch.where(mask_tensor)
    if x.numel() == 0:
        raise ValueError("Cannot construct Oracle ROI from an empty mask")
    height, width = image_tensor.shape
    x1, x2 = int(x.min()), int(x.max()) + 1
    y1, y2 = int(y.min()), int(y.max()) + 1
    pad_x = max(1, round((x2 - x1) * context_fraction))
    pad_y = max(1, round((y2 - y1) * context_fraction))
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    image_crop = image_tensor[cy1:cy2, cx1:cx2][None, None]
    mask_crop = mask_tensor[cy1:cy2, cx1:cx2].float()[None, None]
    image_crop = F.interpolate(
        image_crop, size=(crop_size, crop_size), mode="bilinear", align_corners=False
    )[0]
    mask_crop = F.interpolate(mask_crop, size=(crop_size, crop_size), mode="nearest")[0]
    mean_intensity = image_crop.mean()
    image_crop = (image_crop - mean_intensity) * contrast + mean_intensity
    image_crop = (image_crop * brightness).clamp(0.0, 1.0).pow(gamma)
    rgb = image_crop.repeat(3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return torch.cat(((rgb - mean) / std, mask_crop), dim=0)


class TUCOracleROIDataset(Dataset[dict[str, Any]]):
    """One fixed-length, epoch-varying Oracle-ROI sequence per nodule."""

    def __init__(
        self,
        hdf5_path: str | Path,
        metadata_path: str | Path,
        fold_manifest_path: str | Path,
        *,
        split: Split,
        fold: int = 0,
        frames_per_cine: int = 16,
        crop_size: int = 224,
        context_fraction: float = 0.20,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.hdf5_path = Path(hdf5_path).expanduser().resolve()
        self.metadata_path = Path(metadata_path).expanduser().resolve()
        self.fold_manifest_path = Path(fold_manifest_path).expanduser().resolve()
        self.split = split
        self.fold = fold
        self.frames_per_cine = frames_per_cine
        self.crop_size = crop_size
        self.context_fraction = context_fraction
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.eval_view = 1
        self._h5: h5py.File | None = None
        if split not in {"train", "val", "all"}:
            raise ValueError(f"Unsupported TUC split: {split}")
        if frames_per_cine < 1 or crop_size < 16 or context_fraction < 0:
            raise ValueError("Invalid Oracle ROI sampling configuration")
        if not self.hdf5_path.is_file() or not self.metadata_path.is_file():
            raise FileNotFoundError("TUC HDF5 or metadata CSV is missing")
        _, rows = read_metadata_csv(self.metadata_path)
        metadata_by_id = {canonical_annot_id(row["annot_id"]): row for row in rows}
        if len(metadata_by_id) != len(rows):
            raise ValueError("Metadata annot_id is not unique")
        manifest = json.loads(self.fold_manifest_path.read_text(encoding="utf-8"))
        assignments = {str(key): int(value) for key, value in manifest["assignments"].items()}
        if int(manifest["n_splits"]) <= fold or fold < 0:
            raise ValueError(f"Invalid fold={fold}")
        with h5py.File(self.hdf5_path, "r") as h5:
            records = build_cine_index(h5["annot_id"][:], h5["frame_num"][:])
        by_id = {record.annot_id: record for record in records}
        if set(by_id) != set(metadata_by_id) or set(assignments) != set(metadata_by_id):
            raise ValueError("HDF5, metadata, and fold manifest IDs do not match exactly")
        if any(record.duplicate_frame_numbers for record in records):
            raise ValueError("Duplicate frame numbers are not supported")
        selected_ids = []
        for annot_id in sorted(by_id, key=lambda value: int(value) if value.isdigit() else value):
            assigned_fold = assignments[annot_id]
            if split == "all" or (split == "val" and assigned_fold == fold) or (
                split == "train" and assigned_fold != fold
            ):
                selected_ids.append(annot_id)
        self.records = [by_id[annot_id] for annot_id in selected_ids]
        self.metadata_rows = [metadata_by_id[annot_id] for annot_id in selected_ids]

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_eval_view(self, view: int) -> None:
        if view not in {0, 1, 2}:
            raise ValueError("eval view must be 0, 1, or 2")
        self.eval_view = view

    def _positions(self, index: int) -> tuple[list[int], list[bool]]:
        record = self.records[index]
        if self.augment:
            seed = _stable_seed(self.seed, self.epoch, record.annot_id, "temporal")
            mode: SamplingMode = "train_jitter"
        else:
            seed = 0
            mode = "eval"
        return stratified_temporal_positions(
            record.frame_count,
            self.frames_per_cine,
            mode=mode,
            seed=seed,
            eval_view=self.eval_view,
        )

    def sampling_audit(self, index: int) -> list[int]:
        positions, _ = self._positions(index)
        record = self.records[index]
        return [record.frame_numbers[position] for position in positions]

    def _handle(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.hdf5_path, "r")
        return self._h5

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def close(self) -> None:
        handle = getattr(self, "_h5", None)
        if handle is not None:
            handle.close()
            self._h5 = None

    def __del__(self) -> None:
        self.close()

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        row = self.metadata_rows[index]
        positions, valid = self._positions(index)
        row_indices = [record.row_indices[position] for position in positions]
        rng = random.Random(_stable_seed(self.seed, self.epoch, record.annot_id, "augment"))
        if self.augment:
            context = rng.uniform(0.15, 0.30)
            brightness = rng.uniform(0.90, 1.10)
            contrast = rng.uniform(0.90, 1.10)
            gamma = rng.uniform(0.90, 1.10)
            flip = rng.random() < 0.5
        else:
            context = self.context_fraction
            brightness = contrast = gamma = 1.0
            flip = False
        h5 = self._handle()
        frames = [
            _oracle_crop(
                h5["image"][row_index],
                h5["mask"][row_index],
                crop_size=self.crop_size,
                context_fraction=context,
                brightness=brightness,
                contrast=contrast,
                gamma=gamma,
            )
            for row_index in row_indices
        ]
        stacked_frames = torch.stack(frames)
        if flip:
            stacked_frames = stacked_frames.flip(-1)
        return {
            "annot_id": record.annot_id,
            "frames": stacked_frames,
            "frame_valid": torch.tensor(valid, dtype=torch.bool),
            "targets": {
                key: torch.tensor(value, dtype=torch.long)
                for key, value in visual_targets_from_row(row).items()
            },
            "audit_tirads_level": torch.tensor(_integer(row, "ti_rads_level")),
            "selected_frame_numbers": torch.tensor(
                [record.frame_numbers[position] for position in positions], dtype=torch.long
            ),
        }
