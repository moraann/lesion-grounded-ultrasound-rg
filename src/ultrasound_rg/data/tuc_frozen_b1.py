"""Cached frozen-B1 candidate features for leakage-safe TUC B2.2 training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import h5py
import torch
from torch.utils.data import Dataset

from ultrasound_rg.data.tuc import build_cine_index, canonical_annot_id, read_metadata_csv
from ultrasound_rg.data.tuc_oracle import stratified_temporal_positions, visual_targets_from_row

Split = Literal["train", "val", "all"]


def _stable_seed(base_seed: int, epoch: int, annot_id: str) -> int:
    value = f"{base_seed}:{epoch}:{annot_id}:b2_2_temporal".encode()
    # Keep the deterministic hash inside signed int64 so it is accepted by
    # Python, NumPy, and PyTorch seed/tensor APIs without overflow.
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little") & ((1 << 63) - 1)


def _integer(row: dict[str, str], column: str) -> int:
    raw = row.get(column, "")
    value = float(raw)
    if raw == "" or not value.is_integer():
        raise ValueError(f"Invalid integer-coded {column}: {raw!r}")
    return int(value)


def _read_cache_rows(dataset: h5py.Dataset, row_indices: list[int]) -> Any:
    """Read arbitrary cache rows while preserving temporal order and repeats."""
    unique_indices = sorted(set(row_indices))
    unique_values = dataset[unique_indices]
    offsets = {row_index: offset for offset, row_index in enumerate(unique_indices)}
    restore_order = [offsets[row_index] for row_index in row_indices]
    return unique_values[restore_order]


class TUCFrozenB1FeatureDataset(Dataset[dict[str, Any]]):
    """One nodule/cine backed by an immutable, row-aligned B1 feature cache."""

    def __init__(
        self,
        cache_path: str | Path,
        metadata_path: str | Path,
        fold_manifest_path: str | Path,
        *,
        split: Split,
        fold: int = 0,
        frames_per_cine: int = 16,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.cache_path = Path(cache_path).expanduser().resolve()
        self.metadata_path = Path(metadata_path).expanduser().resolve()
        self.fold_manifest_path = Path(fold_manifest_path).expanduser().resolve()
        self.split = split
        self.fold = fold
        self.frames_per_cine = frames_per_cine
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.eval_view = 1
        self._h5: h5py.File | None = None
        if split not in {"train", "val", "all"}:
            raise ValueError(f"Unsupported split: {split}")
        if frames_per_cine < 1:
            raise ValueError("frames_per_cine must be positive")
        if not self.cache_path.is_file():
            raise FileNotFoundError(f"B2.2 cache is missing: {self.cache_path}")

        _, rows = read_metadata_csv(self.metadata_path)
        metadata_by_id = {canonical_annot_id(row["annot_id"]): row for row in rows}
        manifest = json.loads(self.fold_manifest_path.read_text(encoding="utf-8"))
        assignments = {str(key): int(value) for key, value in manifest["assignments"].items()}
        with h5py.File(self.cache_path, "r") as cache:
            if not bool(cache.attrs.get("complete", False)):
                raise RuntimeError("B2.2 feature cache is incomplete")
            annot_ids = cache["annot_id"][:]
            frame_numbers = cache["frame_num"][:]
            records = build_cine_index(annot_ids, frame_numbers)
            required = {
                "candidate_roi_features",
                "candidate_query_tokens",
                "candidate_scores",
                "candidate_valid",
                "candidate_ious",
            }
            missing = sorted(required - set(cache.keys()))
            if missing:
                raise RuntimeError(f"B2.2 cache datasets missing: {missing}")
        by_id = {record.annot_id: record for record in records}
        if set(by_id) != set(metadata_by_id) or set(assignments) != set(metadata_by_id):
            raise ValueError("Cache, metadata, and fold manifest IDs do not match")
        if any(record.duplicate_frame_numbers for record in records):
            raise ValueError("Duplicate frame numbers in B2.2 cache")

        selected_ids = []
        for annot_id in sorted(by_id, key=lambda value: int(value) if value.isdigit() else value):
            assigned = assignments[annot_id]
            if (
                split == "all"
                or (split == "val" and assigned == fold)
                or (split == "train" and assigned != fold)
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
        return stratified_temporal_positions(
            record.frame_count,
            self.frames_per_cine,
            mode="train_jitter" if self.augment else "eval",
            seed=_stable_seed(self.seed, self.epoch, record.annot_id),
            eval_view=self.eval_view,
        )

    def sampling_audit(self, index: int) -> list[int]:
        positions, _ = self._positions(index)
        record = self.records[index]
        return [record.frame_numbers[position] for position in positions]

    def _handle(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.cache_path, "r")
        return self._h5

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def __del__(self) -> None:
        self.close()

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        row = self.metadata_rows[index]
        positions, valid_frames = self._positions(index)
        row_indices = [record.row_indices[position] for position in positions]
        cache = self._handle()
        return {
            "annot_id": record.annot_id,
            "candidate_roi_features": torch.from_numpy(
                _read_cache_rows(cache["candidate_roi_features"], row_indices).astype("float32")
            ),
            "candidate_query_tokens": torch.from_numpy(
                _read_cache_rows(cache["candidate_query_tokens"], row_indices).astype("float32")
            ),
            "candidate_scores": torch.from_numpy(
                _read_cache_rows(cache["candidate_scores"], row_indices).astype("float32")
            ),
            "candidate_valid": torch.from_numpy(
                _read_cache_rows(cache["candidate_valid"], row_indices)
            ),
            "candidate_ious": torch.from_numpy(
                _read_cache_rows(cache["candidate_ious"], row_indices).astype("float32")
            ),
            "frame_valid": torch.tensor(valid_frames, dtype=torch.bool),
            "targets": {
                key: torch.tensor(value, dtype=torch.long)
                for key, value in visual_targets_from_row(row).items()
            },
            "audit_tirads_level": torch.tensor(_integer(row, "ti_rads_level")),
            "selected_frame_numbers": torch.tensor(
                [record.frame_numbers[position] for position in positions], dtype=torch.long
            ),
        }
