"""Data-contract helpers for the Stanford Thyroid Ultrasound Cine-clip dataset."""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any


def decode_scalar(value: Any) -> str:
    """Decode a scalar identifier without silently changing its raw semantics."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict").strip()
    return str(value).strip()


def canonical_annot_id(value: Any) -> str:
    """Canonicalize TUC frame/table annotation IDs for equality checks.

    The released HDF5 uses values such as ``b"148_"``. We remove surrounding
    whitespace and terminal underscores only. Internal punctuation remains intact.
    """
    result = decode_scalar(value).strip().rstrip("_")
    if not result:
        raise ValueError(f"Empty TUC annotation ID after normalization: {value!r}")
    return result


def parse_frame_num(value: Any) -> int:
    raw = decode_scalar(value)
    if not re.fullmatch(r"[0-9]+", raw):
        raise ValueError(f"Non-numeric TUC frame number: {value!r}")
    return int(raw)


@dataclass(frozen=True)
class CineRecord:
    annot_id: str
    raw_annot_ids: tuple[str, ...]
    row_indices: tuple[int, ...]
    frame_numbers: tuple[int, ...]
    duplicate_frame_numbers: tuple[int, ...]
    missing_between_min_max: tuple[int, ...]
    source_order_strictly_increasing: bool

    @property
    def frame_count(self) -> int:
        return len(self.row_indices)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["frame_count"] = self.frame_count
        return payload


def build_cine_index(
    annot_ids: Sequence[Any], frame_nums: Sequence[Any]
) -> list[CineRecord]:
    """Group flat HDF5 rows into deterministic nodule/cine records."""
    if len(annot_ids) != len(frame_nums):
        raise ValueError(
            f"annot_id/frame_num length mismatch: {len(annot_ids)} != {len(frame_nums)}"
        )

    grouped: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for row_index, (annot_id, frame_num) in enumerate(zip(annot_ids, frame_nums)):
        raw_id = decode_scalar(annot_id)
        grouped[canonical_annot_id(raw_id)].append(
            (row_index, parse_frame_num(frame_num), raw_id)
        )

    records = []
    for annot_id in sorted(grouped, key=_natural_key):
        source_rows = grouped[annot_id]
        source_frame_numbers = [item[1] for item in source_rows]
        ordered = sorted(source_rows, key=lambda item: (item[1], item[0]))
        counts = Counter(source_frame_numbers)
        duplicate_frames = tuple(sorted(frame for frame, count in counts.items() if count > 1))
        observed = set(source_frame_numbers)
        missing = tuple(
            frame
            for frame in range(min(observed), max(observed) + 1)
            if frame not in observed
        )
        records.append(
            CineRecord(
                annot_id=annot_id,
                raw_annot_ids=tuple(sorted({item[2] for item in source_rows})),
                row_indices=tuple(item[0] for item in ordered),
                frame_numbers=tuple(item[1] for item in ordered),
                duplicate_frame_numbers=duplicate_frames,
                missing_between_min_max=missing,
                source_order_strictly_increasing=all(
                    left < right
                    for left, right in pairwise(source_frame_numbers)
                ),
            )
        )
    return records


def _natural_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def canonical_column_name(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value.lower())).strip("_")


def read_metadata_csv(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    metadata_path = Path(path)
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"Metadata CSV has no header: {metadata_path}")
        original = [str(name) for name in reader.fieldnames]
        canonical = [canonical_column_name(name) for name in original]
        if len(set(canonical)) != len(canonical):
            raise ValueError(
                "Metadata columns collide after canonicalization: "
                f"original={original}, canonical={canonical}"
            )
        rows = []
        for raw_row in reader:
            rows.append(
                {
                    canonical_name: (raw_row.get(original_name) or "").strip()
                    for original_name, canonical_name in zip(original, canonical)
                }
            )
    if not rows:
        raise ValueError(f"Metadata CSV has zero data rows: {metadata_path}")
    return canonical, rows


JOIN_NAME_HINTS = ("annot_id", "annotation_id", "nodule_id", "lesion_id", "id")


def rank_metadata_join_keys(
    columns: Sequence[str], rows: Sequence[dict[str, str]], cine_ids: Iterable[str]
) -> list[dict[str, Any]]:
    """Rank, but do not silently accept, candidate metadata-to-HDF5 join columns."""
    cine_set = set(cine_ids)
    candidates = []
    for column in columns:
        normalized = []
        invalid = 0
        for row in rows:
            raw = row.get(column, "")
            if not raw:
                continue
            try:
                normalized.append(canonical_annot_id(raw))
            except ValueError:
                invalid += 1
        values = set(normalized)
        intersection = cine_set & values
        candidates.append(
            {
                "column": column,
                "name_hint_rank": (
                    JOIN_NAME_HINTS.index(column) if column in JOIN_NAME_HINTS else 999
                ),
                "nonblank_rows": len(normalized),
                "unique_values": len(values),
                "duplicate_nonblank_rows": len(normalized) - len(values),
                "invalid_values": invalid,
                "matched_cines": len(intersection),
                "cine_coverage": len(intersection) / len(cine_set) if cine_set else 0.0,
                "extra_metadata_ids": sorted(values - cine_set, key=_natural_key)[:20],
                "missing_cine_ids": sorted(cine_set - values, key=_natural_key)[:20],
                "exact_one_to_one": (
                    len(intersection) == len(cine_set)
                    and len(values) == len(cine_set)
                    and len(normalized) == len(cine_set)
                ),
            }
        )
    return sorted(
        candidates,
        key=lambda item: (
            not item["exact_one_to_one"],
            -item["cine_coverage"],
            item["name_hint_rank"],
            item["column"],
        ),
    )


SEMANTIC_ALIASES: dict[str, tuple[str, ...]] = {
    "patient_id": ("patient_id", "subject_id", "patient"),
    "annot_id": JOIN_NAME_HINTS,
    "age": ("age",),
    "sex": ("sex", "gender"),
    "location": ("location", "lobe", "laterality"),
    "size": ("size", "size_cm", "size_mm", "diameter", "max_diameter"),
    "composition": ("composition",),
    "echogenicity": ("echogenicity", "echo"),
    "shape": ("shape",),
    "margin": ("margin", "margins"),
    "echogenic_foci": (
        "echogenic_foci",
        "echogenic_focus",
        "calcification",
        "calcifications",
    ),
    "acr_tr_level": ("tirads", "ti_rads", "acr_tirads", "tr_level"),
    "histopathology": ("histopathology", "pathology", "diagnosis", "malignancy"),
}


def semantic_column_candidates(columns: Sequence[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for semantic, aliases in SEMANTIC_ALIASES.items():
        matches = []
        for column in columns:
            if column in aliases or any(alias in column for alias in aliases):
                matches.append(column)
        result[semantic] = sorted(set(matches))
    return result


def profile_metadata(
    columns: Sequence[str], rows: Sequence[dict[str, str]], *, top_k: int = 30
) -> dict[str, Any]:
    profiles = []
    for column in columns:
        values = [row.get(column, "").strip() for row in rows]
        nonblank = [value for value in values if value]
        counts = Counter(nonblank)
        profiles.append(
            {
                "column": column,
                "rows": len(values),
                "blank_rows": len(values) - len(nonblank),
                "unique_nonblank": len(counts),
                "top_values": [
                    {"value": value, "count": count}
                    for value, count in counts.most_common(top_k)
                ],
            }
        )
    return {
        "row_count": len(rows),
        "column_count": len(columns),
        "columns": list(columns),
        "semantic_candidates": semantic_column_candidates(columns),
        "profiles": profiles,
    }
