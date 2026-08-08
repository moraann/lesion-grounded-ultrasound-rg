#!/usr/bin/env python3
"""Deep, bounded audit of TUC frame data and its separate metadata table."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image, ImageDraw
from ultrasound_rg.data.tuc import (
    build_cine_index,
    profile_metadata,
    rank_metadata_join_keys,
    read_metadata_csv,
)

PROTOCOL = "b2_tuc_metadata_gate_v0.2.0"
EXPECTED_DATASETS = ("annot_id", "frame_num", "image", "mask")
EXPECTED_METADATA_COLUMNS = (
    "annot_id",
    "age",
    "sex",
    "location",
    "size_x",
    "size_y",
    "size_z",
    "ti_rads_composition",
    "ti_rads_echogenicity",
    "ti_rads_shape",
    "ti_rads_margin",
    "ti_rads_echogenicfoci",
    "ti_rads_level",
    "histopath_diagnosis",
)
POINT_COLUMNS = (
    "ti_rads_composition",
    "ti_rads_echogenicity",
    "ti_rads_shape",
    "ti_rads_margin",
    "ti_rads_echogenicfoci",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-cine", type=int, default=3)
    parser.add_argument("--contact-sheet-cines", type=int, default=16)
    return parser.parse_args()


def json_write(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def evenly_spaced_positions(length: int, count: int) -> list[int]:
    count = max(1, min(count, length))
    return sorted({round(value) for value in np.linspace(0, length - 1, count)})


def mask_stats(mask: np.ndarray) -> dict[str, Any]:
    foreground = mask > 0
    values, counts = np.unique(mask, return_counts=True)
    payload: dict[str, Any] = {
        "shape": list(mask.shape),
        "unique_values": [
            {"value": int(value), "count": int(count)}
            for value, count in zip(values, counts)
        ],
        "foreground_pixels": int(foreground.sum()),
        "foreground_fraction": float(foreground.mean()),
    }
    if foreground.any():
        ys, xs = np.where(foreground)
        payload["bbox_xyxy_exclusive"] = [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()) + 1,
            int(ys.max()) + 1,
        ]
    else:
        payload["bbox_xyxy_exclusive"] = None
    return payload


def image_stats(image: np.ndarray) -> dict[str, Any]:
    return {
        "shape": list(image.shape),
        "min": int(image.min()),
        "max": int(image.max()),
        "mean": float(image.mean()),
        "percentiles": {
            str(percentile): float(np.percentile(image, percentile))
            for percentile in (1, 5, 50, 95, 99)
        },
    }


def overlay_tile(image: np.ndarray, mask: np.ndarray, label: str, size: int = 320) -> Image.Image:
    base = Image.fromarray(image).convert("RGB")
    red = np.zeros((*mask.shape, 4), dtype=np.uint8)
    red[..., 0] = 255
    red[..., 3] = (mask > 0).astype(np.uint8) * 90
    overlay = Image.fromarray(red, mode="RGBA")
    base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    base.thumbnail((size, size - 28), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (size, size), "white")
    tile.paste(base, ((size - base.width) // 2, 24))
    ImageDraw.Draw(tile).text((6, 5), label, fill="black")
    return tile


def make_contact_sheet(tiles: list[Image.Image], path: Path) -> None:
    if not tiles:
        return
    columns = 4
    rows = math.ceil(len(tiles) / columns)
    width, height = tiles[0].size
    sheet = Image.new("RGB", (columns * width, rows * height), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * width, (index // columns) * height))
    sheet.save(path, optimize=True)


def audit_hdf5(path: Path, *, samples_per_cine: int, contact_sheet_cines: int, output_dir: Path):
    with h5py.File(path, "r") as handle:
        missing = [name for name in EXPECTED_DATASETS if name not in handle]
        if missing:
            raise ValueError(f"Missing required HDF5 datasets: {missing}")
        shapes = {name: tuple(handle[name].shape) for name in EXPECTED_DATASETS}
        dtypes = {name: str(handle[name].dtype) for name in EXPECTED_DATASETS}
        row_counts = {name: shape[0] for name, shape in shapes.items()}
        if len(set(row_counts.values())) != 1:
            raise ValueError(f"HDF5 first-axis mismatch: {row_counts}")
        if shapes["image"] != shapes["mask"]:
            raise ValueError(f"HDF5 image/mask shape mismatch: {shapes}")

        annot_ids = handle["annot_id"][:]
        frame_nums = handle["frame_num"][:]
        records = build_cine_index(annot_ids, frame_nums)
        frame_counts = [record.frame_count for record in records]

        sampled_frames = []
        empty_masks = []
        mask_value_sets: Counter[tuple[int, ...]] = Counter()
        for record in records:
            for position in evenly_spaced_positions(record.frame_count, samples_per_cine):
                row_index = record.row_indices[position]
                image = handle["image"][row_index]
                mask = handle["mask"][row_index]
                mask_summary = mask_stats(mask)
                mask_value_sets[tuple(item["value"] for item in mask_summary["unique_values"])] += 1
                if mask_summary["foreground_pixels"] == 0:
                    empty_masks.append({"annot_id": record.annot_id, "row_index": row_index})
                sampled_frames.append(
                    {
                        "annot_id": record.annot_id,
                        "frame_num": record.frame_numbers[position],
                        "row_index": row_index,
                        "image": image_stats(image),
                        "mask": mask_summary,
                    }
                )

        tiles = []
        for record_position in evenly_spaced_positions(len(records), contact_sheet_cines):
            record = records[record_position]
            middle = record.frame_count // 2
            row_index = record.row_indices[middle]
            tiles.append(
                overlay_tile(
                    handle["image"][row_index],
                    handle["mask"][row_index],
                    f"cine={record.annot_id} frame={record.frame_numbers[middle]} row={row_index}",
                )
            )
        make_contact_sheet(tiles, output_dir / "tuc_contact_sheet.png")

    return {
        "path": str(path.resolve()),
        "file_size_bytes": path.stat().st_size,
        "datasets": {
            name: {"shape": list(shapes[name]), "dtype": dtypes[name]}
            for name in EXPECTED_DATASETS
        },
        "row_count": len(annot_ids),
        "cine_count": len(records),
        "cine_ids": [record.annot_id for record in records],
        "frame_count": {
            "min": min(frame_counts),
            "max": max(frame_counts),
            "mean": float(np.mean(frame_counts)),
            "median": float(np.median(frame_counts)),
            "sum": int(sum(frame_counts)),
        },
        "cines_with_duplicate_frame_numbers": [
            record.to_dict() for record in records if record.duplicate_frame_numbers
        ],
        "cines_with_frame_gaps": [
            record.to_dict() for record in records if record.missing_between_min_max
        ],
        "sampled_frame_count": len(sampled_frames),
        "sampled_empty_masks": empty_masks,
        "sampled_mask_value_sets": [
            {"values": list(values), "sample_count": count}
            for values, count in mask_value_sets.most_common()
        ],
        "sampled_frames": sampled_frames,
    }


def acr_tr_level(point_total: int) -> int | None:
    if point_total == 0:
        return 1
    if point_total == 2:
        return 2
    if point_total == 3:
        return 3
    if 4 <= point_total <= 6:
        return 4
    if point_total >= 7:
        return 5
    return None


def audit_known_metadata_contract(columns: list[str], rows: list[dict[str, str]]) -> dict[str, Any]:
    missing_columns = sorted(set(EXPECTED_METADATA_COLUMNS) - set(columns))
    extra_columns = sorted(set(columns) - set(EXPECTED_METADATA_COLUMNS))
    point_total_distribution: Counter[int] = Counter()
    tr_level_distribution: Counter[int] = Counter()
    tr_mismatches = []
    invalid_numeric_rows = []

    for row_index, row in enumerate(rows):
        try:
            point_total = sum(int(row[column]) for column in POINT_COLUMNS)
            source_level = int(row["ti_rads_level"])
        except (KeyError, TypeError, ValueError) as error:
            invalid_numeric_rows.append({"row_index": row_index, "error": repr(error)})
            continue
        derived_level = acr_tr_level(point_total)
        point_total_distribution[point_total] += 1
        tr_level_distribution[source_level] += 1
        if source_level != derived_level:
            tr_mismatches.append(
                {
                    "row_index": row_index,
                    "annot_id": row.get("annot_id"),
                    "point_total": point_total,
                    "source_tr_level": source_level,
                    "derived_tr_level": derived_level,
                }
            )

    patient_id_columns = [
        column for column in columns if column in {"patient_id", "patient", "subject_id"}
    ]
    return {
        "expected_row_count": 192,
        "row_count_matches": len(rows) == 192,
        "expected_column_count": 14,
        "column_count_matches": len(columns) == 14,
        "missing_expected_columns": missing_columns,
        "extra_columns": extra_columns,
        "point_total_distribution": [
            {"point_total": total, "count": count}
            for total, count in sorted(point_total_distribution.items())
        ],
        "tr_level_distribution": [
            {"tr_level": level, "count": count}
            for level, count in sorted(tr_level_distribution.items())
        ],
        "tr_rule_mismatch_count": len(tr_mismatches),
        "tr_rule_mismatches": tr_mismatches,
        "invalid_numeric_rows": invalid_numeric_rows,
        "patient_id_columns": patient_id_columns,
        "patient_grouped_split_possible": bool(patient_id_columns),
        "descriptor_semantics": {
            "composition": "point-coded; 0 collapses cystic and spongiform",
            "echogenicity": "point-coded; four ACR categories remain distinguishable",
            "shape": "point-coded; 0=wider, 3=taller",
            "margin": "point-coded; 0 collapses smooth and ill-defined",
            "echogenic_foci": (
                "additive point sum, not a multilabel vector; observed 3 and 4 can be ambiguous"
            ),
        },
    }


def write_summary(result: dict[str, Any], path: Path) -> None:
    hdf5 = result.get("hdf5", {})
    metadata = result.get("metadata", {})
    best_join = result.get("best_join_candidate") or {}
    lines = [
        "# B2 TUC metadata gate summary",
        "",
        f"- Status: `{result['status']}`",
        f"- HDF5 frames: {hdf5.get('row_count', 'unknown')}",
        f"- HDF5 cines/nodules: {hdf5.get('cine_count', 'unknown')}",
        f"- Metadata rows: {metadata.get('row_count', 'missing')}",
        f"- Metadata columns: {metadata.get('column_count', 'missing')}",
        f"- Best join column: `{best_join.get('column', 'none')}`",
        f"- Exact one-to-one join: {best_join.get('exact_one_to_one', False)}",
        f"- Join coverage: {best_join.get('cine_coverage', 0.0):.3f}",
        "",
        "The source-value-to-canonical-slot mapping is intentionally not inferred silently.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "protocol": PROTOCOL,
        "read_only_inputs": True,
        "status": "running",
        "hdf5": None,
        "metadata": None,
        "join_candidates": [],
        "best_join_candidate": None,
    }

    try:
        result["hdf5"] = audit_hdf5(
            args.hdf5,
            samples_per_cine=args.samples_per_cine,
            contact_sheet_cines=args.contact_sheet_cines,
            output_dir=args.output_dir,
        )
    except (IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        result["status"] = "blocked_hdf5_contract"
        result["error"] = repr(error)
        json_write(args.output_dir / "b2_tuc_metadata_gate.json", result)
        write_summary(result, args.output_dir / "b2_tuc_metadata_gate_summary.md")
        print(json.dumps({"status": result["status"], "error": result["error"]}, indent=2))
        return 2

    if not args.metadata.is_file():
        result["status"] = "blocked_missing_metadata"
    else:
        columns, rows = read_metadata_csv(args.metadata)
        result["metadata"] = profile_metadata(columns, rows)
        result["metadata"]["known_contract_audit"] = audit_known_metadata_contract(
            columns, rows
        )
        result["metadata"]["path"] = str(args.metadata.resolve())
        result["metadata"]["sha256"] = sha256_file(args.metadata)
        candidates = rank_metadata_join_keys(columns, rows, result["hdf5"]["cine_ids"])
        result["join_candidates"] = candidates
        result["best_join_candidate"] = candidates[0] if candidates else None
        if candidates and candidates[0]["exact_one_to_one"]:
            result["status"] = "ready_for_mapping_review"
        else:
            result["status"] = "blocked_metadata_join"

    json_path = args.output_dir / "b2_tuc_metadata_gate.json"
    summary_path = args.output_dir / "b2_tuc_metadata_gate_summary.md"
    json_write(json_path, result)
    write_summary(result, summary_path)

    bundle = args.output_dir / "b2_tuc_metadata_gate_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        schema_path = Path(__file__).resolve().parents[1] / "config" / "tuc_source_schema_v0.2.yaml"
        for path in (
            json_path,
            summary_path,
            args.output_dir / "tuc_contact_sheet.png",
            schema_path,
        ):
            if path.is_file():
                archive.write(path, arcname=path.name)

    print(
        json.dumps(
            {
                "status": result["status"],
                "hdf5_frames": result["hdf5"]["row_count"],
                "hdf5_cines": result["hdf5"]["cine_count"],
                "metadata_rows": (result["metadata"] or {}).get("row_count"),
                "best_join_candidate": result["best_join_candidate"],
                "bundle": str(bundle.resolve()),
                "bundle_sha256": sha256_file(bundle),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result["status"] == "ready_for_mapping_review" else 3


if __name__ == "__main__":
    sys.exit(main())
