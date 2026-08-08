from __future__ import annotations

import csv
import json

import h5py
import numpy as np

from ultrasound_rg.data.tuc_oracle import (
    EXCLUDED_MODEL_FIELDS,
    TUCOracleROIDataset,
    make_balanced_fold_assignments,
    stratified_temporal_positions,
    visual_targets_from_row,
)


def _row(index: int) -> dict[str, str]:
    return {
        "annot_id": f"{index}_",
        "age": "50",
        "sex": "Female",
        "location": "right",
        "size_x": "1.2",
        "size_y": "1.0",
        "size_z": "0.8",
        "ti_rads_composition": str(index % 3),
        "ti_rads_echogenicity": str(index % 4),
        "ti_rads_shape": str((0, 3)[index % 2]),
        "ti_rads_margin": str((0, 2, 3)[index % 3]),
        "ti_rads_echogenicfoci": str(index % 5),
        "ti_rads_level": "4",
        "histopath_diagnosis": str(index % 2),
    }


def _write_fixture(tmp_path):
    rows = [_row(index) for index in range(1, 11)]
    metadata = tmp_path / "metadata.csv"
    with metadata.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    hdf5 = tmp_path / "dataset.hdf5"
    annot_ids, frame_nums, images, masks = [], [], [], []
    for index in range(1, 11):
        for frame in (6, 1, 5, 2, 4, 3):
            annot_ids.append(f"{index}_".encode())
            frame_nums.append(str(frame).encode())
            images.append(np.full((20, 24), index + frame, dtype=np.uint8))
            mask = np.zeros((20, 24), dtype=np.uint8)
            mask[5:15, 7:18] = 255
            masks.append(mask)
    with h5py.File(hdf5, "w") as file:
        file.create_dataset("annot_id", data=annot_ids)
        file.create_dataset("frame_num", data=frame_nums)
        file.create_dataset("image", data=np.stack(images))
        file.create_dataset("mask", data=np.stack(masks))
    assignments = make_balanced_fold_assignments(rows, n_splits=5, seed=42)
    manifest = tmp_path / "folds.json"
    manifest.write_text(json.dumps({"n_splits": 5, "assignments": assignments}), encoding="utf-8")
    return hdf5, metadata, manifest


def test_stratified_sampling_changes_with_seed_and_eval_is_fixed():
    first, _ = stratified_temporal_positions(96, 16, mode="train_jitter", seed=1)
    second, _ = stratified_temporal_positions(96, 16, mode="train_jitter", seed=2)
    center, _ = stratified_temporal_positions(96, 16, mode="eval", eval_view=1)
    assert first != second
    assert len(set(first)) == len(first) == 16
    assert center == sorted(center)


def test_short_cine_padding_is_masked():
    positions, valid = stratified_temporal_positions(3, 5, mode="eval")
    assert positions == [0, 1, 2, 2, 2]
    assert valid == [True, True, True, False, False]


def test_dataset_epoch_changes_training_frames_but_not_validation(tmp_path):
    hdf5, metadata, manifest = _write_fixture(tmp_path)
    train = TUCOracleROIDataset(
        hdf5, metadata, manifest, split="all", frames_per_cine=3, crop_size=32, augment=True
    )
    train.set_epoch(1)
    first = train.sampling_audit(0)
    train.set_epoch(2)
    second = train.sampling_audit(0)
    assert first != second
    item = train[0]
    assert item["frames"].shape == (3, 4, 32, 32)
    assert "geometry" not in item
    validation = TUCOracleROIDataset(
        hdf5, metadata, manifest, split="all", frames_per_cine=3, crop_size=32
    )
    validation.set_epoch(1)
    fixed = validation.sampling_audit(0)
    validation.set_epoch(99)
    assert validation.sampling_audit(0) == fixed


def test_targets_exclude_shortcuts_and_fold_assignment_is_deterministic():
    targets = visual_targets_from_row(_row(1))
    assert not (set(targets) & EXCLUDED_MODEL_FIELDS)
    rows = [_row(index) for index in range(1, 193)]
    assert make_balanced_fold_assignments(rows, seed=42) == make_balanced_fold_assignments(rows, seed=42)
