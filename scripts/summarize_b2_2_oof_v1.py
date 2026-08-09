#!/usr/bin/env python3
"""Aggregate B2.2 OOF predictions and paired-bootstrap the gap from B2.1 Oracle ROI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_VALUES
from ultrasound_rg.evaluation.clinical_slots import summarize_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--oracle-run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260809)
    return parser.parse_args()


def score(rows, indices, supported, *, mode: str | None = None):
    if mode is None:
        predicted = {
            slot: [rows[index]["predicted_class_index"][slot] for index in indices]
            for slot in VISUAL_SLOT_VALUES
        }
    else:
        predicted = {
            slot: [
                rows[index]["predicted_class_index_by_mode"][mode][slot]
                for index in indices
            ]
            for slot in VISUAL_SLOT_VALUES
        }
    targets = {
        slot: [rows[index]["target_class_index"][slot] for index in indices]
        for slot in VISUAL_SLOT_VALUES
    }
    metrics = summarize_predictions(predicted, targets, supported_classes=supported)
    point = (
        metrics["mean_balanced_accuracy_supported_classes"]
        + metrics["mean_macro_f1_supported_classes"]
    ) / 2
    return point, metrics


def main() -> None:
    args = parse_args()
    b2_rows = []
    oracle_by_id = {}
    seen = set()
    supported = None
    fold_metrics = []
    selector_audits = []
    for fold in range(5):
        b2_payload = json.loads(
            (args.run_root / f"fold{fold}" / "heldout_eval.json").read_text(encoding="utf-8")
        )
        oracle_payload = json.loads(
            (args.oracle_run_root / f"fold{fold}" / "heldout_eval.json").read_text(
                encoding="utf-8"
            )
        )
        if int(b2_payload["fold"]) != fold or int(oracle_payload["fold"]) != fold:
            raise RuntimeError("Fold identifier mismatch")
        fold_metrics.append(b2_payload["mode_metrics"])
        selector_audits.append(b2_payload["selector_audit"])
        for row in b2_payload["predictions"]:
            if row["annot_id"] in seen:
                raise RuntimeError(f"Duplicate B2.2 OOF annot_id: {row['annot_id']}")
            seen.add(row["annot_id"])
            b2_rows.append(row)
        for row in oracle_payload["predictions"]:
            oracle_by_id[row["annot_id"]] = row
        fold_supported = {
            slot: b2_payload["mode_metrics"]["learned"]["slots"][slot][
                "supported_class_indices"
            ]
            for slot in VISUAL_SLOT_VALUES
        }
        if supported is None:
            supported = fold_supported
        elif supported != fold_supported:
            raise RuntimeError("Supported-class protocol changed across folds")
    if len(b2_rows) != 192 or len(oracle_by_id) != 192 or supported is None:
        raise RuntimeError("Expected 192 paired B2.2/B2.1 OOF nodules")
    b2_rows.sort(key=lambda row: int(row["annot_id"]))
    oracle_rows = [oracle_by_id[row["annot_id"]] for row in b2_rows]
    for b2_row, oracle_row in zip(b2_rows, oracle_rows):
        if b2_row["target_class_index"] != oracle_row["target_class_index"]:
            raise RuntimeError(f"Target mismatch for annot_id={b2_row['annot_id']}")

    all_indices = list(range(192))
    mode_results = {}
    for mode in ("learned", "top1", "teacher"):
        point, metrics = score(b2_rows, all_indices, supported, mode=mode)
        mode_results[mode] = {"selection_score": point, "metrics": metrics}
    oracle_point, oracle_metrics = score(oracle_rows, all_indices, supported)
    rng = np.random.default_rng(args.seed)
    learned_bootstrap = []
    oracle_bootstrap = []
    delta_bootstrap = []
    for _ in range(args.bootstrap):
        indices = rng.integers(0, len(b2_rows), size=len(b2_rows)).tolist()
        learned, _ = score(b2_rows, indices, supported, mode="learned")
        oracle, _ = score(oracle_rows, indices, supported)
        learned_bootstrap.append(learned)
        oracle_bootstrap.append(oracle)
        delta_bootstrap.append(learned - oracle)
    learned_point = mode_results["learned"]["selection_score"]
    result = {
        "protocol": "TUC_B2.2_frozen_B1_slotquery_v1_five_fold_oof",
        "nodule_count": 192,
        "fold_count": 5,
        "primary_selection_mode": "learned_without_gt",
        "primary_selection_score": learned_point,
        "primary_selection_score_bootstrap_95ci": [
            float(np.quantile(learned_bootstrap, 0.025)),
            float(np.quantile(learned_bootstrap, 0.975)),
        ],
        "oracle_b2_1_selection_score": oracle_point,
        "oracle_b2_1_metrics": oracle_metrics,
        "paired_delta_b2_2_minus_b2_1": learned_point - oracle_point,
        "paired_delta_bootstrap_95ci": [
            float(np.quantile(delta_bootstrap, 0.025)),
            float(np.quantile(delta_bootstrap, 0.975)),
        ],
        "selection_mode_results": mode_results,
        "fold_metrics": fold_metrics,
        "selector_audits": selector_audits,
        "supported_class_protocol": supported,
        "successful_bootstrap_replicates": len(learned_bootstrap),
        "limitations": [
            "Patient identifiers are absent, so patient-grouped splitting cannot be verified.",
            "B1 was trained on TN3K and applied zero-shot to TUC; "
            "the paired gap includes domain shift.",
            "Teacher selection uses GT candidate IoU for audit only and is not the primary path.",
            "TUC is a feasibility benchmark and is not sufficient sole evidence for deployment.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"status": "ok", "score": learned_point, "delta": learned_point - oracle_point},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
