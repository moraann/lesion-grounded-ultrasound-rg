#!/usr/bin/env python3
"""Aggregate five held-out folds and bootstrap the nodule-level OOF score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_VALUES
from ultrasound_rg.evaluation.clinical_slots import summarize_predictions


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260808)
    return parser.parse_args()


def score(rows, indices, supported):
    predicted = {
        slot: [rows[i]["predicted_class_index"][slot] for i in indices]
        for slot in VISUAL_SLOT_VALUES
    }
    targets = {
        slot: [rows[i]["target_class_index"][slot] for i in indices]
        for slot in VISUAL_SLOT_VALUES
    }
    metrics = summarize_predictions(predicted, targets, supported_classes=supported)
    selection = (
        metrics["mean_balanced_accuracy_supported_classes"]
        + metrics["mean_macro_f1_supported_classes"]
    ) / 2
    return selection, metrics


def main():
    args = parse_args()
    evaluations = []
    rows = []
    seen = set()
    supported = None
    for fold in range(5):
        path = args.run_root / f"fold{fold}" / "heldout_eval.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload["fold"]) != fold:
            raise RuntimeError(f"Fold mismatch in {path}")
        evaluations.append(payload)
        for row in payload["predictions"]:
            if row["annot_id"] in seen:
                raise RuntimeError(f"Duplicate OOF annot_id: {row['annot_id']}")
            seen.add(row["annot_id"])
            rows.append(row)
        fold_supported = {
            slot: payload["metrics"]["slots"][slot]["supported_class_indices"]
            for slot in VISUAL_SLOT_VALUES
        }
        if supported is None:
            supported = fold_supported
        elif supported != fold_supported:
            raise RuntimeError("Supported-class protocol changed across folds")
    if len(rows) != 192 or supported is None:
        raise RuntimeError(f"Expected 192 unique OOF nodules, got {len(rows)}")
    point, metrics = score(rows, list(range(len(rows))), supported)
    rng = np.random.default_rng(args.seed)
    bootstrap = []
    for _ in range(args.bootstrap):
        indices = rng.integers(0, len(rows), size=len(rows)).tolist()
        try:
            value, _ = score(rows, indices, supported)
            bootstrap.append(value)
        except ValueError:
            continue
    result = {
        "protocol": "TUC_B2.1_oracle_slotquery_v3_five_fold_oof",
        "nodule_count": len(rows),
        "fold_count": 5,
        "primary_selection_score": point,
        "primary_selection_score_bootstrap_95ci": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "successful_bootstrap_replicates": len(bootstrap),
        "metrics": metrics,
        "supported_class_protocol": supported,
        "limitations": [
            "Patient identifiers are absent, so patient-grouped splitting cannot be verified.",
            "Singleton descriptor classes are retained in outputs but excluded from primary metrics.",
            "TUC is a feasibility/Oracle benchmark, not sufficient sole evidence for deployment.",
        ],
        "fold_metrics": [item["metrics"] for item in evaluations],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "oof_nodules": len(rows), "score": point}, indent=2))


if __name__ == "__main__":
    main()
