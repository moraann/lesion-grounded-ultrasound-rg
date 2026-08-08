#!/usr/bin/env python3
"""Build the frozen nodule-level five-fold manifest for public TUC B2.1."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ultrasound_rg.data.tuc import canonical_annot_id, read_metadata_csv
from ultrasound_rg.data.tuc_oracle import VISUAL_SLOT_COLUMNS, write_fold_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = write_fold_manifest(args.metadata, args.output, seed=args.seed)
    _, rows = read_metadata_csv(args.metadata)
    row_by_id = {canonical_annot_id(row["annot_id"]): row for row in rows}
    summary = {"fold_sizes": Counter(payload["assignments"].values()), "folds": {}}
    for fold in range(payload["n_splits"]):
        ids = [key for key, value in payload["assignments"].items() if value == fold]
        fold_summary = {
            "nodule_count": len(ids),
            "histopath_diagnosis": Counter(row_by_id[key]["histopath_diagnosis"] for key in ids),
        }
        for slot, column in VISUAL_SLOT_COLUMNS.items():
            fold_summary[slot] = Counter(row_by_id[key][column] for key in ids)
        summary["folds"][str(fold)] = fold_summary
    print(json.dumps(summary, indent=2, default=dict))


if __name__ == "__main__":
    main()
