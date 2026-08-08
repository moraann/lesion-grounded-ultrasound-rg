#!/usr/bin/env python3
"""Stop-or-continue gate after the first revised fold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.run_dir / "metrics.jsonl").read_text().splitlines() if line]
    if not rows or not (args.run_dir / "best.pt").is_file():
        raise SystemExit("Fold0 has no complete training result")
    fingerprints = {
        json.dumps(row["sampling_audit"], sort_keys=True) for row in rows[: min(8, len(rows))]
    }
    best = max(float(row["val"]["selection_score"]) for row in rows)
    finite = all(
        value == value
        for row in rows
        for value in (float(row["train_loss"]), float(row["val"]["loss"]))
    )
    passed = finite and len(fingerprints) >= 3 and best >= 0.40
    result = {
        "status": "pass" if passed else "stop",
        "epochs_completed": len(rows),
        "best_supported_selection_score": best,
        "distinct_sampling_fingerprints_first8": len(fingerprints),
        "all_losses_finite": finite,
        "threshold": 0.40,
        "note": "This is a pipeline sanity gate, not a claim of clinical performance.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
