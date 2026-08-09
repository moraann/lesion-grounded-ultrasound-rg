#!/usr/bin/env python3
"""Pipeline sanity gate after B2.2 fold0; not a clinical-performance claim."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-score", type=float, default=0.30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluation = json.loads((args.run_dir / "heldout_eval.json").read_text(encoding="utf-8"))
    cache = json.loads(args.cache_audit.read_text(encoding="utf-8"))
    score = float(evaluation["mode_metrics"]["learned"]["selection_score"])
    leakage = evaluation["leakage_guard"]
    checks = {
        "score_finite": math.isfinite(score),
        "score_above_pipeline_floor": score >= args.minimum_score,
        "cache_complete": bool(cache["complete"]),
        "b1_used_and_frozen": bool(evaluation["upstream_b1"]["used_in_forward"])
        and bool(evaluation["upstream_b1"]["frozen"]),
        "gt_absent_from_primary_forward": not bool(leakage["gt_mask_used_in_model_forward"]),
        "primary_mode_is_learned": leakage["validation_primary_selection_mode"]
        == "learned_without_gt",
    }
    if not all(checks.values()):
        raise SystemExit(f"B2.2 fold0 gate failed: {checks}")
    result = {
        "status": "pass",
        "fold0_primary_score": score,
        "minimum_pipeline_score": args.minimum_score,
        "cache_roi_metrics": cache["metrics"],
        "selector_audit": evaluation["selector_audit"],
        "checks": checks,
        "note": "Pipeline sanity gate only; five-fold paired OOF determines the result.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
