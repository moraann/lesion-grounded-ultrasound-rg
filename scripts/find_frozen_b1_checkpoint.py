#!/usr/bin/env python3
"""Locate and validate the frozen B1 epoch-12 checkpoint by exact SHA256."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

EXPECTED_SHA256 = "ae38e954968181a8e772ad5e0e3f8bda414849be34ed882527c16b84731e6720"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--explicit", type=Path)
    parser.add_argument("--path-output", type=Path, required=True)
    args = parser.parse_args()
    repo_root = args.repo_root.expanduser().resolve()

    if args.explicit:
        candidates = [args.explicit.expanduser().resolve()]
    else:
        candidates = sorted((repo_root / "outputs").glob("**/best.pt"))
    checked = []
    match = None
    for candidate in candidates:
        if not candidate.is_file():
            continue
        digest = sha256(candidate)
        checked.append({"path": str(candidate), "sha256": digest})
        if digest == EXPECTED_SHA256:
            match = candidate
            break
    if match is None:
        raise FileNotFoundError(
            "Frozen B1 epoch-12 best.pt was not found under repo outputs by its exact SHA256. "
            f"Checked {len(checked)} best.pt files."
        )

    payload = torch.load(match, map_location="cpu", weights_only=False)
    if int(payload.get("epoch", -1)) != 12:
        raise RuntimeError(f"B1 checkpoint hash matched but epoch was {payload.get('epoch')}")
    state = payload.get("model")
    if not isinstance(state, dict):
        raise RuntimeError("B1 checkpoint has no model state dictionary")
    tensor_parameters = sum(value.numel() for value in state.values() if isinstance(value, torch.Tensor))
    if not 60_000_000 <= tensor_parameters <= 75_000_000:
        raise RuntimeError(f"Unexpected B1 state parameter count: {tensor_parameters}")

    args.path_output.parent.mkdir(parents=True, exist_ok=True)
    args.path_output.write_text(str(match) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "ok",
                "path": str(match),
                "sha256": EXPECTED_SHA256,
                "epoch": 12,
                "state_tensor_parameters": tensor_parameters,
                "role_in_b2_1": "validated pipeline upstream; not used in Oracle forward",
                "role_in_b2_2": "frozen Top-3 query/mask/token producer",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
