#!/usr/bin/env python3
"""Find a local torchvision ResNet-18 ImageNet state dictionary without downloading."""

from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    roots = []
    if value := os.environ.get("TORCH_HOME"):
        roots.append(Path(value))
    roots.append(Path.home() / ".cache" / "torch")
    candidates = []
    for root in roots:
        directory = root / "hub" / "checkpoints"
        if directory.is_dir():
            candidates.extend(sorted(directory.glob("resnet18-*.pth")))
    if candidates:
        for path in candidates:
            print(path.resolve())
        return
    print("NOT_FOUND")
    print("Expected torchvision ResNet-18 weights, usually resnet18-f37072fd.pth.")
    print("Do not start formal training with a random backbone on only 192 nodules.")


if __name__ == "__main__":
    main()
