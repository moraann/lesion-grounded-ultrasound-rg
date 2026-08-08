#!/usr/bin/env python3
"""Prepare official TorchVision ResNet-34 weights without using Hugging Face."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

URL = "https://download.pytorch.org/models/resnet34-b627a593.pth"
SHA256_PREFIX = "b627a593"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.is_file() and sha256(output).startswith(SHA256_PREFIX):
        status = "reused_verified_local_file"
    else:
        temporary = output.with_suffix(output.suffix + ".partial")
        request = urllib.request.Request(URL, headers={"User-Agent": "torchvision-offline-cache"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as file:
            while chunk := response.read(8 * 1024 * 1024):
                file.write(chunk)
        digest = sha256(temporary)
        if not digest.startswith(SHA256_PREFIX):
            raise RuntimeError(f"ResNet-34 SHA256 prefix mismatch: {digest}")
        temporary.replace(output)
        status = "downloaded_from_official_pytorch"

    print(
        json.dumps(
            {
                "status": status,
                "source": "official_pytorch_not_huggingface",
                "path": str(output),
                "size_bytes": output.stat().st_size,
                "sha256": sha256(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
