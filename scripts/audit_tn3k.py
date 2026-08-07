from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

EXPECTED_COUNTS = {
    "trainval": 2879,
    "test": 614,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_THRESHOLD = 128
THRESHOLD_STABILITY_LOW = 64
THRESHOLD_STABILITY_HIGH = 192


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit the TN3K dataset.")
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Path to the TN3K directory containing trainval-image, trainval-mask, etc.",
    )
    return parser.parse_args()


def list_images(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def index_by_stem(paths: list[Path]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in paths:
        if path.stem in result:
            raise RuntimeError(f"Duplicate filename stem: {path.stem}")
        result[path.stem] = path
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()

    print(f"TN3K root: {root}")
    print("=" * 72)

    hard_errors: list[str] = []
    non_binary_masks = 0
    empty_masks = 0
    dimension_mismatches = 0
    positive_ratios: list[float] = []
    mask_histogram = np.zeros(256, dtype=np.int64)
    threshold_sensitive_masks = 0

    image_hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for split, expected_count in EXPECTED_COUNTS.items():
        image_dir = root / f"{split}-image"
        mask_dir = root / f"{split}-mask"

        if not image_dir.is_dir():
            hard_errors.append(f"Missing directory: {image_dir}")
            continue

        if not mask_dir.is_dir():
            hard_errors.append(f"Missing directory: {mask_dir}")
            continue

        images = index_by_stem(list_images(image_dir))
        masks = index_by_stem(list_images(mask_dir))

        missing_masks = sorted(set(images) - set(masks))
        missing_images = sorted(set(masks) - set(images))

        print(f"[{split}]")
        print(f"  images: {len(images)} (expected {expected_count})")
        print(f"  masks:  {len(masks)} (expected {expected_count})")
        print(f"  missing masks:  {len(missing_masks)}")
        print(f"  missing images: {len(missing_images)}")

        if len(images) != expected_count:
            hard_errors.append(
                f"{split}: expected {expected_count} images, got {len(images)}"
            )

        if len(masks) != expected_count:
            hard_errors.append(
                f"{split}: expected {expected_count} masks, got {len(masks)}"
            )

        if missing_masks:
            hard_errors.append(
                f"{split}: images without masks: {missing_masks[:10]}"
            )

        if missing_images:
            hard_errors.append(
                f"{split}: masks without images: {missing_images[:10]}"
            )

        widths: list[int] = []
        heights: list[int] = []

        for stem in sorted(set(images) & set(masks)):
            image_path = images[stem]
            mask_path = masks[stem]

            try:
                with Image.open(image_path) as image:
                    image.load()
                    image_size = image.size

                with Image.open(mask_path) as mask:
                    mask_array = np.asarray(mask.convert("L"))
                    mask_size = mask.size
            except Exception as exc:
                hard_errors.append(
                    f"Cannot read pair {split}/{stem}: {exc!r}"
                )
                continue

            widths.append(image_size[0])
            heights.append(image_size[1])

            if image_size != mask_size:
                dimension_mismatches += 1
                hard_errors.append(
                    f"Dimension mismatch {split}/{stem}: "
                    f"image={image_size}, mask={mask_size}"
                )

            is_binary = np.all(
                (mask_array == 0) | (mask_array == 255)
            )
            if not is_binary:
                non_binary_masks += 1

            mask_histogram += np.bincount(
                mask_array.ravel(),
                minlength=256,
            )

            foreground_low = mask_array >= THRESHOLD_STABILITY_LOW
            foreground = mask_array >= MASK_THRESHOLD
            foreground_high = mask_array >= THRESHOLD_STABILITY_HIGH

            if not np.array_equal(foreground_low, foreground_high):
                threshold_sensitive_masks += 1

            positive_ratio = float(foreground.mean())
            positive_ratios.append(positive_ratio)

            if not foreground.any():
                empty_masks += 1
                hard_errors.append(f"Empty mask: {split}/{stem}")

            image_hashes[sha256(image_path)].append((split, stem))

        if widths and heights:
            print(
                "  width min/median/max: "
                f"{min(widths)}/{median(widths):g}/{max(widths)}"
            )
            print(
                "  height min/median/max: "
                f"{min(heights)}/{median(heights):g}/{max(heights)}"
            )

        print()

    cross_split_duplicates = []
    for digest, locations in image_hashes.items():
        splits = {split for split, _ in locations}
        if len(splits) > 1:
            cross_split_duplicates.append((digest, locations))

    print("[global]")
    print(f"  non-binary masks: {non_binary_masks}")
    print(f"  empty masks: {empty_masks}")
    print(f"  dimension mismatches: {dimension_mismatches}")
    print(f"  mask binarization threshold: >= {MASK_THRESHOLD}")
    print(
        "  threshold-sensitive masks "
        f"({THRESHOLD_STABILITY_LOW} vs "
        f"{THRESHOLD_STABILITY_HIGH}): "
        f"{threshold_sensitive_masks}"
    )
    print(
        "  exact duplicate images across train/test: "
        f"{len(cross_split_duplicates)}"
    )

    total_mask_pixels = int(mask_histogram.sum())
    if total_mask_pixels:
        non_binary_pixels = (
            total_mask_pixels
            - int(mask_histogram[0])
            - int(mask_histogram[255])
        )
        ambiguous_pixels = int(
            mask_histogram[
                THRESHOLD_STABILITY_LOW:THRESHOLD_STABILITY_HIGH
            ].sum()
        )
        print(
            "  non-binary pixel fraction: "
            f"{non_binary_pixels / total_mask_pixels:.6%}"
        )
        print(
            "  ambiguous pixel fraction "
            f"[{THRESHOLD_STABILITY_LOW},"
            f"{THRESHOLD_STABILITY_HIGH - 1}]: "
            f"{ambiguous_pixels / total_mask_pixels:.6%}"
        )

    if positive_ratios:
        print(
            "  foreground ratio min/median/max: "
            f"{min(positive_ratios):.6f}/"
            f"{median(positive_ratios):.6f}/"
            f"{max(positive_ratios):.6f}"
        )

    if cross_split_duplicates:
        print("  duplicate examples:")
        for _, locations in cross_split_duplicates[:10]:
            print(f"    {locations}")

    if threshold_sensitive_masks:
        hard_errors.append(
            "Mask binarization is threshold-sensitive for "
            f"{threshold_sensitive_masks} mask(s)"
        )

    print("=" * 72)

    if hard_errors:
        print(f"AUDIT FAILED: {len(hard_errors)} hard error(s)")
        for error in hard_errors[:20]:
            print(f"  - {error}")
        return 1

    print("AUDIT PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
