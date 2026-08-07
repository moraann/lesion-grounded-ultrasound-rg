"""Create a Markdown B1 final report with optional same-contract B0 comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROI_METRICS = [
    ("top1_mask_dice", "Top-1 mask Dice", "higher"),
    ("top1_mask_iou", "Top-1 mask IoU", "higher"),
    ("top1_box_iou", "Top-1 box IoU", "higher"),
    ("recall@1_iou0.5", "Recall@1 IoU>=0.5", "higher"),
    ("recall@3_iou0.5", "Recall@3 IoU>=0.5", "higher"),
    ("recall@5_iou0.5", "Recall@5 IoU>=0.5", "higher"),
    ("fp_per_image@0.5", "FP/image @0.5", "lower"),
    ("predictions_per_image@0.5", "Predictions/image @0.5", "descriptive"),
]

# Gong et al., Computers in Biology and Medicine 2022, Table 3, TN3K test set.
PUBLISHED_BASELINES = [
    ("UNet", 79.51, 1.31, 65.99, 0.66),
    ("SGUNet", 79.55, 0.86, 66.05, 0.43),
    ("TRFE", 81.19, 1.35, 68.33, 0.68),
    ("FCN", 81.08, 0.50, 68.18, 0.25),
    ("SegNet", 79.91, 1.69, 66.54, 0.85),
    ("DeepLabv3+", 82.77, 0.98, 70.60, 0.49),
    ("CPFNet", 82.70, 0.78, 70.50, 0.39),
    ("TransUNet", 81.84, 1.09, 69.26, 0.55),
    ("TRFE+", 83.30, 0.26, 71.38, 0.43),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1-result", type=Path, required=True)
    parser.add_argument("--b0-result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def metrics_of(payload: dict) -> dict:
    metrics = payload.get("metrics")
    return metrics if isinstance(metrics, dict) else payload


def main() -> int:
    args = parse_args()
    b1_result = load_json(args.b1_result)
    b1 = metrics_of(b1_result)
    b0 = metrics_of(load_json(args.b0_result)) if args.b0_result else None

    lines = [
        "# ROI B1 final evaluation",
        "",
        "B1 model selection was frozen on fold0 validation Top-1 mask Dice before ",
        "the official TN3K test split was evaluated.",
        "",
        "## Same-contract B0 vs B1",
        "",
    ]
    if b0 is None:
        lines.extend(
            [
                "B0 result was not supplied. Re-run this reporter with `--b0-result` ",
                "to generate the strict same-contract comparison.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "| Metric | B0 Mask R-CNN | B1 Mask2Former | Delta (B1-B0) | Direction |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for key, label, direction in ROI_METRICS:
            b0_value = float(b0[key])
            b1_value = float(b1[key])
            lines.append(
                f"| {label} | {b0_value:.4f} | {b1_value:.4f} | "
                f"{b1_value - b0_value:+.4f} | {direction} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Published TN3K semantic-segmentation references",
            "",
            "| Method | Dice (%) | IoU (%) |",
            "|---|---:|---:|",
        ]
    )
    for name, dice, dice_std, iou, iou_std in PUBLISHED_BASELINES:
        lines.append(f"| {name} | {dice:.2f} ± {dice_std:.2f} | {iou:.2f} ± {iou_std:.2f} |")
    lines.append(
        f"| B1 Mask2Former fold0 (ours) | {100 * float(b1['top1_mask_dice']):.2f} | "
        f"{100 * float(b1['top1_mask_iou']):.2f} |"
    )
    lines.extend(
        [
            "",
            "Published reference: Gong et al., 'Thyroid Region Prior Guided Attention ",
            "for Ultrasound Segmentation of Thyroid Nodules', Computers in Biology and ",
            "Medicine (2022), Table 3: ",
            "https://guanbinli.com/papers/2022_TRFEPlus_CIBM.pdf",
            "",
            "Important: the published table is a semantic-segmentation, 224x224, ",
            "five-fold result. Our B1 number is a single fold0 model evaluated with the ",
            "project's native-resolution Top-1 lesion-query ROI contract. This table is ",
            "therefore a literature reference comparison, not a strict leaderboard claim.",
            "",
        ]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
