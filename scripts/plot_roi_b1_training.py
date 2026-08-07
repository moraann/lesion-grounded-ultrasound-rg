"""Plot B1 fold0 training curves from metrics.jsonl using Pillow only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows:
        raise ValueError("metrics.jsonl is empty")
    return rows


def draw_series_panel(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    rows: list[dict],
    series: list[tuple[str, str, tuple[int, int, int]]],
    title: str,
    *,
    y_min: float | None = None,
    y_max: float | None = None,
    marker_epoch: int | None = None,
) -> None:
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    left, top, right, bottom = box
    plot_left, plot_top = left + 58, top + 28
    plot_right, plot_bottom = right - 16, bottom - 38
    draw.text((left + 4, top + 4), title, fill=(20, 20, 20), font=font)
    draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline=(180, 180, 180))

    values = [float(row[key]) for key, _, _ in series for row in rows]
    lo = min(values) if y_min is None else y_min
    hi = max(values) if y_max is None else y_max
    if hi <= lo:
        hi = lo + 1.0
    pad = (hi - lo) * 0.05
    lo = lo - pad if y_min is None else lo
    hi = hi + pad if y_max is None else hi

    for tick in range(5):
        fraction = tick / 4
        y = int(plot_bottom - fraction * (plot_bottom - plot_top))
        value = lo + fraction * (hi - lo)
        draw.line((plot_left, y, plot_right, y), fill=(232, 232, 232))
        draw.text((left + 4, y - 5), f"{value:.2f}", fill=(70, 70, 70), font=font)

    epochs = [int(row["epoch"]) for row in rows]
    min_epoch, max_epoch = min(epochs), max(epochs)

    def point(epoch: int, value: float) -> tuple[int, int]:
        x_fraction = (
            0.0
            if max_epoch == min_epoch
            else (epoch - min_epoch) / (max_epoch - min_epoch)
        )
        y_fraction = (value - lo) / (hi - lo)
        return (
            int(plot_left + x_fraction * (plot_right - plot_left)),
            int(plot_bottom - y_fraction * (plot_bottom - plot_top)),
        )

    for key, label, color in series:
        points = [point(int(row["epoch"]), float(row[key])) for row in rows]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for x, y in points:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)

    if marker_epoch is not None and min_epoch <= marker_epoch <= max_epoch:
        marker_x, _ = point(marker_epoch, lo)
        draw.line(
            (marker_x, plot_top, marker_x, plot_bottom),
            fill=(80, 80, 80),
            width=1,
        )
        draw.text(
            (marker_x + 4, plot_bottom - 17),
            f"best epoch {marker_epoch}",
            fill=(50, 50, 50),
            font=font,
        )

    for epoch in (min_epoch, 5, 10, 15, 20, 25, max_epoch):
        if min_epoch <= epoch <= max_epoch:
            x, _ = point(epoch, lo)
            draw.text((x - 7, plot_bottom + 8), str(epoch), fill=(70, 70, 70), font=font)

    legend_x = plot_left + 8
    for _, label, color in series:
        draw.line((legend_x, plot_top + 9, legend_x + 18, plot_top + 9), fill=color, width=3)
        draw.text((legend_x + 23, plot_top + 4), label, fill=(30, 30, 30), font=font)
        legend_x += 125


def main() -> int:
    args = parse_args()
    rows = load_rows(args.metrics)
    best_epoch = int(max(rows, key=lambda row: float(row["top1_mask_dice"]))["epoch"])
    canvas = Image.new("RGB", (1400, 900), "white")
    draw_series_panel(
        canvas,
        (20, 20, 1380, 290),
        rows,
        [("train_loss", "train loss", (0, 114, 178))],
        "B1 training loss",
    )
    draw_series_panel(
        canvas,
        (20, 310, 1380, 580),
        rows,
        [
            ("top1_mask_dice", "Top-1 Dice", (213, 94, 0)),
            ("top1_mask_iou", "Top-1 mask IoU", (0, 158, 115)),
            ("top1_box_iou", "Top-1 box IoU", (117, 112, 179)),
        ],
        "Fold0 validation overlap metrics",
        y_min=0.60,
        y_max=0.90,
        marker_epoch=best_epoch,
    )
    draw_series_panel(
        canvas,
        (20, 600, 1380, 880),
        rows,
        [
            ("recall@1_iou0.5", "Recall@1", (0, 114, 178)),
            ("recall@3_iou0.5", "Recall@3", (213, 94, 0)),
            ("recall@5_iou0.5", "Recall@5", (0, 158, 115)),
        ],
        "Fold0 validation ROI recall (box IoU >= 0.5)",
        y_min=0.70,
        y_max=1.00,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
