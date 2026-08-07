# ROI B0 frozen-test protocol

The B0 checkpoint is selected exclusively by validation Top-1 mask Dice on
TN3K fold0. The selected checkpoint is then frozen and evaluated once on the
official 614-image TN3K test split.

The evaluation artifact records the checkpoint SHA-256, selected epoch,
training Git SHA, evaluation Git SHA, full training configuration, and aggregate
ROI metrics. This separates training provenance from later evaluation-code
changes.

Primary B0 segmentation metric: Top-1 mask Dice.

Pipeline-critical localization metric: Recall@3 at box IoU >= 0.5. Recall@1
and Recall@5 are reported alongside it to characterize the Top-K candidate ROI
tradeoff.

Other reported metrics are Top-1 mask IoU, Top-1 box IoU, predictions per image
at score >= 0.5, and false-positive candidates per image at score >= 0.5.

Qualitative examples are selected by ten deterministic, approximately evenly
spaced test-set indices. The visualization overlays the GT mask/box and Top-3
ranked predicted boxes, with the Top-1 predicted mask highlighted separately.
This avoids selecting only visually favorable examples.
