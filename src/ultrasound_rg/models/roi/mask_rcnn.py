"""Mask R-CNN B0 model factory."""

from __future__ import annotations

from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNN, MaskRCNNPredictor


def build_mask_rcnn_b0(
    *,
    num_classes: int = 2,
    pretrained: bool = True,
    min_size: int = 512,
    max_size: int = 1024,
    box_score_thresh: float = 0.05,
) -> MaskRCNN:
    """Build the TN3K B0 instance-segmentation baseline.

    ``num_classes=2`` means background plus one thyroid-nodule class.
    """
    if num_classes < 2:
        raise ValueError("num_classes must include background and lesion")

    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None,
        min_size=min_size,
        max_size=max_size,
        box_score_thresh=box_score_thresh,
    )

    box_in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        box_in_features,
        num_classes,
    )

    mask_in_channels = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        mask_in_channels,
        256,
        num_classes,
    )
    return model
