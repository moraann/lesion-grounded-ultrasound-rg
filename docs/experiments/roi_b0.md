# ROI B0: Mask R-CNN R50-FPN on TN3K

## Purpose

B0 establishes a reproducible lower bound for automatic lesion proposal and
segmentation before introducing the query-based B1 model. Its inference output
already matches the downstream lesion-grounded pipeline contract: ranked lesion
scores, boxes, masks, and Top-K candidate ROIs.

## Protocol

- Dataset: TN3K.
- Split: official fold0 train/validation; the official 614-image test split is
  reserved for final evaluation only.
- Training mask: grayscale JPEG mask thresholded at 128 according to the
  repository TN3K data protocol.
- Model: COCO-pretrained TorchVision Mask R-CNN ResNet-50-FPN.
- Classes: background + thyroid nodule.
- Model resize: aspect-ratio preserving, `min_size=512`, `max_size=1024`.
- Augmentation: random horizontal flip with probability 0.5.
- Optimizer: SGD, LR 0.005, momentum 0.9, weight decay 0.0005.
- Schedule: 20 epochs, LR multiplied by 0.1 after epochs 12 and 16.
- Mixed precision: enabled.
- Distributed training: PyTorch DDP over 2 GPUs, batch size 2 per GPU by
  default (global batch size 4).
- Seed: 42.
- Best checkpoint selection: validation Top-1 mask Dice.

## ROI metrics

- Top-1 box IoU.
- Recall@1/3/5 with box IoU >= 0.5.
- Top-1 mask Dice and mask IoU.
- Predictions per image at score >= 0.5.
- False-positive candidates per image at score >= 0.5.

TN3K contains positive nodule images, so false-positive performance on truly
normal ultrasound images cannot be established from TN3K alone. That limitation
must remain explicit when interpreting B0.

## Run policy

Use validation only for checkpoint selection and model-development decisions.
Do not inspect the official test metrics until B0 hyperparameters are frozen.
Every run directory records configuration, Git SHA, epoch metrics, `best.pt`,
and `last.pt`.
