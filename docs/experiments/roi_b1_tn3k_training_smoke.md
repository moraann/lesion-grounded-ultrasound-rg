# B1.1a TN3K Training-Step Smoke

## Purpose

B1.1a is the first supervised TN3K step for query-based ROI learning. It does
not benchmark accuracy. It confirms that the merged B1.0 query interface can
be trained end-to-end with the canonical TN3K masks before DDP is introduced.

## Target semantics

- TN3K background pixels: instance id `0`, ignored by the image processor.
- TN3K lesion instances: instance ids `1..N`.
- Every lesion instance maps to semantic class id `0` (`thyroid_nodule`).
- Mask2Former class output therefore has two channels: lesion class `0` and
  the built-in no-object/null class.
- Raw JPEG masks remain untouched; the existing TN3K dataset adapter provides
  the canonical thresholded binary masks.

## Weight initialization

The Swin backbone, pixel decoder, transformer decoder and mask predictor are
loaded from the locally verified COCO instance checkpoint. Only the COCO class
prediction layer is allowed to have a shape mismatch and is reinitialized for
the one-class TN3K task.

## Acceptance criteria

1. All repository tests and Ruff remain green.
2. Exactly one foreground class plus no-object is produced (`C+1=2`).
3. The TN3K target is encoded as class label `0` with a non-empty mask.
4. Mask2Former returns a finite supervised loss.
5. AMP backward produces a finite gradient norm and one AdamW step completes.
6. Query/mask/token axes stay aligned after changing the classification head.
7. Peak allocated GPU memory is recorded for B1.1b DDP batch-size selection.

The official TN3K test split remains untouched.
