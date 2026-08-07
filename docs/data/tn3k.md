# TN3K data protocol

## Source and provenance

- Official project: https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation
- Official Google Drive archive was used for the local copy.
- Local archive SHA-256: `0ba1770076dab01b1f8fd661a227d80982168bc433de61c80fd266427b20cf60`.
- The archive checksum above is a local provenance fingerprint, not an
  author-published checksum.
- Raw public data is stored outside Git and must remain immutable.

The TN3K subset contains 2,879 train/validation images and 614 test images,
with one paired nodule mask per image. The distributed masks and images are
JPEG files.

## Integrity audit

The repository audit checks pair completeness, image/mask dimensions, empty
masks, foreground ratios, and exact image duplicates across train/test.
For the current archive it found no missing pairs, no empty masks, no dimension
mismatches, and no exact train/test image duplicates.

All 3,493 JPEG masks contain non-{0,255} pixels. Across all mask pixels,
1.619643% are non-binary. The observed gray values cluster close to 0 and 255;
there are no pixels in the midrange [32, 223]. Binarizing at thresholds 64 and
192 produces identical masks for all 3,493 samples.

## Mask policy

The project therefore defines the canonical TN3K lesion mask as:

```text
foreground = grayscale_mask >= 128
```

This conversion happens in the dataset adapter and never modifies raw files.

The upstream TN3K loader divides a mask by its maximum and then casts it to
uint8. For these JPEG masks that effectively retains only pixels at the maximum
gray value. In our audit, the upstream-equivalent mask versus the canonical
threshold-128 mask had Dice min/median/max of 0.603175/0.944974/0.993356 and a
median foreground-area difference of 11.646018%. We therefore treat the
upstream preprocessing as an `official_legacy` reproduction protocol, not as
the canonical preprocessing for the lesion-grounded model.

## Detection target policy

- Each distributed TN3K mask is treated as one lesion instance.
- The instance bounding box is derived from the complete binary mask.
- Boxes use half-open XYXY pixel boundaries: `[x_min, y_min, x_max+1, y_max+1]`.
- Images are returned at native spatial resolution.
- Resizing and augmentation are intentionally deferred to the training/model
  pipeline so small-lesion behavior remains explicit and testable.
- Official fold JSON files select train/validation samples by indices into the
  numerically sorted `trainval-image` filenames, matching the upstream loader.
