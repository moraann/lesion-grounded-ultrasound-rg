# B2 Medical Review Platform V5

## Purpose

V5 is the physician-facing review application adopted for the 50-case B2 evaluation package delivered on September 23, 2026. It separates report evidence from image-grounded verification so that a report extractor cannot be mistaken for an image annotation.

## What belongs in Git

This GitHub repository is public. Commit the reusable browser source, packaging code, validation scripts, and documentation. Do not commit the physician package or any extracted review result. The package contains original ultrasound images, derived B1 ROI masks, and case-level annotations.

## Review data model

The initial AI preannotation is embedded in `review_data.js` and is loaded automatically when the package opens. Physicians do not import the AI JSON manually.

`gold_lesions[].slots` stores the report-side result:

- `status`: `present`, `absent`, `uncertain`, `not_mentioned`, or another report-side state.
- `value`: English controlled code.
- `source_span`: a continuous substring copied from the report when the status is explicit.

`medical_review.visual[lesion_id].image_reviews` stores image linkage:

- `target_status`: whether the target lesion is shown in the current image.
- `modality`: for example `b_mode` or `cdfi`.
- `b1_candidate`: candidate rank or `none`.
- `correction_box_xyxy_norm`: optional physician rectangle in normalized `[x1, y1, x2, y2]` coordinates.

`medical_review.visual[lesion_id].slots` stores image-grounded slot review:

- visual status and English controlled value;
- supporting image IDs;
- optional slot evidence rectangle;
- no automatic copy from the report-side value.

## Physician workflow

1. Open the extracted package with `START_REVIEW.bat` on Windows or `START_REVIEW.command` on macOS.
2. Review the report-side AI preannotation and repair any incorrect value or source span.
3. Review each image, modality, lesion visibility, and B1 candidate.
4. Review the eight visual slots independently. Use `not assessable` or `not acquired` when the image cannot support a reliable judgment.
5. Mark a case as discussion when image-to-lesion correspondence is uncertain.
6. Let the browser autosave, then export a JSON backup at the end of every session.

Autosave is local to the same browser profile and package ID. It is not a substitute for exporting the review JSON before changing computers, browsers, or browser storage.

## Controlled values

The UI displays Chinese labels. Exported values remain English codes so downstream code can use a stable schema. `echogenic_foci` is multi-select and treats `none` as mutually exclusive with the positive findings. Vascularity should be judged from a confirmed CDFI image.

## Validation

Before downstream use, verify:

- package ID and record count;
- report, lesion, and image IDs;
- original image SHA256 values;
- controlled-value membership;
- continuous report source spans;
- image review status and supporting image IDs;
- absence of patient-identifying data in logs or repository commits.

The physician export must be adjudicated before it is used as a training target.

## Reproducibility and limitations

The packaging entry point is `scripts/build_b2_review_v5.py`. The frozen B1 candidate exporter is `scripts/export_b2_review50_roi.py` and requires the separate GPU research environment, checkpoint, and approved image access. Neither a model checkpoint nor physician case data is stored in Git.

The V5 result schema includes `medical_review.visual`, which older V4 result importers may ignore. Do not feed the returned JSON into a V4 importer without explicitly validating and mapping this field.
