# Lesion-Grounded Ultrasound Report Generation

This public research repository contains the B1 lesion-region pipeline and the B2 report-slot review workflow for thyroid ultrasound. Do not place case data or physician exports in Git.

## B2 Medical Review Platform V5

The adopted V5 platform is in [`review_platform_v5/`](review_platform_v5/). It is an offline browser application whose review package contains:

- AI-preannotated report slots, retained as report evidence rather than medical truth.
- Original examination images and frozen B1 candidate ROI masks.
- Separate image-grounded review fields for lesion visibility, modality, slot values, supporting images, and optional normalized bounding boxes.
- Chinese labels for clinicians and English codes in exported JSON.
- Local browser autosave, explicit backup import/export, and a per-case discussion state.

The 50-case physician package is intentionally excluded from Git. It contains original medical images, derived ROI masks, and case-level review data. The package should be transferred through the approved project channel and kept out of ordinary repository history.

## Local Platform Source

The source directory expects a generated `review_data.js` next to `index.html`:

```text
review_platform_v5/
  index.html
  app.js
  styles.css
  review_data.js       # generated package data, not committed
  START_REVIEW.bat
  START_REVIEW.command
```

On Windows, double-click `START_REVIEW.bat`. The script opens the local HTML file directly; no Python service, network access, or AI key is required for physician review.

To build a **new** 50-case package from approved local inputs (Python 3 standard library):

```bash
python scripts/build_b2_review_v5.py \
  --preannotation /approved/path/preannotation.json \
  --image-root /approved/path/extracted-image-package \
  --roi-root /approved/path/frozen-b1-roi-export \
  --output-dir /approved/private/path/doctor-review-v5 \
  --zip-path /approved/private/path/doctor-review-v5.zip
```

`--image-root` and `--roi-root` must each contain a `cases/` directory, and `--roi-root` must contain `roi_manifest.json`. The build checks the frozen B1 checkpoint hash, all 100 source image SHA256 values, 300 PNG dimensions, IDs, controlled slot codes, and final archive integrity. Existing output paths are never overwritten. Keep the inputs and resulting package in approved private storage, outside Git.

If only the already-generated preannotation package is available, `--preannotation` may instead point to its `review_data.js`. This parses only the literal JSON assignment and does not evaluate JavaScript.

## Review Contract

Report extraction and image verification are stored independently:

- `gold_lesions[].slots`: report status, English standard value, and continuous source span.
- `medical_review.visual[lesion_id].image_reviews`: per-image visibility, modality, B1 candidate choice, and optional lesion correction box.
- `medical_review.visual[lesion_id].slots`: image-grounded status, value, supporting image IDs, and optional slot evidence box.

B1 ROI masks are suggestions for review. They are never treated as ground truth without physician confirmation.

## Research Hygiene

Do not commit patient data, accession identifiers, physician exports, model checkpoints, local API keys, or generated review packages. Keep the source split and review split documented when exporting results. Review JSON returned by physicians must be validated and adjudicated before downstream training.

## Status

As of September 23, 2026, V5 has been delivered to the physician team for review. This branch records the adopted platform source and its operating contract. Merge to `main` through a review after the returned review JSON is inspected and any required workflow fixes are validated.
