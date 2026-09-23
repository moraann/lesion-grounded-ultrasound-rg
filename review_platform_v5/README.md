# B2 Review Platform V5

This directory contains the reusable browser application source. It does not contain case data.

## Required package data

Place a generated `review_data.js` beside `index.html` with this shape:

```javascript
window.B2_REVIEW_PACKAGE = {
  package_id: "B2R-...",
  records: []
};
```

Each record must contain the report text, two or more image entries with safe relative paths, and one or more `gold_lesions`. The application initializes `medical_review` fields without overwriting the report preannotation.

## Operating rules

The application is intended for an offline, extracted package. The physician should review report evidence first, then review each image independently. B1 candidate masks are review aids. A physician may select a candidate, mark it as missed, or draw a normalized correction box.

The application writes progress to browser `localStorage` under the package ID. Export the review JSON at the end of each session. Import is for restoring an exported backup, not for loading the initial AI preannotation.

See the repository root README and `docs/b2r/B2_MEDICAL_REVIEW_PLATFORM_V5.md` for the data contract and privacy requirements.

This source reflects the shipped offline V5 platform. The newer V2 physician guidance document describes a Python service in some steps; those instructions refer to a different startup workflow and do **not** apply to this V5 package. Follow the `README_DOCTOR.txt` shipped with the package.
