Package: B2 review50 v5 (2026-09-23)
Review split: gold_dev; original source split: train. Never train on this review set.
50 reports / 100 original images / 300 frozen B1 candidate PNG masks.
B1 checkpoint SHA256: ae38e954968181a8e772ad5e0e3f8bda414849be34ed882527c16b84731e6720

Offline file:// package. Report labels remain under gold_lesions[].slots; distinct image-grounded labels under medical_review.visual[lesion_id].slots and image_reviews. Normalized XYXY boxes use fractions of the original image dimensions. B1 masks are model candidates, not ground truth. UI displays Chinese options but JSON value codes are English. Original preannotation and AI assist provenance is retained for audit; do not treat it as a medical verification.

After collecting an export, validate package_id, report/image IDs, status and image hashes against PACKAGE_MANIFEST.json, then adjudicate before importing downstream. Importing directly into the old V4 importer may silently discard medical_review.visual; update the downstream importer first. Never overwrite source annotations.
