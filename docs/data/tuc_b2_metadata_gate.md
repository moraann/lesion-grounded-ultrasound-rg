# B2 TUC metadata gate — PATCH2

This patch handles the actual Stanford TUC layout observed on 2026-08-08:

- `dataset.hdf5` is a flat, frame-level PyTables container.
- It contains `annot_id`, `frame_num`, `image`, and `mask` only.
- Clinical labels are expected in the separate 192-row Redivis `metadata` table.

The gate never invents labels from filenames or risk categories. It builds the cine
index, checks image/mask alignment, profiles the metadata table, ranks possible join
keys, and reports whether B2 clinical-slot training can proceed.

The observed `ti_rads_*` fields store ACR point contributions rather than the full
descriptor lexicon. In particular, the release collapses some clinical meanings and
does not preserve echogenic foci as a multi-hot vector. See
`config/tuc_source_schema_v0.2.yaml` for the allowed targets.

Run `scripts/run_b2_metadata_gate.sh` as described in `START_HERE.md`.
