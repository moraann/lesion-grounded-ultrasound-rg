#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 DATASET_HDF5 METADATA_CSV REPO_ROOT" >&2
  exit 64
fi

hdf5_path="$1"
metadata_path="$2"
repo_root="$3"
patch_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="$repo_root/outputs/b2_tuc_metadata_gate"

cd "$repo_root"
mkdir -p "$output_dir"

if [[ ! -f "$hdf5_path" ]]; then
  echo "Missing HDF5: $hdf5_path" >&2
  exit 66
fi
if [[ ! -f "$metadata_path" ]]; then
  echo "Missing the separate 192-row metadata CSV: $metadata_path" >&2
  echo "Download the Redivis metadata table; do not re-download dataset.hdf5." >&2
  exit 67
fi

export PYTHONPATH="$patch_root/src:$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"

python -m pytest -q "$patch_root/tests/data/test_tuc.py"
python "$patch_root/scripts/audit_tuc_b2_metadata.py" \
  --hdf5 "$hdf5_path" \
  --metadata "$metadata_path" \
  --output-dir "$output_dir"

echo "Gate output: $output_dir/b2_tuc_metadata_gate_bundle.zip"
