#!/usr/bin/env bash
set -euo pipefail

repo="/home/lianyu/projects/lesion-grounded-ultrasound-rg"
hdf5="/home/lianyu/datasets/ultrasound_public/TUC/dataset.hdf5"
metadata="/home/lianyu/datasets/ultrasound_public/TUC/metadata.csv"
fold_manifest="$repo/config/splits/tuc_b2_folds_seed42.json"
weights="/home/lianyu/models/torchvision/resnet34-b627a593.pth"
gate="$repo/outputs/b2_1_tuc_slotquery_v3/preflight"
run_root="$repo/outputs/b2_1_tuc_slotquery_v3"
b1_checkpoint="$(tr -d '\r\n' < "$gate/b1_checkpoint_path.txt")"

source /home/lianyu/miniconda3/etc/profile.d/conda.sh
conda activate usrg-dev
cd "$repo"

train_fold() {
  local fold="$1"
  local gpu="$2"
  local run_dir="$run_root/fold$fold"
  mkdir -p "$run_dir"
  if [[ -f "$run_dir/completed.ok" && -f "$run_dir/best.pt" ]]; then
    echo "fold=$fold already complete"
    return 0
  fi
  local resume_args=()
  if [[ -s "$run_dir/latest.pt" ]]; then
    resume_args=(--resume "$run_dir/latest.pt")
  fi
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$repo/src" \
    python scripts/train_b2_oracle_v3.py \
      --hdf5 "$hdf5" \
      --metadata "$metadata" \
      --fold-manifest "$fold_manifest" \
      --backbone-weights "$weights" \
      --upstream-b1-checkpoint "$b1_checkpoint" \
      --output-dir "$run_dir" \
      --fold "$fold" \
      --epochs 50 --min-epochs 25 --patience 12 \
      --batch-size 8 --workers 4 --frames 16 --crop-size 224 \
      --lr 1.5e-4 --weight-decay 5e-2 --label-smoothing 0.05 \
      --ema-decay 0.995 --eval-views 3 --precision bf16 \
      "${resume_args[@]}" \
      >> "$run_dir/console.log" 2>&1
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$repo/src" \
    python scripts/eval_b2_oracle_v3.py \
      --hdf5 "$hdf5" \
      --metadata "$metadata" \
      --fold-manifest "$fold_manifest" \
      --checkpoint "$run_dir/best.pt" \
      --output "$run_dir/heldout_eval.json" \
      --batch-size 8 --workers 4 \
      >> "$run_dir/console.log" 2>&1
  date --iso-8601=seconds > "$run_dir/completed.ok"
}

echo "stage=fold0 start=$(date --iso-8601=seconds)"
train_fold 0 0
PYTHONPATH="$repo/src" python scripts/audit_fold0_v3.py \
  --run-dir "$run_root/fold0" --output "$run_root/fold0_gate.json"

echo "stage=folds1_2 start=$(date --iso-8601=seconds)"
train_fold 1 0 & pid1=$!
train_fold 2 1 & pid2=$!
status=0
wait "$pid1" || status=1
wait "$pid2" || status=1
if [[ "$status" -ne 0 ]]; then
  echo "folds1_2 failed" >&2
  exit 1
fi

echo "stage=folds3_4 start=$(date --iso-8601=seconds)"
train_fold 3 0 & pid3=$!
train_fold 4 1 & pid4=$!
status=0
wait "$pid3" || status=1
wait "$pid4" || status=1
if [[ "$status" -ne 0 ]]; then
  echo "folds3_4 failed" >&2
  exit 1
fi

PYTHONPATH="$repo/src" python scripts/summarize_b2_oof_v3.py \
  --run-root "$run_root" --output "$run_root/oof_summary.json" --bootstrap 2000
date --iso-8601=seconds > "$run_root/pipeline_completed.ok"
echo "B2_1_V3_PIPELINE=COMPLETE"
