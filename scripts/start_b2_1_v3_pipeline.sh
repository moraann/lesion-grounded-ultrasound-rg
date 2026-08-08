#!/usr/bin/env bash
set -euo pipefail

repo="/home/lianyu/projects/lesion-grounded-ultrasound-rg"
run_root="$repo/outputs/b2_1_tuc_slotquery_v3"
mkdir -p "$run_root"
pid_file="$run_root/supervisor.pid"
if [[ -s "$pid_file" ]] && kill -0 "$(tr -d '\r\n' < "$pid_file")" 2>/dev/null; then
  echo "B2_1_V3_PIPELINE=ALREADY_RUNNING"
  echo "PID=$(tr -d '\r\n' < "$pid_file")"
  exit 0
fi
nohup bash "$repo/scripts/b2_1_v3_pipeline_worker.sh" \
  > "$run_root/supervisor.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$pid_file"
sleep 5
if ! kill -0 "$pid" 2>/dev/null; then
  tail -n 120 "$run_root/supervisor.log"
  exit 1
fi
echo "B2_1_V3_PREFLIGHT=PASS"
echo "B2_1_V3_PIPELINE=RUNNING"
echo "PID=$pid"
echo "LOG=$run_root/supervisor.log"
