#!/usr/bin/env bash
# Incremental unified evaluation for whatever arms have finished (2021 all phases + 2022 00Z), then baseline_audit + summary.
# Usage: GPU=2 DIAG=1 scripts/obs_time_eval_incremental.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
GPU="${GPU:-2}"; DIAG="${DIAG:-}"; [ -n "$DIAG" ] && DIAG="--diagnostics"
LOG="outputs/obs_time_pilot/evaluation/incremental_$(date +%Y%m%dT%H%M).log"
for year in 2021 2022; do
  stride=$([ "$year" = "2021" ] && echo 1 || echo 4)
  nice -n 19 env CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python scripts/eval_obs_time.py --gpu "$GPU" --year "$year" --stride "$stride" $DIAG >> "$LOG" 2>&1
done
.venv/bin/python scripts/obs_time_pilot.py audit-baseline > outputs/obs_time_pilot/baseline_audit/audit_baseline_latest.log 2>&1
.venv/bin/python scripts/summarize_obs_time.py >> "$LOG" 2>&1
echo "INCREMENTAL_EVAL_DONE $(date)" >> "$LOG"
