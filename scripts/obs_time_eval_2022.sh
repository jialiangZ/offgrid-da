#!/usr/bin/env bash
# 2022 daily-00Z unified evaluation (incremental) + baseline_audit rebuild.  Usage: GPU=3 scripts/obs_time_eval_2022.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
GPU="${GPU:-3}"; DIAG="${DIAG:-}"; [ -n "$DIAG" ] && DIAG="--diagnostics"
nice -n 19 env CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python scripts/eval_obs_time.py --gpu "$GPU" --year 2022 $DIAG > "outputs/obs_time_pilot/evaluation/eval_2022_gpu${GPU}.log" 2>&1
.venv/bin/python scripts/obs_time_pilot.py audit-baseline > outputs/obs_time_pilot/baseline_audit/audit_baseline_latest.log 2>&1
echo "EVAL2022_DONE $(date)" >> "outputs/obs_time_pilot/evaluation/eval_2022_gpu${GPU}.log"
