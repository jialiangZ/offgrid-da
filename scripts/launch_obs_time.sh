#!/usr/bin/env bash
# Launch / stop / inspect the obs_time M1/L6/H6 training queue as a systemd *user* transient service (one per GPU).
#
#   GPU=3 scripts/launch_obs_time.sh start        # unit offgrid-obs-time-gpu3 (claims unclaimed runs; two GPUs may run in parallel)
#   GPU=3 scripts/launch_obs_time.sh stop         # arms resume from their own last.pt on the next start (signature-checked)
#   GPU=3 scripts/launch_obs_time.sh status
#   GPU=3 scripts/launch_obs_time.sh log [N]
#
# Same operational conventions as scripts/launch_step8_5_scaling.sh (own cgroup/MemoryMax, Nice=15, pinned to the GPU's
# NUMA node, resumable).  Only the three Tiny arms of the obs_time plan are ever started by this script.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU="${GPU:-3}"
UNIT="offgrid-obs-time-gpu${GPU}"
PY="$ROOT/.venv/bin/python"
MEMORY_MAX="${MEMORY_MAX:-100G}"
MEMORY_HIGH="${MEMORY_HIGH:-infinity}"
CPUSET="${CPUSET:-64-127}"
OUT="$ROOT/outputs/obs_time_pilot"
LOG="$OUT/logs/queue_gpu${GPU}.log"

case "${1:-status}" in
  start)
    if systemctl --user is-active --quiet "$UNIT.service"; then echo "$UNIT is already running"; exit 0; fi
    used=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$used" -gt 2000 ]; then echo "GPU $GPU already has ${used} MiB in use by another process; refusing to share"; exit 1; fi
    mkdir -p "$OUT/logs"
    systemctl --user reset-failed "$UNIT.service" 2>/dev/null || true
    systemd-run --user --unit="$UNIT" --collect \
        --property="MemoryMax=$MEMORY_MAX" --property="MemoryHigh=$MEMORY_HIGH" --property=MemorySwapMax=0 \
        --property=Restart=no --property=TimeoutStopSec=90 --property=Nice=15 --property=IOWeight=20 \
        --property="WorkingDirectory=$ROOT" \
        --setenv="CUDA_VISIBLE_DEVICES=$GPU" --setenv=OMP_NUM_THREADS=2 --setenv=MKL_NUM_THREADS=2 \
        --setenv="PYTHONUNBUFFERED=1" \
        taskset -c "$CPUSET" "$PY" -u "$ROOT/scripts/run_obs_time.py" --stage queue --gpu "$GPU"
    sleep 5
    systemctl --user show "$UNIT.service" -p ActiveState -p MemoryMax -p MainPID --no-pager | tr '\n' ' '; echo
    echo "status: GPU=$GPU $0 status | per-arm logs: $OUT/logs/<arm>_s<seed>.log"
    ;;
  stop)
    systemctl --user stop "$UNIT.service" && echo "$UNIT stopped (the arm in progress is terminated; it resumes from last.pt on next start)"
    ;;
  status)
    echo "service: $(systemctl --user is-active "$UNIT.service" 2>/dev/null) | MainPID: $(systemctl --user show "$UNIT.service" -p MainPID --value 2>/dev/null)"
    "$PY" "$ROOT/scripts/run_obs_time.py" --stage status | head -80
    ;;
  log)
    tail -n "${2:-40}" "$LOG" 2>/dev/null || echo "no queue log yet"
    ;;
  *)
    echo "usage: GPU=<n> $0 {start|stop|status|log [N]}"; exit 2;;
esac
