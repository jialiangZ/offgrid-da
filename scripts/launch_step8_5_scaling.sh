#!/usr/bin/env bash
# Launch / stop / inspect the Step 8.5 training queue as a systemd *user* transient service.
#
#   scripts/launch_step8_5_scaling.sh start [phase]   # phase: all (default) | main | d
#   scripts/launch_step8_5_scaling.sh stop
#   scripts/launch_step8_5_scaling.sh status
#   scripts/launch_step8_5_scaling.sh log [N]
#
# Why a service (same reasoning as scripts/prepare_data_1p5.sh): a long job started from the VS Code
# tunnel terminal lives in the tunnel's cgroup and is killed when the tunnel restarts; the service has
# its own MemoryMax so an OOM only kills this queue; CPU is pinned to node 1 (cores 64-127, the node of
# GPU 2/3); Nice=15 on a shared machine.  The queue runs ONE GPU (default 2: GPU=... to override) and
# is resumable: each arm continues from its own last.pt when the signature matches.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT=offgrid-step8-5-scaling
PY="$ROOT/.venv/bin/python"
GPU="${GPU:-2}"
PHASE="${2:-all}"
MEMORY_MAX="${MEMORY_MAX:-64G}"
MEMORY_HIGH="${MEMORY_HIGH:-56G}"
CPUSET="${CPUSET:-64-127}"
OUT="$ROOT/outputs/step8_5_scaling_da12"
LOG="$OUT/logs/queue_driver.log"

case "${1:-status}" in
  start)
    if systemctl --user is-active --quiet "$UNIT.service"; then echo "$UNIT is already running"; exit 0; fi
    if systemctl --user is-active --quiet offgrid-data-prep-1p5.service; then echo "data-prep service is active; do not run both"; exit 1; fi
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
        taskset -c "$CPUSET" "$PY" -u "$ROOT/scripts/run_step8_5_scaling.py" --stage queue --gpu "$GPU" --phase "$PHASE"
    # the queue sets CUDA_VISIBLE_DEVICES=<physical index> for every arm (same value as the service env)
    sleep 5
    systemctl --user show "$UNIT.service" -p ActiveState -p MemoryMax -p MainPID --no-pager | tr '\n' ' '; echo
    echo "driver log: $LOG   (scripts/launch_step8_5_scaling.sh status)"
    ;;
  stop)
    systemctl --user stop "$UNIT.service" && echo "$UNIT stopped (arms resume from last.pt on next start)"
    ;;
  status)
    echo "service: $(systemctl --user is-active "$UNIT.service" 2>/dev/null) | MainPID: $(systemctl --user show "$UNIT.service" -p MainPID --value 2>/dev/null)"
    "$PY" "$ROOT/scripts/run_step8_5_scaling.py" --stage status | head -80
    ;;
  log)
    tail -n "${2:-40}" "$LOG" 2>/dev/null || echo "no driver log yet"
    ;;
  *)
    echo "usage: $0 {start [all|main|d]|stop|status|log [N]}"; exit 2;;
esac
