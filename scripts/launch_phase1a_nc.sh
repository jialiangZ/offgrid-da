#!/usr/bin/env bash
# Phase 1A (phase1a_nc_selection) launcher — every job longer than a few minutes runs inside a tmux session (AGENTS.md §长作业),
# one training process per physical GPU, only GPU 2 / 3 (never 0 / 1), CUDA_VISIBLE_DEVICES pinned per process and verified by UUID
# inside the trainer (scripts/phase1a_nc_lib.device_guard).  The driver of the formal queue uses no GPU itself.
#
#   scripts/launch_phase1a_nc.sh preflight [gpu]        # data / signature / parameter checks + legacy Tiny NC30 anchor (GPU)
#   scripts/launch_phase1a_nc.sh cache [workers]        # build + verify the compact float32 cache (CPU + HDD readers, no GPU)
#   scripts/launch_phase1a_nc.sh smoke <gpu>            # 32 warm-up + 128 timed + 8-sample short fit for the four arms (serial on one GPU)
#   scripts/launch_phase1a_nc.sh profile <gpu>          # loader I/O probes (1 / 2 processes), validation throughput, budget
#   scripts/launch_phase1a_nc.sh queue [gpu gpu]        # formal: four s42 arms → stage-1 selection → s43 finalists → eval → latency → decide → report
#   scripts/launch_phase1a_nc.sh status | log <task> [N] | kill <task>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/outputs/phase1a_nc_selection/20261219"
LOGS="$OUT/logs"
mkdir -p "$LOGS"
STAMP="$(date +%Y%m%dT%H%M%S)"

session() {  # name, gpu env, command...
  local name="$1"; shift
  local gpu="$1"; shift
  if tmux has-session -t "$name" 2>/dev/null; then echo "tmux session $name already exists (scripts/launch_phase1a_nc.sh log $name)"; exit 1; fi
  local log="$LOGS/${name}_${STAMP}.log"
  # shellcheck disable=SC2068
  tmux new-session -d -s "$name" "cd '$ROOT' && set -o pipefail && CUDA_VISIBLE_DEVICES='$gpu' $* 2>&1 | tee '$log'; rc=\$?; echo \"EXIT_CODE=\$rc \$(date -Is)\" | tee -a '$log'; echo \"\$rc\" > '$LOGS/${name}_${STAMP}.rc'"
  sleep 2
  echo "tmux session: $name | CUDA_VISIBLE_DEVICES='$gpu' | log: $log"
  tmux ls | grep "$name" || true
}

case "${1:-status}" in
  preflight) session "phase1a_preflight" "${2:-2}" "$PY -u scripts/run_phase1a_nc.py --stage preflight --gpu ${2:-2}" ;;
  cache)     session "phase1a_cache" "" "$PY -u scripts/run_phase1a_nc.py --stage cache --workers ${2:-8}" ;;
  smoke)     session "phase1a_smoke" "${2:-3}" "$PY -u scripts/run_phase1a_nc.py --stage smoke --gpu ${2:-3} --use-cache --arm T && $PY -u scripts/run_phase1a_nc.py --stage smoke --gpu ${2:-3} --use-cache --arm S && $PY -u scripts/run_phase1a_nc.py --stage smoke --gpu ${2:-3} --use-cache --arm A && $PY -u scripts/run_phase1a_nc.py --stage smoke --gpu ${2:-3} --use-cache --arm P" ;;
  profile)   session "phase1a_profile" "${2:-2}" "$PY -u scripts/run_phase1a_nc.py --stage profile --gpu ${2:-2} --use-cache" ;;
  queue)     g="${*:2}"; session "phase1a_queue" "" "$PY -u scripts/run_phase1a_nc.py --stage queue --gpus ${g:-2 3}" ;;
  status)
    echo "tmux:"; tmux ls 2>/dev/null | grep phase1a || echo "  (no phase1a session)"
    echo "gpu:"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    "$PY" "$ROOT/scripts/run_phase1a_nc.py" --stage status | head -120 ;;
  log) f=$(ls -t "$LOGS"/phase1a_"${2:-queue}"_*.log 2>/dev/null | head -1); [ -n "$f" ] && tail -n "${3:-40}" "$f" || echo "no log for $2" ;;
  kill) tmux kill-session -t "phase1a_$2" && echo "killed phase1a_$2 (arms resume from last.pt)" ;;
  *) echo "usage: $0 {preflight [gpu]|cache [workers]|smoke <gpu>|profile <gpu>|queue [gpu gpu]|status|log <task> [N]|kill <task>}"; exit 2 ;;
esac
