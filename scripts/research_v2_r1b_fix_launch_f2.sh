#!/usr/bin/env bash
# Research V2 · R1b-fix · F2 — launch the single-seed REAL s42 retraining in tmux (plan §4; GPU_FINAL_EXECUTION_PLAN resume_03): GPU 2 / 3 only,
# under the consistency gate (launch_guarded.py refuses to start without a PASS record valid for the current tree — with the pinned-GPU bench
# evidence bound in), with an outer wall-clock watchdog (timeout) backing the in-process budget watchdog.
#
#   OFFGRID_DA_R1B_RUN_ID=<run id> OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix bash scripts/research_v2_r1b_fix_launch_f2.sh 3 [resume|final-only]
#
# From the ORIGINAL seed-42 initial values (never a warm start), same epoch order as the original arms; F2 ≤ 16,200 GPU·s in the resume_02/03 allowance.
set -euo pipefail
GPU="${1:?physical GPU index 2|3}"; EXTRA="${2:-}"
cd "$(dirname "$0")/.."
export OFFGRID_DA_R1B_RUN_ID="${OFFGRID_DA_R1B_RUN_ID:?set OFFGRID_DA_R1B_RUN_ID}"; export OFFGRID_DA_R1B_HDD_ROOT="${OFFGRID_DA_R1B_HDD_ROOT:-/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix}"
export OFFGRID_DA_R1B_PROFILE=1
PY="$PWD/.venv/bin/python"; GUARD="$PWD/scripts/launch_guarded.py"
SESSION="r1bfix_r3_f2_real_s42"; LOG="outputs/research_v2_r1b_fix/${OFFGRID_DA_R1B_RUN_ID}/logs/f2_REAL_s42_fix_resume_03.log"
WALL_LIMIT=$((16200 + 600))                                                                            # F2 cap 16,200 s + 10 min for the safe exit / final checks / result writing (ledgered exactly by the process)
if tmux has-session -t "$SESSION" 2>/dev/null; then echo "session $SESSION exists — refusing a duplicate launch"; exit 2; fi
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F', ' -v g="$GPU" '$1==g { if ($2+0 > 2000) { print "GPU " g " busy (" $2 " MiB) — refusing"; exit 3 } }'
tmux new-session -d -s "$SESSION" "cd '$PWD' && export OFFGRID_DA_R1B_RUN_ID='$OFFGRID_DA_R1B_RUN_ID' OFFGRID_DA_R1B_HDD_ROOT='$OFFGRID_DA_R1B_HDD_ROOT' OFFGRID_DA_R1B_PROFILE=1 && set -o pipefail && echo \"# \$(date -u +%Y-%m-%dT%H:%M:%SZ) HEAD=\$(git rev-parse HEAD) CUDA_VISIBLE_DEVICES=$GPU cmd=research_v2_r1b_fix_train.py run $EXTRA resume_03 launch_guarded outer_timeout=${WALL_LIMIT}s\" > '$LOG' && timeout --signal=TERM --kill-after=60 $WALL_LIMIT $PY '$GUARD' --id research_v2_r1b_fix_resume_03_f2_real_s42 --gpu $GPU -- $PY scripts/research_v2_r1b_fix_train.py run $EXTRA 2>&1 | tee -a '$LOG'; echo EXIT=\$? >> '$LOG'"
echo "launched $SESSION on GPU $GPU (log $LOG)"
