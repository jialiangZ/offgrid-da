#!/usr/bin/env bash
# Research V2 · R1b · B3 — launch one formal arm in tmux (plan §4): GPU 2 / 3 only, one card per process, log + exit code captured.
#
#   OFFGRID_DA_R1B_RUN_ID=<run id> bash scripts/research_v2_r1b_launch_b3.sh META 42 2
#   OFFGRID_DA_R1B_RUN_ID=<run id> bash scripts/research_v2_r1b_launch_b3.sh REAL 42 3
#
# A same-seed REAL/META pair runs in parallel on GPU 2 / 3 (identical init SHA, sample order, files); the s43 pair only after the s42
# pair is verified (state B3_META+REAL_s43).  Resume: append "resume"; end-of-run checks only: append "final-only".
set -euo pipefail
MODE="${1:?mode META|REAL}"; SEED="${2:?seed 42|43}"; GPU="${3:?physical GPU index 2|3}"; EXTRA="${4:-}"
cd "$(dirname "$0")/.."
export OFFGRID_DA_R1B_RUN_ID="${OFFGRID_DA_R1B_RUN_ID:?set OFFGRID_DA_R1B_RUN_ID}"
export OFFGRID_DA_R1B_PROFILE=1                                                      # per-part step timing in training.jsonl (diagnostics only)
SESSION="r1b_b3_${MODE}_s${SEED}"; LOG="outputs/research_v2_r1b/${OFFGRID_DA_R1B_RUN_ID}/logs/b3_${MODE}_s${SEED}.log"
if tmux has-session -t "$SESSION" 2>/dev/null; then echo "session $SESSION exists — refusing a duplicate launch"; exit 2; fi
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F', ' -v g="$GPU" '$1==g { if ($2+0 > 2000) { print "GPU " g " busy (" $2 " MiB) — refusing"; exit 3 } }'
tmux new-session -d -s "$SESSION" "cd '$PWD' && export OFFGRID_DA_R1B_RUN_ID='$OFFGRID_DA_R1B_RUN_ID' OFFGRID_DA_R1B_PROFILE=1 && set -o pipefail && echo \"# $(date -u +%Y-%m-%dT%H:%M:%SZ) HEAD=$(git rev-parse HEAD) CUDA_VISIBLE_DEVICES=$GPU cmd=research_v2_r1b_train.py run --mode $MODE --seed $SEED $EXTRA\" > '$LOG' && CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python scripts/research_v2_r1b_train.py run --mode $MODE --seed $SEED $EXTRA 2>&1 | tee -a '$LOG'; echo EXIT=\$? >> '$LOG'"
echo "launched $SESSION on GPU $GPU (log $LOG)"
