#!/usr/bin/env bash
# Wait until the Step 8.5 Tiny queue (GPU 2) has finished its Tiny-only plan, then (a) start the second obs_time queue on
# GPU 2 (it claims the next unclaimed M1/L6/H6 run), and (b) run the unified per-cycle evaluation for the arms that became
# available (NC30/DA30 s43) at low priority on GPU 2.  Launched once with nohup on 2026-12-13; idempotent.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOG="$ROOT/outputs/obs_time_pilot/logs/gpu2_followup.log"
echo "$(date) waiting for offgrid-step8-5-scaling to finish" >> "$LOG"
while systemctl --user is-active --quiet offgrid-step8-5-scaling.service; do sleep 300; done
echo "$(date) step8.5 tiny queue finished; starting obs_time queue on GPU 2" >> "$LOG"
GPU=2 scripts/launch_obs_time.sh start >> "$LOG" 2>&1
sleep 120
# evaluations (incremental: only groups/cycles missing are computed) at low priority, concurrently with training
for year in 2021 2022; do
  stride=$([ "$year" = "2021" ] && echo 1 || echo 4)
  nice -n 19 env CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/eval_obs_time.py --gpu 2 --year "$year" --stride "$stride" >> "$ROOT/outputs/obs_time_pilot/evaluation/eval_${year}_gpu2.log" 2>&1
done
.venv/bin/python scripts/obs_time_pilot.py audit-baseline > "$ROOT/outputs/obs_time_pilot/baseline_audit/audit_baseline_run3.log" 2>&1
echo "$(date) GPU2 follow-up done" >> "$LOG"
