#!/bin/bash
# Plan E (E-v2) D5 serial supervisor — run as a systemd --user unit (outer supervision only; every long stage runs in tmux):
#   systemd-run --user --unit=plan_e_supervisor --property=Restart=on-failure --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 \
#       --property=WorkingDirectory=/home/user/ssd/jialiang/Projects/offgrid-da --setenv=OFFGRID_DA_PLAN_E_RUN_ID=<run_id> \
#       bash scripts/dataset_v2_plan_e_supervisor.sh
# Restart=on-failure + StartLimitBurst bound crash restarts; a normal completion / BLOCKED / refusal exits without restart.
set -u
REPO=/home/user/ssd/jialiang/Projects/offgrid-da
RUN_ID="${OFFGRID_DA_PLAN_E_RUN_ID:-20261221b}"
GPU="${PLAN_E_GPU:-3}"
cd "$REPO" || exit 2
exec .venv/bin/python scripts/dataset_v2_plan_e.py supervisor --run-id "$RUN_ID" --gpu "$GPU"
