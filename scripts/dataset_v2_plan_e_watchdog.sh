#!/bin/bash
# Plan E watchdog — runs as a systemd --user unit (linger enabled) so it survives chat-session loss / tmux-server loss.
# Keeps the resumable tmux loops alive while the NC decade is incomplete, in order:
#   downloader (plan_e_dl)      frames + ERA5, 2008-01 … 2017-12           — started immediately
#   D5.0 pilot (plan_e_d50)     2008-01 month pilot + drills + acceptance  — started once the 2008-01 frames are downloaded
#   processor (plan_e_proc)     2008-02 … 2017-12                           — started only after d50/acceptance.json says pass
# A STOP file in the run directory pauses everything (paused tasks stay paused).  Exits when all 120 months are published.
set -u
REPO=/home/user/ssd/jialiang/Projects/offgrid-da
RUN=${OFFGRID_DA_PLAN_E_RUN_DIR:-$REPO/outputs/dataset_v2_plan_e/20261221}
LOG=$RUN/logs/watchdog.log
PY=$REPO/.venv/bin/python
mkdir -p "$RUN/logs"
say(){ echo "[$(date '+%F %T')] $*" >> "$LOG"; }
say "watchdog started (pid $$, run $RUN)"
fails_dl=0; fails_proc=0; fails_d50=0
while :; do
  if [ -f "$RUN/STOP" ]; then say "STOP present — paused (sessions left as they are)"; sleep 300; continue; fi
  done_n=$(ls "$RUN"/months/*/PUBLISHED 2>/dev/null | wc -l)
  if [ "$done_n" -ge 120 ]; then say "all 120 months published — exiting"; exit 0; fi
  n_mark=$(ls "$RUN"/frames/*/done_*.json 2>/dev/null | wc -l)
  # ---- downloader
  if ! tmux has-session -t plan_e_dl 2>/dev/null; then
    if [ "$n_mark" -lt 120 ] && [ ! -f "$RUN/BLOCKED_DOWNLOAD" ]; then
      if [ "$fails_dl" -ge 5 ]; then say "downloader failed $fails_dl times in a row without progress — BLOCKED_DOWNLOAD written, not restarting"; touch "$RUN/BLOCKED_DOWNLOAD";
      else say "(re)start downloader (markers=$n_mark)"; tmux new-session -d -s plan_e_dl "cd $REPO && $PY scripts/dataset_v2_plan_e.py download-loop >> $RUN/logs/download_loop.log 2>&1; echo EXIT=\$? >> $RUN/logs/download_loop.log"; fi
    fi
  fi
  # ---- D5.0 pilot
  if [ -f "$RUN/frames/2008/done_2008-01.json" ] && [ ! -f "$RUN/d50/acceptance.json" ]; then
    if ! tmux has-session -t plan_e_d50 2>/dev/null; then
      if [ "$fails_d50" -ge 3 ] 2>/dev/null; then say "D5.0 pilot failed 3 times — BLOCKED_D50 written"; touch "$RUN/BLOCKED_D50";
      else say "(re)start D5.0 pilot"; fails_d50=$((${fails_d50:-0}+1)); tmux new-session -d -s plan_e_d50 "cd $REPO && $PY scripts/dataset_v2_plan_e.py d50 --gpu 3 >> $RUN/logs/d50_driver.log 2>&1; echo EXIT=\$? >> $RUN/logs/d50_driver.log"; fi
    fi
  fi
  # ---- processor (only after the D5.0 acceptance)
  if [ -f "$RUN/d50/acceptance.json" ] && $PY -c "import json,sys; d=json.load(open('$RUN/d50/acceptance.json')); sys.exit(0 if d.get('pass') else 1)" 2>/dev/null; then
    if ! tmux has-session -t plan_e_proc 2>/dev/null; then
      if [ "$done_n" -lt 120 ] && [ ! -f "$RUN/BLOCKED_PROCESS" ]; then
        if [ "$fails_proc" -ge 5 ]; then say "processor failed $fails_proc times in a row without progress — BLOCKED_PROCESS written"; touch "$RUN/BLOCKED_PROCESS";
        else say "(re)start processor (published=$done_n)"; tmux new-session -d -s plan_e_proc "cd $REPO && $PY scripts/dataset_v2_plan_e.py process-loop --from 2008-02 >> $RUN/logs/process_loop.log 2>&1; echo EXIT=\$? >> $RUN/logs/process_loop.log"; fi
      fi
    fi
  fi
  sleep 300
  # progress bookkeeping for the crash-loop guard
  n_mark2=$(ls "$RUN"/frames/*/done_*.json 2>/dev/null | wc -l); done_n2=$(ls "$RUN"/months/*/PUBLISHED 2>/dev/null | wc -l)
  if ! tmux has-session -t plan_e_dl 2>/dev/null && [ "$n_mark2" -eq "$n_mark" ] && [ "$n_mark2" -lt 120 ]; then fails_dl=$((fails_dl+1)); else fails_dl=0; fi
  if ! tmux has-session -t plan_e_proc 2>/dev/null && [ -f "$RUN/d50/acceptance.json" ] && [ "$done_n2" -eq "$done_n" ] && [ "$done_n2" -lt 120 ]; then fails_proc=$((fails_proc+1)); else fails_proc=0; fi
done
