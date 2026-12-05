#!/bin/bash
# Single-flight driver for the traditional DA v1 evaluation.
#
# Design notes (why it looks like this):
#  * Several agents/shells share this machine and this checkout, so more than one
#    copy of this script can be started, and processes get killed externally.
#    A flock on .driver.lock makes the pipeline single-flight: extra copies exit
#    with 75 so the systemd unit retries later and takes over if the leader dies.
#  * Every runner already skips cycles whose per-cycle record exists, so any
#    kill costs at most one cycle and a restart just resumes.
#  * LETKF is the long pole, so it runs first, with 3 shards on GPUs 0-2 (the
#    user's cap is 3 GPUs). The cheap arms run afterwards on one GPU.
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
PY=./.venv/bin/python
GPY=experiments/archesweather-reproduction/geoarches/.venv/bin/python
LOG=outputs/traditional_da_v1
SHARDS=3
say() { echo "$(date -Is) $*" >> $LOG/supervisor.status; }
count() { ls "$1"/cycles 2>/dev/null | wc -l; }
letkf_dir() { echo "$LOG/runs/letkf_$1/letkf_frozen_v1"; }
needs() { [ "$(count "$1")" -lt 1460 ]; }

mkdir -p "$LOG"
exec 9>>"$LOG/.driver.lock"
if ! flock -n 9; then
  echo "$(date -Is) another driver holds .driver.lock; standing by" >> "$LOG/driver.log"
  exit 75
fi

say "driver start (pid $$, shards=$SHARDS)"

run_letkf_year() {
  local year=$1 pids=() rc=0 s
  for s in $(seq 0 $((SHARDS-1))); do
    CUDA_VISIBLE_DEVICES=$s OMP_NUM_THREADS=6 $GPY scripts/traditional_da/run_letkf_ensemble.py \
      --configs $LOG/configs/letkf_frozen_v1.json \
      --out $LOG/runs/letkf_$year --cycles all --year $year --device cuda:0 \
      --batch-size 8 --backend torch --chunk 1024 \
      --shard $s --nshards $SHARDS --pert-threads 6 \
      --length-surface 150 --length-upper 300 --alpha 0.1 --beta 1.0 \
      >> $LOG/letkf_${year}_shard$s.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  say "letkf_$year pass rc=$rc ($(count "$(letkf_dir $year)") cycles)"
}

run_neural_year() {
  local year=$1
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 bash scripts/traditional_da/run_locked.sh neural_$year \
    $PY scripts/traditional_da/run_neural.py \
    --groups all --year $year --cycles all \
    --out $LOG/runs/neural_$year --device cuda:0 > $LOG/rerun_neural_$year.log 2>&1
  say "neural_$year pass ($(count "$LOG/runs/neural_$year") cycles)"
}

run_var3d_year() {
  local year=$1
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 bash scripts/traditional_da/run_locked.sh var3d_$year \
    $PY scripts/traditional_da/run_var3d.py \
    --config $LOG/configs/var3d_frozen_v1.json \
    --out $LOG/runs/var3d_$year --cycles all --year $year --device cuda:0 \
    > $LOG/rerun_var3d_$year.log 2>&1
  say "var3d_$year pass ($(count "$LOG/runs/var3d_$year") cycles)"
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 bash scripts/traditional_da/run_locked.sh clim_$year \
    $PY scripts/traditional_da/run_climatology_arm.py \
    --config $LOG/configs/var3d_frozen_v1.json \
    --out $LOG/runs/climatology_$year --year $year --no-var3d \
    > $LOG/rerun_clim_$year.log 2>&1
  say "clim_$year pass ($(count "$LOG/runs/climatology_$year") cycles)"
}

for pass in $(seq 1 60); do
  for y in 2021 2022; do
    needs "$(letkf_dir $y)" && run_letkf_year $y
  done
  if ! needs "$(letkf_dir 2021)" && ! needs "$(letkf_dir 2022)"; then
    for y in 2021 2022; do
      needs "$LOG/runs/neural_$y" && run_neural_year $y
      needs "$LOG/runs/var3d_$y" && run_var3d_year $y
    done
  fi
  all_done=1
  for y in 2021 2022; do
    for d in "$(letkf_dir $y)" "$LOG/runs/neural_$y" "$LOG/runs/var3d_$y" "$LOG/runs/climatology_$y"; do
      needs "$d" && all_done=0
    done
  done
  if [ "$all_done" = 1 ]; then
    # records written by older runner revisions stored the THINNED context count
    # as the station denominator; recompute the correct counts (numerator and all
    # other metrics untouched) so the station layer is self-consistent.
    $PY scripts/traditional_da/fix_station_n.py \
      --run runs/letkf_2021/letkf_frozen_v1 --run runs/letkf_2022/letkf_frozen_v1 \
      --run runs/var3d_2021 --run runs/var3d_2022 \
      --run runs/climatology_2021 --run runs/climatology_2022 \
      --run runs/neural_2021 --run runs/neural_2022 >> $LOG/fix_station_n.log 2>&1 \
      && say "station_n repaired"
    say "ALL DONE"
    exit 0
  fi
  say "pass $pass incomplete ($(count "$(letkf_dir 2021)")+$(count "$(letkf_dir 2022)") letkf), retry in 30s"
  sleep 30
done
say "GAVE UP after 60 passes"
exit 1
