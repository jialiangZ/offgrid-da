#!/usr/bin/env bash
# prepare_data_1p5.sh — 1.5° AIFS 线（single_da_12 及其 2021/2022 评估）在新机上从零重备全部数据。
#
# 为什么另写而不是重跑 train_year_prep.sh：那是旧机 P3 链的历史证据（查 /home 的剩余空间、
# 往 train_year_prep.log 等旧日志追加、并假设 2021 年尾背景已存在）。本脚本把指南 §5 的命令
# 与缓存预热写成幂等阶段，日志全部写到新目录（RUN），不触碰任何旧机日志。
#
# 阶段（依赖顺序；每个阶段可单独重跑，通过后写 <阶段>.done，再次运行时跳过）：
#   preflight          数据盘空间、三个环境、AIFS 权重 sha256
#   aifs_probe_inputs  2017 年尾 2 片 + 2018 头 2 天 + verify_shard 的 2021 参照片
#   aifs_inputs        2018–2022 逐年抽取（EXTRACT_WORKERS 进程）+ 跨年尾硬链接（每年抽完即链，先于 .done）
#   era5_core          era5_240 2017–2022（24 片，WB2）
#   era5_2023          era5_240 2023（ARCO 一阶保守重网格；先对 2022 验证，再 2+2 片并行）
#   t2m                ArchesWeather T2M 背景 train/val —— legacy 数据集的索引与采样缓存依赖它
#   aifs_smoke         10 个探针时次的 AIFS 推理 + 对 era5 的 T2M RMSE < 0.65（背景生成的门）
#   aifs_bg            逐年 AIFS 背景（输入齐一年做一年，BG_PAR 个并发）→ 组装 5844 → 2022 清单
#   legacy_cache       warmup_da_cache（train 4384 + val 1460 个 legacy 采样 .pt）
#   tokens             METAR 五变量 token 缓存（train / val / 2022）
#   accept             对账报告 + 用随迁权重复算 2021/2022 数值锚点（只做前向评估，不训练）
#
# 用法：
#   scripts/prepare_data_1p5.sh launch              # 推荐：作为 systemd 用户服务启动全部阶段
#   scripts/prepare_data_1p5.sh status | stop
#   scripts/prepare_data_1p5.sh                     # 在当前 shell 里跑全部阶段（前台）
#   scripts/prepare_data_1p5.sh era5_core t2m       # 只跑指定阶段
#
# 为什么用 launch：从 VS Code 隧道的终端里直接起的长任务与隧道服务同处一个 cgroup，隧道服务
# 一重启就被 systemd 整组清掉（2026-12-11 实测三次）。launch 把本脚本放进独立的用户级 transient
# 服务（offgrid-data-prep-1p5），带 MemoryMax：万一超限，被 OOM 杀掉的只有本服务内的进程，
# 不会波及隧道服务或其他用户的作业。
#
# 资源上限（这台机器是共用的：出口 1 Gbps、220 GiB 内存、128 核、SSD 与 HDD 阵列都是共享的）：
#   网络  所有下载经本地限速代理 scripts/rate_limit_proxy.py，总速率 ≤ NET_BUDGET_MIB（MiB/s，默认 50，
#         约 2/5 链路）；运行中改 $RUN/net_budget_mib 即时生效。并发靠 DASK_NUM_WORKERS（每进程线程数）
#         与各阶段的进程数一起压低。不要靠"少开进程"限速：实测 8 个并发连接就能瞬时占满链路。
#   内存  systemd 服务 MemoryMax=109G、MemoryHigh=87G、MemorySwapMax=0（全机 219 GiB 的一半；宁可在服务内被
#         OOM 杀掉也不换页拖死整机）。
#   CPU   整个服务 taskset 绑在 CPUSET（默认 64-127：节点 1 的 64 个核 = 全机一半，与 GPU 2/3 同节点）上，Nice=15。
#   2026-12-11 13:23 之前是 30 MiB/s / 48 GiB / 8 核 / 2 进程；用户随后放宽为 50 MiB/s、内存与 CPU 各一半。
#   磁盘  数据经仓库内的符号链接落在 HDD 阵列（experiments/*/data -> /home/user/hdd/jialiang/offgrid-da/data）。
# 在 `launch` 里起的服务与 VS Code 隧道服务不同组：隧道重启、或本服务自己被 OOM 杀掉，都不会互相牵连。
#
# 环境变量：RUN（日志目录，默认 outputs/data_rebuild_1p5）、NET_BUDGET_MIB（默认 50）、PROXY_PORT（18443）、
#   DASK_THREADS（每进程 24）、EXTRACT_WORKERS（12：每个进程下完一片后约有 7 秒在压缩落盘、不下载；实测
#   4 个进程到 44 MiB/s，按此推算 12 个约 48 MiB/s，内存约 20 GiB）、
#   ERA5_PREP_WORKERS（4）、BG_PAR（1，AIFS 推理并发；每个进程约 20 GiB 显存）、LEGACY_WORKERS（4）、
#   TOKEN_WORKERS（8）、CPUSET（64-127）、GPU_MIN_FREE_MIB（AIFS 推理选卡门槛，21000）、T2M_MIN_FREE_MIB（8000）、
#   MEMORY_MAX（109G）/ MEMORY_HIGH（87G）。运行中调整不必重启：网络改 $RUN/net_budget_mib；
#   内存 systemctl --user set-property offgrid-data-prep-1p5.service MemoryMax=… MemoryHigh=…；
#   绑核对服务 cgroup 里的每个进程执行 taskset -a -cp <核列表> <pid>。
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PY="$ROOT/.venv/bin/python"
GPY="$ROOT/experiments/archesweather-reproduction/geoarches/.venv/bin/python"
APY="$ROOT/experiments/aifs-background/v1.1/.venv/bin/python"
AIFS="$ROOT/experiments/aifs-background"
ARCH="$ROOT/experiments/archesweather-reproduction"
EXP="$ROOT/outputs/single_da_12_aifs_background"
ERA5="$ARCH/data/era5_240/full"
RUN="${RUN:-$ROOT/outputs/data_rebuild_1p5}"
NET_BUDGET_MIB="${NET_BUDGET_MIB:-50}"
PROXY_PORT="${PROXY_PORT:-18443}"
DASK_THREADS="${DASK_THREADS:-24}"
BG_PAR="${BG_PAR:-1}"
EXTRACT_WORKERS="${EXTRACT_WORKERS:-12}"
ERA5_PREP_WORKERS="${ERA5_PREP_WORKERS:-4}"
LEGACY_WORKERS="${LEGACY_WORKERS:-4}"
TOKEN_WORKERS="${TOKEN_WORKERS:-8}"
CPUSET="${CPUSET:-64-127}"
GPU_MIN_FREE_MIB="${GPU_MIN_FREE_MIB:-21000}"
T2M_MIN_FREE_MIB="${T2M_MIN_FREE_MIB:-8000}"
MEMORY_MAX="${MEMORY_MAX:-109G}"
MEMORY_HIGH="${MEMORY_HIGH:-87G}"
UNIT=offgrid-data-prep-1p5
AIFS_CKPT_SHA="6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c"
mkdir -p "$RUN"
LOG="$RUN/driver.log"

say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
die() { say "ABORT: $*"; exit 1; }
count() { ls "$1"/*.npy.zst 2>/dev/null | wc -l; }
years_need() { [ "$1" = "2020" ] && echo 1464 || echo 1460; }

WRITE_EXIT=0
# 退出时：记录退出码，并连带停掉自己启动的子任务（它们的 worker 进程是它们的直接子进程）
on_exit() {
  local rc=$? p
  [ "$WRITE_EXIT" = "1" ] && echo "$rc $(date '+%F %T')" > "$RUN/exit.code"
  trap - EXIT
  for p in $(jobs -p); do pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; done
  sleep 3
  exit "$rc"
}
trap on_exit EXIT
trap 'exit 143' TERM INT   # systemctl stop -> exit.code 143 (0 = all stages completed)

# ---------- GPU selection (shared machine: other users' jobs appear/grow anytime) ----------
pick_gpu() {  # pick_gpu <min_free_mib> [tries] -> echoes a free device index
  local min=$1 tries=${2:-180} n=0 idx
  while [ "$n" -lt "$tries" ]; do
    n=$((n + 1))
    if idx=$("$PY" "$ROOT/scripts/pick_gpu.py" --min-free-mib "$min" 2>>"$RUN/pick_gpu.err"); then
      echo "$idx"; return 0
    fi
    [ $((n % 10)) -eq 1 ] && say "no GPU with >=${min}MiB free yet (poll ${n}/${tries}); retrying in 60s"
    sleep 60
  done
  return 1
}

kill_tree() {  # kill_tree <pid>: the process and its direct children (worker pools)
  pkill -TERM -P "$1" 2>/dev/null; kill -TERM "$1" 2>/dev/null
  sleep 10
  pkill -KILL -P "$1" 2>/dev/null; kill -KILL "$1" 2>/dev/null
  wait "$1" 2>/dev/null
}

# run_watched <heartbeat-command> <stall_checks> <command...>
#   在后台跑 <command...>，每 2 分钟取一次 <heartbeat-command> 的输出。命令自己结束则返回其退出码；
#   心跳连续 <stall_checks> 次不变（网络阶段卡死的迹象，2026-12-10 实测过 7 小时不出一个分片）
#   则连 worker 一起杀掉并返回 99，由调用方重启（各脚本都按已存在的分片续跑）。
run_watched() {
  local hb=$1 stall=$2; shift 2
  "$@" &
  local pid=$! last cur same=0
  last=$(eval "$hb" 2>/dev/null)
  while kill -0 "$pid" 2>/dev/null; do
    sleep 120
    cur=$(eval "$hb" 2>/dev/null)
    if [ "$cur" != "$last" ]; then last=$cur; same=0; else same=$((same + 1)); fi
    if [ "$same" -ge "$stall" ]; then
      say "stall: no progress for $((stall * 2)) min [$hb -> ${cur}]; killing to restart (resumes)"
      kill_tree "$pid"
      return 99
    fi
  done
  wait "$pid"
}

run_inference() {  # run_inference <inputs> <out> <tag> <logfile>; skip-if-exists resume
  local inputs=$1 out=$2 tag=$3 logf=$4 gpu rc attempt
  for attempt in 1 2 3 4 5; do
    gpu=$(pick_gpu "$GPU_MIN_FREE_MIB") || { say "$tag: no GPU with >=${GPU_MIN_FREE_MIB}MiB free after 3h"; return 2; }
    say "$tag: attempt $attempt on cuda:$gpu"
    ( cd "$AIFS" && CUDA_VISIBLE_DEVICES=$gpu ANEMOI_INFERENCE_NUM_CHUNKS=32 "$APY" run_aifs_background.py \
        --inputs "$inputs" --out "$out" ) >> "$logf" 2>&1
    rc=$?
    [ $rc -eq 0 ] && return 0
    say "$tag: attempt $attempt failed rc=$rc; re-picking GPU after 120s (resumes)"
    sleep 120
  done
  return 1
}

# ---------- network: everything downloads through the local rate-limiting proxy ----------
export_rebuild_env() {  # environment for every child of this driver
  export GCSFS_TRUST_ENV=1
  export HTTPS_PROXY="http://127.0.0.1:$PROXY_PORT" https_proxy="http://127.0.0.1:$PROXY_PORT"
  export NO_PROXY="localhost,127.0.0.1" no_proxy="localhost,127.0.0.1"
  export PYTHONPATH="$ROOT/scripts/data_prep_python${PYTHONPATH:+:$PYTHONPATH}"   # gcsfs 钩子：sitecustomize.py
  export DASK_NUM_WORKERS="$DASK_THREADS" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
         NUMEXPR_NUM_THREADS=2 BLOSC_NTHREADS=1
  export ERA5_PREP_WORKERS
}

ensure_proxy() {  # must run in the main driver shell (stages are subshells and would take the proxy with them)
  local pid i
  pid=$(cat "$RUN/proxy_pid" 2>/dev/null || true)
  if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
    echo "$NET_BUDGET_MIB" > "$RUN/net_budget_mib"
    "$PY" "$ROOT/scripts/rate_limit_proxy.py" --listen "127.0.0.1:$PROXY_PORT" --budget-mib "$NET_BUDGET_MIB" \
        --budget-file "$RUN/net_budget_mib" --max-tunnels 384 --log "$RUN/rate_limit_proxy.log" --log-interval 60 &
    pid=$!
    echo "$pid" > "$RUN/proxy_pid"   # 不叫 *.pid：搬运规则排除 *.pid，证据检查会把它判为 LOST
    for i in $(seq 1 50); do
      ss -ltn 2>/dev/null | grep -q ":$PROXY_PORT " && break
      sleep 0.2
    done
    say "rate-limit proxy pid $pid on 127.0.0.1:$PROXY_PORT: all downloads capped at ${NET_BUDGET_MIB} MiB/s (live override: $RUN/net_budget_mib)"
  fi
  export_rebuild_env
}

# ---------- stages ----------
stage_preflight() {
  local data_fs; data_fs="$(readlink -f "$AIFS/data")"
  local avail_kb; avail_kb=$(df --output=avail -k "$data_fs" | tail -1 | tr -d ' ')
  awk -v k="$avail_kb" 'BEGIN{exit !(k >= 1.8 * 1073741824)}' || die "data filesystem ($data_fs) has only $((avail_kb / 1073741824)) TiB free (< 1.8; need ~1.65)"
  say "storage OK: $(awk -v k="$avail_kb" 'BEGIN{printf "%.2f", k / 1073741824}') TiB free for data on $data_fs (need ~1.65); logs on $(df --output=avail -k "$RUN" | tail -1 | awk '{printf "%.2f", $1/1073741824}') TiB"
  for tool in taskset ss ionice; do command -v "$tool" >/dev/null || die "missing tool: $tool"; done
  [ -f "$ROOT/scripts/data_prep_python/sitecustomize.py" ] || die "gcsfs proxy hook missing"
  say "limits: network <= ${NET_BUDGET_MIB} MiB/s via proxy, CPU pinned to $CPUSET, memory ${MEMORY_HIGH}/${MEMORY_MAX} without swap (when started with launch)"
  "$PY" -c "import xarray, zarr, gcsfs, numcodecs, scipy" || die "root .venv incomplete"
  "$GPY" -c "import geoarches.dataloaders.era5, scipy" || die "geoarches venv incomplete"
  "$APY" -c "import anemoi.inference, earthkit.regrid, flash_attn" || die "AIFS venv incomplete"
  local sha; sha=$(sha256sum "$AIFS/v1.1/aifs-single-mse-1.1.ckpt" | cut -d' ' -f1)
  [ "$sha" = "$AIFS_CKPT_SHA" ] || die "AIFS checkpoint sha256 $sha"
  say "environments OK; AIFS checkpoint sha256 verified"
}

stage_aifs_probe_inputs() {
  cd "$AIFS"
  find data/aifs_inputs -name '*.tmp' -delete 2>/dev/null
  if [ ! -f data/aifs_inputs/2018/2017123118.npy.zst ]; then
    "$PY" prepare_aifs_inputs.py --year 2017 --start 2017-12-31T12 --end 2018-01-01T00 >> "$RUN/aifs_probe_inputs.log" 2>&1 \
      || die "2017 tail extraction failed"
    mv data/aifs_inputs/2017/2017123112.npy.zst data/aifs_inputs/2017/2017123118.npy.zst data/aifs_inputs/2018/ \
      || die "move 2017 tails"
    rmdir data/aifs_inputs/2017 2>/dev/null || true   # 旧机同样只留下 2017/meta.json（清单快照里有它的副本）
  fi
  # 其余两段抽取脚本自己会跳过已存在的分片
  "$PY" prepare_aifs_inputs.py --year 2018 --start 2018-01-01T00 --end 2018-01-03T00 >> "$RUN/aifs_probe_inputs.log" 2>&1 \
    || die "2018 probe extraction failed"
  # verify_shard.py 的同季参考片（属于 2021 全年，整年抽取时自动跳过）
  "$PY" prepare_aifs_inputs.py --year 2021 --start 2021-01-15T00 --end 2021-01-15T06 >> "$RUN/aifs_probe_inputs.log" 2>&1 \
    || die "2021 reference shard extraction failed"
  "$PY" verify_shard.py data/aifs_inputs/2018/201{7123112,7123118,8010100,8010106,8010112,8010118,8010200,8010206,8010212,8010218}.npy.zst \
      data/aifs_inputs/2021/2021011500.npy.zst >> "$RUN/aifs_probe_inputs.log" 2>&1 || die "shard verification failed"
  say "probe shards verified (2017 tail x2, 2018 head x8, 2021 reference x1)"
}

link_prev_tails() {  # link_prev_tails <prev_year> <cur_year>
  local prev=$1 cur=$2 STEM
  for STEM in "${prev}123112" "${prev}123118"; do
    [ -f "data/aifs_inputs/$prev/$STEM.npy.zst" ] || { say "missing $prev tail $STEM"; return 1; }
    [ -e "data/aifs_inputs/$cur/$STEM.npy.zst" ] || ln "data/aifs_inputs/$prev/$STEM.npy.zst" "data/aifs_inputs/$cur/$STEM.npy.zst"
  done
}

stage_aifs_inputs() {
  cd "$AIFS"
  local YEAR rc attempt n need
  # 续跑：已标记完成的年份先补链尾片。aifs_bg 只看 inputs_<年>.done 就开工，尾片必须先于标记到位。
  for YEAR in 2019 2020 2021 2022; do
    [ -f "$RUN/inputs_$YEAR.done" ] && { link_prev_tails $((YEAR - 1)) "$YEAR" || die "$YEAR head inputs"; }
  done
  for YEAR in 2018 2019 2020 2021 2022; do
    [ -f "$RUN/inputs_$YEAR.done" ] && continue
    need=$(years_need "$YEAR")
    rc=1
    for attempt in 1 2 3 4 5 6; do
      run_watched "count $AIFS/data/aifs_inputs/$YEAR" 10 \
          "$PY" "$AIFS/prepare_aifs_inputs.py" --year "$YEAR" --workers "$EXTRACT_WORKERS" >> "$RUN/prepare_inputs_$YEAR.log" 2>&1
      rc=$?
      [ $rc -eq 0 ] && break
      say "inputs $YEAR: attempt $attempt ended rc=$rc; retry in 120s (resumes)"
      sleep 120
    done
    n=$(count "data/aifs_inputs/$YEAR")
    [ $rc -eq 0 ] && [ "$n" -ge "$need" ] || die "inputs $YEAR incomplete (rc=$rc, $n < $need)"
    # 尾片先于 .done 链入：2026-12-11 22:17 生成 2019 年时尾片还没链，少生成 state_20190101T06。
    [ "$YEAR" = "2018" ] || link_prev_tails $((YEAR - 1)) "$YEAR" || die "$YEAR head inputs"
    touch "$RUN/inputs_$YEAR.done"
    say "inputs $YEAR complete: $n shards"
  done
  say "AIFS inputs complete (2018-2022 + year-boundary tails)"
}

era5_core_count() { ls "$ERA5" 2>/dev/null | grep -cE '^era5_240_20(17|18|19|20|21|22)_'; }

stage_era5_core() {
  find "$ARCH/data/era5_240" -name '*.part.nc' -delete 2>/dev/null   # 上次被中断的进程留下的临时文件
  local rc attempt
  for attempt in 1 2 3 4; do
    run_watched era5_core_count 30 \
        "$PY" "$ARCH/scripts/prepare_era5_1998_2020.py" --years 2017-2020 >> "$RUN/era5_2017_2020.log" 2>&1
    rc=$?; [ $rc -eq 0 ] && break
    say "era5 2017-2020: attempt $attempt ended rc=$rc; retry in 120s (resumes)"; sleep 120
  done
  [ $rc -eq 0 ] || die "era5 2017-2020 failed"
  for attempt in 1 2 3 4; do
    run_watched era5_core_count 30 \
        "$PY" "$ARCH/scripts/prepare_era5_2021_2022.py" >> "$RUN/era5_2021_2022.log" 2>&1
    rc=$?; [ $rc -eq 0 ] && break
    say "era5 2021-2022: attempt $attempt ended rc=$rc; retry in 120s (resumes)"; sleep 120
  done
  [ $rc -eq 0 ] || die "era5 2021-2022 failed"
  local n; n=$(era5_core_count)
  [ "$n" -eq 24 ] || die "era5_240 2017-2022 has $n shards (expected 24)"
  say "era5_240 2017-2022 complete: 24 shards"
}

stage_era5_2023() {
  ( "$GPY" "$ARCH/scripts/prepare_era5_2023_arco.py" --validate-2022 4 ) >> "$RUN/era5_2023_validate.log" 2>&1 \
    || die "era5 2023 regrid validation against WB2 2022 failed"
  local batch h rc=0 pids=() p hb cur last same alive
  for batch in "0 6 12 18"; do             # 4 片并行；每片的重网格是单线程的，并行数决定这一阶段的墙钟
    pids=()
    for h in $batch; do
      "$GPY" "$ARCH/scripts/prepare_era5_2023_arco.py" --make-2023 --hour "$h" >> "$RUN/era5_2023_${h}h.log" 2>&1 &
      pids+=($!)
    done
    hb="cat $RUN/era5_2023_*h.log 2>/dev/null | wc -c"
    last=$(eval "$hb"); same=0
    while :; do
      alive=0
      for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
      [ "$alive" -eq 0 ] && break
      sleep 120
      cur=$(eval "$hb")
      if [ "$cur" != "$last" ]; then last=$cur; same=0; else same=$((same + 1)); fi
      if [ "$same" -ge 90 ]; then   # 每片每 30 天打一行进度（限速下约 20–30 分钟一行）；3 小时无输出视为卡死
        say "stall: era5 2023 logs silent for 3h; killing the shard jobs (they restart on rerun)"
        for p in "${pids[@]}"; do kill_tree "$p" & done; wait
        die "era5 2023 stalled"
      fi
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    [ $rc -eq 0 ] || die "era5 2023 shard generation failed (hours: $batch)"
  done
  # 汇总报告：不带 --hour 再跑一遍，4 片都按 existing_verified 校验后写进同一份报告
  ( "$GPY" "$ARCH/scripts/prepare_era5_2023_arco.py" --make-2023 ) >> "$RUN/era5_2023.log" 2>&1 \
    || die "era5 2023 consolidated report failed"
  say "era5_240 2023 complete: 4 shards"
}

stage_t2m() {
  # da_12 的数据集（MultivarMetarDataset -> FullStateInputDataset -> LazyArchesDataset）以
  # outputs/arches_backgrounds_{train_2018_2020,val_2021} 的清单为索引并逐个检查文件存在，
  # legacy 采样缓存也由它读出 —— 所以这两族 T2M 背景是 AIFS 线的活依赖，必须重生成。
  local gpu
  gpu=$(pick_gpu "$T2M_MIN_FREE_MIB" 60) || die "t2m: no GPU"
  PYTHONPATH="$ARCH/geoarches" CUDA_VISIBLE_DEVICES=$gpu "$GPY" "$ROOT/scripts/generate_arches_backgrounds.py" \
      --start 2018-01-01T00 --end 2021-01-01T00 --output "$ROOT/outputs/bg_t2m_train_2018_2020" --device cuda:0 \
      >> "$RUN/bg_t2m_train_gen.log" 2>&1 || die "bg_t2m_train_2018_2020 failed"
  PYTHONPATH="$ARCH/geoarches" CUDA_VISIBLE_DEVICES=$gpu "$GPY" "$ROOT/scripts/generate_arches_backgrounds.py" \
      --start 2021-01-01T00 --end 2022-01-01T00 --output "$ROOT/outputs/bg_t2m_val_2021" --device cuda:0 \
      >> "$RUN/bg_t2m_val_gen.log" 2>&1 || die "bg_t2m_val_2021 failed"
  # 与旧机指纹逐位对账（另外三族已归档、不再生成，缺族时退出码 2，属预期）
  "$PY" "$ROOT/scripts/migration_check_backgrounds.py" >> "$LOG" 2>&1 || true
  ( cd "$ROOT" && "$PY" - <<'EOF'
import sys
from pathlib import Path
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.data.arches_training import LazyArchesDataset
for split, n in (("train", 4384), ("val", 1460)):
    d = LazyArchesDataset(ROOT, split)
    assert len(d) == n, (split, len(d))
    print(f"LazyArchesDataset({split}) OK: {len(d)} samples, sig={d.signature[:12]}")
EOF
  ) >> "$LOG" 2>&1 || die "legacy dataset index cannot be constructed after T2M regeneration"
  say "T2M backgrounds complete (train 4384 + val 1460); legacy dataset index OK"
}

stage_aifs_smoke() {
  cd "$AIFS"
  # 有界的冒烟输入：恰好 10 个探针时次（run_aifs_background.py 会遍历 --inputs 下的每一个分片）
  local SMOKE_IN=data/aifs_inputs_smoke S
  mkdir -p "$SMOKE_IN"
  for S in 2017123112 2017123118 2018010100 2018010106 2018010112 2018010118 2018010200 2018010206 2018010212 2018010218; do
    [ -f "$SMOKE_IN/$S.npy.zst" ] || ln "data/aifs_inputs/2018/$S.npy.zst" "$SMOKE_IN/$S.npy.zst" \
      || die "probe shard $S missing from 2018 inputs"
  done
  run_inference "$SMOKE_IN" data/bg_aifs_smoke_2018 smoke "$RUN/aifs_smoke.log" || die "inference smoke failed"
  "$PY" - <<'EOF' >> "$LOG" 2>&1 || die "smoke T2M out of boxavg class"
import numpy as np, xarray as xr, glob
files = sorted(glob.glob("data/bg_aifs_smoke_2018/*.npz"))
assert len(files) == 9, f"expected 9 smoke backgrounds, got {len(files)}"
assert any("state_20180101T00" in f for f in files), "2018 head background missing"
sh = xr.open_dataset("../archesweather-reproduction/data/era5_240/full/era5_240_2018_0h.nc")
w = np.cos(np.deg2rad(np.linspace(90, -90, 121)))[:, None]
rs = []
for f in files:
    stem = f.split("/")[-1].split(".")[0].replace("state_", "")
    t = np.datetime64(f"{stem[:4]}-{stem[4:6]}-{stem[6:8]}T{stem[9:11]}:00:00.000000000")
    d = np.load(f)
    hh = int(stem[9:11]); shard = xr.open_dataset(f"../archesweather-reproduction/data/era5_240/full/era5_240_2018_{hh}h.nc") if hh else sh
    ref = np.flipud(shard.sel(time=t)["2m_temperature"].transpose("latitude", "longitude").values)
    e = d["surface"][2, 0] - ref
    rs.append(float(np.sqrt((e**2 * w).sum() / (w.sum() * 240))))
print("smoke T2M RMSE:", [round(x, 4) for x in rs])
assert np.mean(rs) < 0.65, f"smoke T2M {np.mean(rs):.4f} out of boxavg class (<0.65)"
EOF
  say "smoke accepted: 9 backgrounds, T2M in the boxavg class vs era5_240 (old machine: mean 0.4481)"
}

gen_year() {  # gen_year <year> <out_name> <min_backgrounds>   (runs as a background job)
  local Y=$1 out=$2 min=$3 rc=1 gpu attempt nb
  # 每年头两个背景（0101T00、0101T06）要用上一年最后两片输入：先确认尾片在，链不上就不开工。
  if [ "$Y" != "2018" ]; then
    ( cd "$AIFS" && link_prev_tails $((Y - 1)) "$Y" ) \
      || { say "bg-$Y: tail inputs of $((Y - 1)) missing, not generating"; echo 2 > "$RUN/bg_$Y.rc"; return 2; }
  fi
  # np.savez_compressed 不是原子写：被中断会留下打不开的 npz，而生成器按"文件已存在"跳过它。先清掉。
  "$PY" - "$AIFS/data/$out" >> "$RUN/bg_gen_$Y.log" 2>&1 <<PYEOF || true
import sys, pathlib, numpy as np
for f in sorted(pathlib.Path(sys.argv[1]).glob("state_*.npz")):
    try:
        with np.load(f, allow_pickle=False) as d:
            _ = d["surface"].shape, d["level"].shape
    except Exception as error:
        print("removing a background file that does not open:", f.name, repr(error), flush=True)
        f.unlink()
PYEOF
  for attempt in 1 2 3 4 5; do
    gpu=$(pick_gpu "$GPU_MIN_FREE_MIB") || { echo 2 > "$RUN/bg_$Y.rc"; say "bg-$Y: no free GPU"; return 2; }
    say "bg-$Y: attempt $attempt on cuda:$gpu"
    ( cd "$AIFS" && CUDA_VISIBLE_DEVICES=$gpu ANEMOI_INFERENCE_NUM_CHUNKS=32 "$APY" run_aifs_background.py \
        --inputs "data/aifs_inputs/$Y" --out "data/$out" ) >> "$RUN/bg_gen_$Y.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && break
    say "bg-$Y: attempt $attempt failed rc=$rc; re-picking GPU after 120s (resumes)"
    sleep 120
  done
  nb=$(ls "$AIFS/data/$out"/*.npz 2>/dev/null | wc -l)
  if [ $rc -ne 0 ] || [ "$nb" -lt "$min" ] || [ ! -f "$AIFS/data/$out/state_${Y}0101T00.npz" ]; then
    say "bg-$Y FAILED rc=$rc n=$nb (min $min)"; echo 1 > "$RUN/bg_$Y.rc"; return 1
  fi
  say "year $Y backgrounds: $nb (min $min), head present"; echo 0 > "$RUN/bg_$Y.rc"
}

stage_aifs_bg() {
  while [ ! -f "$RUN/aifs_smoke.done" ]; do sleep 60; done   # 冒烟通过才生成任何背景
  local YEARS=(2018 2019 2020 2021 2022)
  local OUT=(bg_aifs_train_2018 bg_aifs_train_2019 bg_aifs_train_2020 bg_aifs_2021 bg_aifs_2022)
  local next=0 running=0 Y i
  while [ $next -lt 5 ] || [ $running -gt 0 ]; do
    while [ $next -lt 5 ] && [ $running -lt "$BG_PAR" ] && [ -f "$RUN/inputs_${YEARS[$next]}.done" ]; do
      Y=${YEARS[$next]}
      if [ ! -f "$RUN/bg_$Y.done" ]; then
        say "STAGE: generating $Y backgrounds (device picked at runtime)"
        gen_year "$Y" "${OUT[$next]}" "$(years_need "$Y")" &
        running=$((running + 1))
      fi
      next=$((next + 1))
    done
    if [ $running -gt 0 ]; then
      wait -n || true
      running=$((running - 1))
    else
      sleep 60
    fi
  done
  for i in "${!YEARS[@]}"; do
    Y=${YEARS[$i]}
    [ -f "$RUN/bg_$Y.done" ] && continue
    [ "$(cat "$RUN/bg_$Y.rc" 2>/dev/null)" = "0" ] || die "background generation for $Y failed"
    [ -f "$AIFS/data/${OUT[$i]}/manifest.json" ] || die "$Y background manifest missing"
    touch "$RUN/bg_$Y.done"
  done
  touch "$AIFS/data/bg_aifs_2022/.complete"
  "$PY" "$ROOT/scripts/assemble_aifs_backgrounds.py" >> "$RUN/assemble.log" 2>&1 || die "assembler failed"
  grep -q '"complete": true' "$EXP/backgrounds/manifest.json" || die "assembled background set incomplete"
  "$PY" "$ROOT/scripts/make_bg2022_manifest.py" >> "$RUN/make_bg2022_manifest.log" 2>&1 || die "2022 eval manifest failed"
  say "AIFS backgrounds complete (2018-2022); assembled set complete=true; 2022 eval manifest written"
}

legacy_count() { find "$ROOT/outputs/da_sample_cache" -name 'arches_*.pt' 2>/dev/null | wc -l; }

stage_legacy_cache() {
  local rc attempt
  for attempt in 1 2 3 4; do
    run_watched legacy_count 15 \
        "$PY" "$ROOT/scripts/warmup_da_cache.py" --workers "$LEGACY_WORKERS" >> "$RUN/warmup_da_cache.log" 2>&1
    rc=$?; [ $rc -eq 0 ] && break
    say "legacy warmup: attempt $attempt ended rc=$rc; retry in 120s (resumes)"; sleep 120
  done
  [ $rc -eq 0 ] || die "legacy cache warmup failed"
  grep -q "WARMUP COMPLETE" "$RUN/warmup_da_cache.log" || die "warmup did not signal completion"
  say "legacy DA sample cache complete (train 4384 + val 1460)"
}

stage_tokens() {
  "$PY" "$ROOT/scripts/warm_metar_tokens_da12.py" --workers "$TOKEN_WORKERS" >> "$RUN/warm_metar_tokens.log" 2>&1 \
    || die "METAR token warmup failed"
  say "METAR five-variable token cache complete (train / val / 2022)"
}

stage_accept() {
  "$PY" "$ROOT/scripts/rebuild_1p5_check.py" --phase inventory --out "$RUN/reconciliation.json" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "reconciliation found a problem"
  local gpu
  gpu=$(pick_gpu 8000 30) || die "accept: no GPU for the anchor evaluations"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/scripts/eval_independent_2022_da12.py" --year 2022 \
      --groups background,da12_s42,da12_s43,nc12_s42,nc12_s43 \
      --out "$RUN/anchor_step6_2022" --per-cycle "$RUN/anchor_step6_2022" >> "$RUN/anchor_2022.log" 2>&1 \
      || die "2022 anchor evaluation failed"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/scripts/eval_independent_2022_da12.py" --year 2021 \
      --groups background,da12_s42,da12_s43,nc12_s42,nc12_s43 \
      --out "$RUN/anchor_step6_2021" --per-cycle "$RUN/anchor_step6_2021" >> "$RUN/anchor_2021.log" 2>&1 \
      || die "2021 anchor evaluation failed"
  "$PY" "$ROOT/scripts/rebuild_1p5_check.py" --phase anchors --dir "$RUN" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "numerical anchors not reproduced"
  say "ACCEPTANCE PASSED: reconciliation + 2021/2022 numerical anchors"
}

# ---------- dispatch ----------
STAGES=(preflight aifs_probe_inputs aifs_inputs era5_core era5_2023 t2m aifs_smoke aifs_bg legacy_cache tokens accept)

run_stage() {  # run_stage <name>  (the stage body runs in a subshell: its cd / exit stay local)
  local s=$1 rc
  if [ -f "$RUN/$s.done" ]; then say "skip $s (done)"; return 0; fi
  say "START $s"
  ( "stage_$s" )
  rc=$?
  [ $rc -eq 0 ] || { say "FAILED $s rc=$rc"; return 1; }
  touch "$RUN/$s.done"
  say "DONE $s"
}

stage_awaits() {  # wait for a background stage and require its marker
  local s=$1 pid=$2
  wait "$pid" || true
  [ -f "$RUN/$s.done" ] || die "$s failed in the background (see $RUN)"
}

run_all() {
  WRITE_EXIT=1
  say "driver start: pid $$, network <= ${NET_BUDGET_MIB} MiB/s, EXTRACT_WORKERS=$EXTRACT_WORKERS, ERA5_PREP_WORKERS=$ERA5_PREP_WORKERS, BG_PAR=$BG_PAR, DASK_NUM_WORKERS=$DASK_THREADS, affinity=$(taskset -pc $$ 2>/dev/null | sed 's/.*: //')"
  ensure_proxy
  run_stage preflight || exit 1
  run_stage aifs_probe_inputs || exit 1
  # 网络阶段串行、GPU 阶段穿插：本机出口只有 1 Gbps，era5 的 dask 读取一个人就能占满
  # （2026-12-11 实测 rx 115 MiB/s，并行启动的抽取被饿死 5 分钟）。现在所有下载都经限速代理，
  # 串行只是为了让每个阶段独享同一个预算：era5_core → AIFS 抽取 → 2023 分片 → 缓存。
  run_stage era5_core || exit 1
  run_stage aifs_inputs &          # 抽取不等待显卡；背景生成逐年跟进
  local IN=$!
  run_stage t2m || exit 1
  run_stage aifs_smoke || exit 1
  run_stage aifs_bg &
  local BG=$!
  run_stage legacy_cache || exit 1
  stage_awaits aifs_inputs "$IN"
  run_stage era5_2023 || exit 1
  stage_awaits aifs_bg "$BG"
  run_stage tokens || exit 1
  run_stage accept || exit 1
  say "ALL DATA PREPARATION STAGES COMPLETE: $RUN"
}

launch_service() {
  if systemctl --user is-active --quiet "$UNIT.service"; then echo "$UNIT is already running"; return 0; fi
  systemctl --user reset-failed "$UNIT.service" 2>/dev/null
  rm -f "$RUN/exit.code"
  systemd-run --user --unit="$UNIT" --collect \
      --property="MemoryMax=$MEMORY_MAX" --property="MemoryHigh=$MEMORY_HIGH" --property=MemorySwapMax=0 \
      --property=Restart=no --property=TimeoutStopSec=60 --property=Nice=15 --property=IOWeight=20 \
      --property="WorkingDirectory=$ROOT" \
      --setenv="RUN=$RUN" --setenv="NET_BUDGET_MIB=$NET_BUDGET_MIB" --setenv="PROXY_PORT=$PROXY_PORT" \
      --setenv="DASK_THREADS=$DASK_THREADS" --setenv="BG_PAR=$BG_PAR" --setenv="EXTRACT_WORKERS=$EXTRACT_WORKERS" \
      --setenv="ERA5_PREP_WORKERS=$ERA5_PREP_WORKERS" --setenv="LEGACY_WORKERS=$LEGACY_WORKERS" \
      --setenv="TOKEN_WORKERS=$TOKEN_WORKERS" --setenv="CPUSET=$CPUSET" \
      --setenv="GPU_MIN_FREE_MIB=$GPU_MIN_FREE_MIB" --setenv="T2M_MIN_FREE_MIB=$T2M_MIN_FREE_MIB" \
      taskset -c "$CPUSET" "$ROOT/scripts/prepare_data_1p5.sh" all
  sleep 6
  systemctl --user show "$UNIT.service" -p ActiveState -p MemoryMax -p MemorySwapMax --no-pager | tr '\n' ' '; echo
  echo "logs: $LOG   (scripts/prepare_data_1p5.sh status)"
}

stop_service() {
  systemctl --user stop "$UNIT.service" && echo "$UNIT stopped (stages resume from their .done markers)"
}

show_status() {
  echo "run dir: $RUN"
  echo "service: $(systemctl --user is-active "$UNIT.service" 2>/dev/null) | exit.code: $(cat "$RUN/exit.code" 2>/dev/null || echo -)"
  for s in "${STAGES[@]}"; do
    if [ -f "$RUN/$s.done" ]; then echo "  [x] $s"; else echo "  [ ] $s"; fi
  done
  echo "inputs:   $(for y in 2018 2019 2020 2021 2022; do printf '%s=%s ' "$y" "$(count "$AIFS/data/aifs_inputs/$y")"; done)"
  echo "era5_240: $(era5_core_count)/24 core shards, $(ls "$ERA5"/era5_240_2023_*.nc 2>/dev/null | wc -l)/4 for 2023"
  echo "t2m bg:   train=$(ls "$ROOT"/outputs/bg_t2m_train_2018_2020/background_*.npz 2>/dev/null | wc -l)/4384 val=$(ls "$ROOT"/outputs/bg_t2m_val_2021/background_*.npz 2>/dev/null | wc -l)/1460"
  echo "aifs bg:  $(for d in bg_aifs_train_2018 bg_aifs_train_2019 bg_aifs_train_2020 bg_aifs_2021 bg_aifs_2022; do printf '%s=%s ' "$d" "$(ls "$AIFS/data/$d"/*.npz 2>/dev/null | wc -l)"; done)"
  echo "legacy:   $(legacy_count)/5844 samples"
  echo "tokens:   $(find "$ROOT/outputs/metar_multivar_cache" -name '20*.pt' 2>/dev/null | wc -l)/7304 samples; raw hours $(ls "$ROOT/outputs/cache" 2>/dev/null | wc -l)"
  local mem; mem=$(systemctl --user show "$UNIT.service" -p MemoryCurrent --value 2>/dev/null)
  case "$mem" in ''|*[!0-9]*|18446744073709551615) mem="-";; *) mem="$(awk -v m="$mem" 'BEGIN{printf "%.1f GiB", m/2^30}')";; esac
  echo "mem:      $mem in the service cgroup (soft $MEMORY_HIGH, hard $MEMORY_MAX, no swap)"
  echo "network:  $(tail -1 "$RUN/rate_limit_proxy.log" 2>/dev/null || echo 'proxy not started') | budget now: $(cat "$RUN/net_budget_mib" 2>/dev/null || echo "$NET_BUDGET_MIB") MiB/s"
  echo "disk:     data $(df -h "$(readlink -f "$AIFS/data")" | tail -1 | awk '{print $4" free ("$5")"}'), logs $(df -h "$RUN" | tail -1 | awk '{print $4" free ("$5")"}')"
  echo "--- driver.log (last 12) ---"; tail -12 "$LOG" 2>/dev/null
}

case "${1:-all}" in
  all) run_all ;;
  launch) launch_service ;;
  stop) stop_service ;;
  status) show_status ;;
  *)
    ensure_proxy   # 单独重跑某个阶段时同样经限速代理
    for s in "$@"; do
      if [[ ! " ${STAGES[*]} " == *" $s "* ]]; then echo "unknown stage: $s" >&2; exit 2; fi
      run_stage "$s" || exit 1
    done
    ;;
esac
