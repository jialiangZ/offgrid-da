# Dataset V2 — 使用说明（方案 E-v2：D4.2 独立验证 + D5 自动构建）

> 版本 `E-v2` ｜ 计划 [`DATASET_V2_PLAN_E_D42_D53.md`](DATASET_V2_PLAN_E_D42_D53.md) @ `216bb6b`（Issue #6；沿用 [`DATASET_V2_PLAN_E.md`](DATASET_V2_PLAN_E.md) @ `b4eb73b` 第 1、3–6 节与 R1、R3–R7；[C+ 计划](DATASET_V2_CPLUS_PLAN.md) @ `ffb17d8`）｜ 报告 [`experiment_logs/2026-12-21_dataset_v2_cplus_方案E复核与构建报告.md`](experiment_logs/2026-12-21_dataset_v2_cplus_方案E复核与构建报告.md)（E-v1 D4.1 报告 [`…方案E数据构建与冻结报告.md`](experiment_logs/2026-12-21_dataset_v2_cplus_方案E数据构建与冻结报告.md)）｜ 小表 [`experiment_logs/dataset_v2_plan_e_tables/`](experiment_logs/dataset_v2_plan_e_tables/)

本页回答"怎么用、现在到哪"。路径相对仓库根；`outputs/` 不入库，HDD 大文件以清单 sha 核对。

## 1. 状态（2026-12-23）

| 阶段 | 状态 |
|---|---|
| D4.1（E-v1） | 完成；R2 校准 FAIL 记录保留（`20261221/`，只读），不追认 |
| D4.2a 复算 | 完成：31/19,680、36、55 全部重现；复核账目 31 次 = 8 持续 + 25 新增 = 33（全量重扫）；替代规则 3/410（仅 5 日）与 0/410（合并）精确重算，旧 2/410 勘误 |
| D4.2b E-v2 | **VALIDATED**：2019 年 96 比较锁定阈值（`T = 2 × linear quantile(0.999)`，零→严格零）；2020 年 32 新周期首检主判据零超限、1 项 abs_max 报警、无漂移；合成故障 17/17；离线回归 410 过 |
| 放行 | **READY_FOR_D5**（最终签名 `d7328640…`，第 19 次签发，流水线代码 sha `493ce414…`；绑定计划/代码/输入/阈值/设备/证据 sha；每次重签 120 月逐件复核，数值证据文件 sha 自首签未变）；`ratify-thresholds` 已撤回 |
| D5.0–D5.3 | **全部完成**：D5.0 PASS；D5.1 120 月 / 14,612 对；D5.2 **NC_READY**（12-22 22:05）；D5.3 2023 制备完成并**封存**（`prep2023/SEALED.json`，12-23 18:10）；见报告 §5；运行根 `outputs/dataset_v2_plan_e/20261221b/` |
| D5.3b 封存收尾 | **CLOSEOUT_PASS（12-23 20:25）**：F1–F4 修复（2023 入口权限拒绝先于路径 / IO；`seal2023` 受验证事务且永不覆写；METAR 三列回填；公开 NC 加载器仅终态）；READY 第 20 次签发 `1b6ffde3…`；后继证书 `c6e501d6…`（`prep2023/closeout/CURRENT.json`），原 `SEALED.json` 保留为守卫；见 [D5.3b 报告](experiment_logs/2026-12-23_dataset_v2_cplus_D53b_封存收尾报告.md)；非 READY_FOR_D6 |
| 2023 材料（只读、评分封存） | 背景 1,460 对 `prep2023/months/<月>/backgrounds/`（年度清单 `backgrounds_manifest.json`）；ERA5 身份 `era5_identity.json`；METAR 视图 `prep2023/v1root/cycles/metar/2023/*.npz`（1,460）；NNJA 视图 `prep2023/v1root/cycles/{aircraft,drifter}/2023/*.npz`（aircraft 1,095 ok / 10 partial_archive / 355 archive_missing，drifter 1,460 ok）；周期状态表 `prep2023/tables/`（complete 1,095 / complete_without_acars 1,460 / non_complete 365；**METAR 三列的正确值在 D5.3b 候选表 `closeout_d53b/20261221b/candidate/tables/cycles_2023_status.csv`**，原表三列为空，已由后继证书记录）；封存后 `prep2023` 入口与所有通用入口拒绝 2023（`SealedError` / `AuthorizationError` 先于任何路径 / IO） |

## 2. 分区与访问

- 可信日历：C+ 签名日历 `outputs/dataset_v2_cplus/20261220/split_calendar.json`（26,300 周期，签名 `ab543db6…`，加载时验证）；活动视图 2008–2023 共 23,376 周期（四相位各 5,844），签名 `8467e924…`。
- 角色：2008–2017 nc_train，2018–2020 da_train，2021 validation，2022 historical（仅元数据），2023 primary_test（仅隔离制备，评分封存）；2024–2025 不在活动清单。
- **唯一读取入口**：`offgrid_da.dataset_v2.plan_e.binding.Binding(purpose)`。调用方只给 sample_id 与制品类型；角色、规范路径、签名全部由可信日历 + 已发布清单解析；打开前检查角色/用途白名单、跨年依赖白名单（仅 2008←2007、2023←2022 首 12 h）、符号链接逃逸、未发布/过期 sha；打开后核对内嵌时间与内容 sha。**禁止凭调用方日期放行**。
- 用途：`nc_fit`（仅 2008–2017 背景+目标）、`nc_prep`（月构建）、`replay_2019` / `calibration_2019`（E-v1）、`prep2023`（材料化/解码/完整性，禁止误差与新息统计；需 READY + NC_READY + 临时 OPEN 标记，任何退出即关闭）、`loader_nc`、`metadata`；`loader_test` 不授予任何访问。
- **放行门禁**：`release.require_ready()` 是 CLI、库、恢复与自动队列共用的唯一检查——放行记录签名绑定 E-v2 计划 SHA、流水线代码 sha、输入清单、阈值、设备环境、状态与独立验证/复算/故障注入/离线回归证据 sha；任一漂移即拒绝（需新 D4.2 裁决）。

## 3. 产物与加载器（冻结后生效）

- 运行根：HDD `/home/user/hdd/jialiang/offgrid-da/data/dataset_v2_plan_e/<run_id>/`（逻辑 `outputs/dataset_v2_plan_e/<run_id>/`，设备标记 + realpath 守卫）。目录：`frames/`（可再生暂存帧，按月轮换）、`months/<Y-M>/`（`raw/state_*.npz` → 硬链接 `backgrounds/background_*.npz` + 原子 `manifest.json` + `PUBLISHED`）、`era5/full/`（2008–2016；2017–2023 只读绑定 `arches/era5_240/full`）、`stats/`、`freeze/`、`prep2023/`、`ledger/`、`logs/`。
- 背景：`background_<YYYYMMDDTHH>.npz`，surface [4,1,121,240]、level [6,13,121,240]、lat 90→−90、lon 0→358.5、pressure 50…1000，float32，物理单位；帧 t−12 h / t−6 h → AIFS-single-1.1 +6 h（sha `6acedcd2…`）。
- 统计：`stats/state_stats.json`（82 通道均值/标准差，仅 nc_train，fit_years 签名）与 `stats/loss_weights.json`（da_09 同公式 `error_balanced.fit_weights`，物理/归一化 MSE、权重、尺度、基准 score）。旧 da_09 权重与 2018–2020 统计不参与。
- 加载器：`from offgrid_da.dataset_v2.plan_e import loader; s = loader.load_nc_stats(); ds = loader.NCLoader(); item = ds["20080115T00Z"]` → `background` / `target`（物理量）与 `*_normalized`；状态非 `NC_READY`、签名不符、或请求 2018+ 的 ID 均在打开前拒绝。

## 4. 命令

```
OFFGRID_DA_PLAN_E_RUN_ID=20261221b .venv/bin/python scripts/dataset_v2_plan_e.py d0                  # 协议登记（新运行根）
.venv/bin/python scripts/dataset_v2_plan_e.py d42a                                               # D4.1 复算（只读 20261221/）
.venv/bin/python scripts/dataset_v2_plan_e.py calibrate-e2                                       # E-v2 阈值锁定 + 合成故障
tmux new-session -d -s plan_e_val20 'cd <仓库> && .venv/bin/python scripts/dataset_v2_plan_e.py validate-2020 --gpu 3'
.venv/bin/python scripts/dataset_v2_plan_e.py issue-ready --regression <离线回归 json>              # READY_FOR_D5（唯一放行入口）
systemd-run --user --unit=plan_e_supervisor --property=Restart=on-failure --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 \
    --property=WorkingDirectory=<仓库> --setenv=OFFGRID_DA_PLAN_E_RUN_ID=20261221b bash scripts/dataset_v2_plan_e_supervisor.sh   # 串行 D5.0→D5.3
.venv/bin/python scripts/dataset_v2_plan_e.py status                                             # 放行状态、阶段、预算、账本
.venv/bin/python scripts/dataset_v2_plan_e.py export-tables
.venv/bin/python scripts/dataset_v2_plan_e.py prep2023 --i-accept-prep-only --gpu 3   # D5.3 制备（需 NC_READY + 临时 OPEN；封存后拒绝）
.venv/bin/python scripts/dataset_v2_plan_e.py seal2023 && .venv/bin/python scripts/dataset_v2_plan_e.py status2023  # 关闭入口（受验证事务，仅未封存时）/ 查看产物
.venv/bin/python scripts/dataset_v2_plan_e.py closeout2023 --plan-commit <sha> --regression <json> --negative-tests <json> --audit <json> [--apply]   # D5.3b metadata-only 后继证书（dry-run 默认；原封存保留）
# 暂停：touch outputs/dataset_v2_plan_e/20261221b/STOP（安全边界暂停，移除后恢复）；阻断：BLOCKED_* 需人工清除；旧 E-v1 看门狗与 ratify-thresholds 已废弃
```

恢复：监督服务重启后先核对证据，已完成阶段跳过；帧按"已存在即跳过"、背景按"已存在即跳过"续跑；任何中断后每件重新 sha + 加载校验（无账本 sha 的文件视为未验证）；月份失败至多重试 2 次后 `BLOCKED_PROCESS`（不复活）；下载领先处理 ≤ 1 月；`STOP` 在安全边界暂停。

## 5. 不做的事

不补 ACARS 缺档、不处理 2024–2025、不训练、不选模、不评分、不改默认 NC；2023 仅制备与完整性核查。
