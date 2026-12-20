# Dataset V2 — 使用说明（方案 E，E-v1）

> 版本 `E-v1` ｜ 计划 [`DATASET_V2_PLAN_E.md`](DATASET_V2_PLAN_E.md) @ `b4eb73b`（接续 [C+ 计划](DATASET_V2_CPLUS_PLAN.md) @ `ffb17d8` 与 [D0–D4 审计](experiment_logs/2026-12-20_dataset_v2_cplus_数据可用性与扩充成本审计报告.md)）｜ 报告 [`experiment_logs/2026-12-21_dataset_v2_cplus_方案E数据构建与冻结报告.md`](experiment_logs/2026-12-21_dataset_v2_cplus_方案E数据构建与冻结报告.md) ｜ 小表 [`experiment_logs/dataset_v2_plan_e_tables/`](experiment_logs/dataset_v2_plan_e_tables/)

本页回答"怎么用、现在到哪"。路径相对仓库根；`outputs/` 不入库，HDD 大文件以清单 sha 核对。

## 1. 状态（2026-12-21）

| 阶段 | 状态 |
|---|---|
| D4.1 R1–R7 | **完成**：逐通道验收、32 周期校准协议与执行、缺件拒绝、覆盖分类、V1 对账勘误、资源账本、权限绑定；测试 27 项 |
| R2 校准判定 | **FAIL（门禁）**：身份项全部通过、无系统偏差、环境一致；但锁定阈值规则（校准集新-新上界 ×1.5）在独立验证集上有 31 项超限（19,680 个统计量的 0.16 %），同输入复核后仍 33 项 → **批量发布停止**，阈值规则提交研究端修订（报告 §4） |
| D5.0 / D5.1 / D5.2 / D5.3 | **未启动**（等待阈值批准；续跑点见 §5） |

## 2. 分区与访问

- 可信日历：C+ 签名日历 `outputs/dataset_v2_cplus/20261220/split_calendar.json`（26,300 周期，签名 `ab543db6…`，加载时验证）；活动视图 2008–2023 共 23,376 周期（四相位各 5,844），签名 `8467e924…`。
- 角色：2008–2017 nc_train，2018–2020 da_train，2021 validation，2022 historical（仅元数据），2023 primary_test（仅隔离制备，评分封存）；2024–2025 不在活动清单。
- **唯一读取入口**：`offgrid_da.dataset_v2.plan_e.binding.Binding(purpose)`。调用方只给 sample_id 与制品类型；角色、规范路径、签名全部由可信日历 + 已发布清单解析；打开前检查角色/用途白名单、跨年依赖白名单（仅 2008←2007、2023←2022 首 12 h）、符号链接逃逸、未发布/过期 sha；打开后核对内嵌时间与内容 sha。**禁止凭调用方日期放行**。
- 用途：`nc_fit`（仅 2008–2017 背景+目标）、`nc_prep`（月构建）、`replay_2019` / `calibration_2019`、`prep2023`（材料化/解码/完整性，禁止误差与新息统计）、`loader_nc`、`metadata`；`loader_test` 不授予任何访问。

## 3. 产物与加载器（冻结后生效）

- 运行根：HDD `/home/user/hdd/jialiang/offgrid-da/data/dataset_v2_plan_e/<run_id>/`（逻辑 `outputs/dataset_v2_plan_e/<run_id>/`，设备标记 + realpath 守卫）。目录：`frames/`（可再生暂存帧，按月轮换）、`months/<Y-M>/`（`raw/state_*.npz` → 硬链接 `backgrounds/background_*.npz` + 原子 `manifest.json` + `PUBLISHED`）、`era5/full/`（2008–2016；2017–2023 只读绑定 `arches/era5_240/full`）、`stats/`、`freeze/`、`prep2023/`、`ledger/`、`logs/`。
- 背景：`background_<YYYYMMDDTHH>.npz`，surface [4,1,121,240]、level [6,13,121,240]、lat 90→−90、lon 0→358.5、pressure 50…1000，float32，物理单位；帧 t−12 h / t−6 h → AIFS-single-1.1 +6 h（sha `6acedcd2…`）。
- 统计：`stats/state_stats.json`（82 通道均值/标准差，仅 nc_train，fit_years 签名）与 `stats/loss_weights.json`（da_09 同公式 `error_balanced.fit_weights`，物理/归一化 MSE、权重、尺度、基准 score）。旧 da_09 权重与 2018–2020 统计不参与。
- 加载器：`from offgrid_da.dataset_v2.plan_e import loader; s = loader.load_nc_stats(); ds = loader.NCLoader(); item = ds["2008011500Z"]` → `background` / `target`（物理量）与 `*_normalized`；状态非 `NC_READY`、签名不符、或请求 2018+ 的 ID 均在打开前拒绝。

## 4. 命令

```
.venv/bin/python scripts/dataset_v2_plan_e.py d0            # 协议登记（环境、存储、GPU、日历、链 SHA）
.venv/bin/python scripts/dataset_v2_plan_e.py d41           # R4 覆盖分类 + R5 对账 + R6 资源计划
.venv/bin/python scripts/dataset_v2_plan_e.py calibrate --gpu 3      # R2（tmux）
.venv/bin/python scripts/dataset_v2_plan_e.py ratify-thresholds --file <json> --authority "<Issue/commit>"   # 研究端批准阈值修订
tmux new-session -d -s plan_e_dl  'cd <仓库> && .venv/bin/python scripts/dataset_v2_plan_e.py download-loop'
tmux new-session -d -s plan_e_d50 'cd <仓库> && .venv/bin/python scripts/dataset_v2_plan_e.py d50 --gpu 3'
tmux new-session -d -s plan_e_proc 'cd <仓库> && .venv/bin/python scripts/dataset_v2_plan_e.py process-loop --from 2008-02'
systemd-run --user --unit=plan_e_watchdog --property=Restart=always bash scripts/dataset_v2_plan_e_watchdog.sh   # 看门狗：按序维持以上三个会话
.venv/bin/python scripts/dataset_v2_plan_e.py status        # 月份状态、预算、账本
.venv/bin/python scripts/dataset_v2_plan_e.py freeze        # D5.2：统计、冻结、重载测试
.venv/bin/python scripts/dataset_v2_plan_e.py prep2023 --i-accept-prep-only [--step ...]   # D5.3（封存后拒绝）
.venv/bin/python scripts/dataset_v2_plan_e.py seal2023
```

恢复：帧按"已存在即跳过"、背景按"已存在即跳过"续跑；任何中断后每件重新 sha + 加载校验（无账本 sha 的文件视为未验证）；月份隔离；`STOP` 文件暂停（看门狗不再重启会话）。

## 5. 不做的事

不补 ACARS 缺档、不处理 2024–2025、不训练、不选模、不评分、不改默认 NC；2023 仅制备与完整性核查。
