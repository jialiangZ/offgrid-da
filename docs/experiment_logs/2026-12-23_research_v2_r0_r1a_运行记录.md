# research_v2_r0_r1a ｜ 运行记录（R0 预检 → R1a Arches-only 十年 NC）

| 项 | 值 |
|---|---|
| 实验 ID | `research_v2_r0_r1a`（D6 前半段；继承 Phase 1A.2 调查） |
| 执行计划 | [`docs/RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md`](../RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md) @ `de7163bf8865b443a5cee74e4651160450e72835`（内容 sha `349b75db…`；索引提交 `4603c90`）；研究端指定基线 `main@9c3b772` |
| 记录日期 / 运行区间 | **2026-12-23** 起（CST）；UTC 运行 ID `20261223T144428Z`；同步 `origin/main` 自 `9c3b772` → `4603c90`（仅 fast-forward；用户本地 `AGENTS.md` 修改保留未提交） |
| 运行根 | HDD `/home/user/hdd/jialiang/offgrid-da/data/research_v2_r0_r1a/20261223T144428Z/`（逻辑 `outputs/research_v2_r0_r1a/20261223T144428Z/`，设备 `st_dev 2048 /home/user/hdd`，权限 775；独立研究根，不在旧数据根 `dataset_v2_plan_e/` 下；NVMe 新增 0） |
| 数据 | NC train 2008–2017 **14,612**（每相位 3,653；D5 运行 `20261221b` 终态 NC_READY）；2021 validation **1,460**（每相位 365）；R0.2 固定 8 个 2020 周期；2022/2023 仅元数据（2023 SEALED） |
| 设备 / 并行 | 仅物理 GPU 2 或 3，单卡串行，`CUDA_VISIBLE_DEVICES` 钉索引或 UUID、进程内 `cuda:0`；GPU 0/1 禁用；≤4 CPU worker；MemoryHigh ≤48 GiB；HDD 峰值 ≤20 GiB；预算 36 GPU·h（R0 ≤2 / R1a ≤34） |
| 状态机 | `PREREGISTERED → R0_PASS/READY_FOR_R1A → R1a.0_PASS → A0_s42 → [optional_A1_s42] → A*_s43 → R1A_CANDIDATE_PASS | MANUAL_REVIEW | INCONCLUSIVE | BLOCKED` |
| 当前状态 | **见 §9 进度表** |

## 0. 阅读指引

本记录按门禁顺序追加：每个门禁一节，给出命令、证据路径、结果与裁决；小表同步到 [`research_v2_r0_r1a_tables/`](research_v2_r0_r1a_tables/)（`INDEX.json` 记录 HDD 来源路径与 sha256），大文件、checkpoint 与完整日志留 HDD。本记录只写"做了什么、看到什么"；科学叙述与最终裁决见同目录的 Arches 泛化与冻结报告（R1a 完成后撰写）。

## 1. R0.0 ｜ 封存、输入合同与预注册（2026-12-23 22:49–22:51 CST）

**命令**：`.venv/bin/python scripts/research_v2_r0_prereg.py`（元数据读取；`numpy.load` / `xarray.open_dataset` / 数值后缀 `Path.read_bytes` 全部替换为守卫，触发即失败）。

**version_audit.json**（`R0.0.1`）：
- READY_FOR_D5 第 20 次签名 `1b6ffde3be94e34f…` = `release/release.json` 字段 = `require_ready()` 复核；流水线代码 sha 当前 `772b4ae07e0051b1…` = 放行记录绑定值（D5 代码未改）。
- 终态 NC_READY：`freeze/NC_status.json` status `NC_READY`、`reload_ok true`、无 pending、`NC_READY.json` 与之逐字段相同、`nc_terminal` 为真；冻结绑定放行签名 `c46743745f7461a1…`；14,612 样本 / 每相位 3,653 / ID 唯一 / 跨月帧连续；**120 份月清单文件 sha 全部与冻结记录一致**，清单 ID 集合与可信日历 nc_train 精确相等（ID sha `e895bfdb…`）。
- 统计文件 sha：`state_stats.json` `f5c5902a…`、`loss_weights.json` `78468c70…`（与计划及冻结记录一致）；fit 年份 2008–2017、14,612 周期、82 通道、10 组权重。
- 2023 封存链：原 `SEALED.json` `bbdf609c…`；作废前序 `SEALED_superseded_1_…` `bde3d1f4…`；后继 `seal_successor_v1.json` `c6e501d6…`；`closeout/CURRENT.json` 指向后继且前序 sha = 原封存；`OPEN` 不存在；`prep_permit` = sealed / closed；2023 数值读取 **0**。
- 旧 supervisor：`systemctl --user list-units plan_e*` 为空，无 D5 进程；D5 账本 GPU 累计 14.65 h（只读记录）。

**calendar_audit.json**（`R0.0.2`）：可信日历签名 `ab543db6…` 复算一致（26,300 周期）；活动视图签名 `45eba715…`（23,376；nc_train 14,612 / da_train 4,384 / validation 1,460 / historical 1,460 / primary_test 1,460）；2008–2017 与 2021 每日四相位完整（3,653 / 365 天）；**2021 的 1,460 ID 与 V1.0.1 冻结 val 逐条相等**，V1 sha 按 `freeze.py` 公式复算 = `bc7d361f…`；2018–2020 assembled 清单（sha `a9ba025a…`，与 D4.2b 记录一致）精确包含 4,384 个日历 ID；2022/2023 数值访问 0。

**两张八行表**：`calendar_a_time_availability.csv`（表 A，时间可用性元数据）、`calendar_b_writeback.csv`（表 B，写回样本）。表 A 审计结论（依据 ECMWF ERA5 文档与 Hersbach et al. 2020 §2.2：ERA5 4D-Var 为 12 小时窗 09–21Z 与 21–09Z）：目标场 t 的同化窗在 t 后 **+9 h（00/12Z）或 +3 h（06/18Z）** 关闭；背景的 t−6h 输入帧其同化窗相对 t 的关闭时刻为 **−3 h（00/12Z 周期）或 +3 h（06/18Z 周期）**——即计划要求特别审计的"06/18Z 的 ERA5 t−6 同化窗晚于 t"**成立**（4/4 个 06/18Z 行）。ERA5 实际可用时间 = UNKNOWN（最终 ERA5 滞后数月、ERA5T 约 5 天），整条链明确 **retrospective**，不冒称实时。观测窗 (t−6h, t] 与到报截止 t+30 min 仅引用日历规则，不读报文。

**aifs_lock.json**（`R0.0.3`）：checkpoint `6acedcd2…`（993,937,386 B）= 计划 = 合同；合同 `aifs_single_1_1_6h_contract.json` sha 记录；AIFS venv 现版本 torch 2.8.0+cu128 / anemoi-inference 0.6.3 / anemoi-models 0.5.0 / earthkit-regrid 0.4.0 / numpy 2.5.4 / TF32 matmul false · cudnn true，与 D4.2b 前向记录逐项相同；重网格权重矩阵（D4.2b 8 周期记录唯一，且 = E-v1 2019 校准记录）：`in_0p25_to_n320_linear 7b6bbe37…`、`out_n320_to_0p25_linear fd804ec5…`；90 输入通道顺序 = `run_aifs_background.input_channel_names()`；forcing 常量 `constants_0p25.npy.zst` sha 记录；R0.2 所需 16 个 2020 帧全部在位（HDD `data/aifs/aifs_inputs/2020/`，各约 205 MB；D4.2b 前向记录已载其 sha，R0.2 前向时复核）。

**protocol.json**（sha `a29e3e19ea377cfb…`）与 **preregistration.json**：计划路径/提交/内容 sha、基线、git HEAD、D5 运行根与全部数据/门禁签名、两表、种子（A0 42 / A1 42 / A* 43）、结构与配方、阈值、bootstrap、预算、验收门、状态机、作业与恢复策略、AI 辅助披露方式。数值打开守卫触发 **0** 次。首次运行因 AIFS 锁定项读取了不存在的校准记录路径而 `ok=false`（`weight_matrices` 为空），修正为 D4.2b 前向记录后通过——账本保留了三次记录（append-only），数值证据未受影响。

裁决：**R0.0 预注册完成**（`PREREGISTERED`）。预注册在新增校验 / 数值运行 / 训练之前提交。

## 2. R0.1 ｜ 研究读取门禁与统计适配

（待填）

## 3. R0.2 ｜ 固定八周期 AIFS 原生写回冒烟

（待填）

## 4. R0.3 ｜ 预检与 R0_PASS

（待填）

## 5. R1a.0 ｜ 试运行、资源门与旧 A 参照

（待填）

## 6. R1a.1–R1a.2 ｜ 正式训练矩阵

（待填）

## 7. R1a.3 ｜ 评价、门禁与候选冻结

（待填）

## 8. 资源账本与现场作业

| 项 | 值 |
|---|---|
| GPU·h（R0 / R1a / 合计） | 0 / 0 / 0（截至 R0.0） |
| HDD 新增 | < 1 MiB（prereg 小表） |
| NVMe 新增 | 0 |
| 2022 / 2023 数值读取 | 0 / 0（SEALED 与 CURRENT 字节未动） |
| DA / 预报技巧评分 | 0 |
| tmux 会话 | 无 |

## 9. 进度表

| 门禁 | 状态 | 时间 (CST) | 证据 |
|---|---|---|---|
| R0.0 预注册 | ✅ 完成（`PREREGISTERED`） | 2026-12-23 22:51 | `prereg/`（HDD）；小表 `research_v2_r0_r1a_tables/prereg/` |
