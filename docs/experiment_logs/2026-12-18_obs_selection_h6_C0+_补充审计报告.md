# obs_selection_h6 ｜ Phase C0+：邻居选择审计、数据完整性审计、评分掩码、工程补验与 C1 预注册 ｜ 补充审计报告

| 项 | 值 |
|---|---|
| 实验 ID | `obs_selection_h6`（Phase **C0+**）；计划 [`docs/OBSERVATION_SELECTION_PLAN.md`](../OBSERVATION_SELECTION_PLAN.md) @ `c8f69b1` §C0+（取代 C0 草案中冲突的指标、预算与决策规则）；前置 [C0 工程报告](2026-12-17_obs_selection_h6_C0_工程验证报告.md)（main @ `fb95b4e`）；本报告同时是 [C1 预注册协议](2026-12-18_obs_selection_h6_PhaseC1_预注册协议.md) 的依据 |
| 日期 | 运行 **2026-12-18 01:30 → 03:40**（本机 128 核 / 219 GiB / 4×RTX PRO 6000；**只用 GPU 2、3**，一作业一卡；所有长作业在 tmux 中）；报告日期 2026-12-18 |
| 分支 / 工作区 | `main`，基线 `c8f69b1`（`git pull --ff-only`，工作区干净；开始时无进程、无 tmux 会话、4 卡空闲；磁盘 NVMe 2.7 TiB / HDD 23 TiB 可用）；本轮改动在其后本地提交（§9） |
| 外部下载 | **C0+ 账本 551.4 MiB / 1 GiB**（96 个对象：ERA5 lsm 块 0.8 MiB；aircar 相邻文件 46 个、sfcshp 42 个；`c0plus/download_ledger.json` 逐对象 sha256 / 字节 / 秒 / Last-Modified）。未启动全量下载，未训练，未接入 SYNOP，未做 AIFS 预报，未修改既有结果 |
| 数据与时段 | 审计：C0 的 2020 验证 36 周期（修正读档范围后重建缓存）+ 2021-01-15 四相位 + 4 个 2020 设计周期的相邻文件；冒烟：2018–2019 拟合子集 24 周期训练、2020 36 周期验证（train 划分，非正式）；2022 不参与；2023 封存 |
| 比较臂 | 邻居配置：A 最近邻 K12/24/48、气压分层 K12/24/48；D 最近邻 K12/24/48；AD 组合。冒烟：b0、a_full、a_meta、a_wind、d_full、d_meta、ad_full、ad_meta |
| 指标与单位 | 计数、面积占比（余弦加权）、km、h、ms、MiB、GiB、CPU·h、GPU·h；RMSE：m/s、K、Pa |
| DA 标注 | 单周期；背景 AIFS-single-1.1 6 h（N320→0.25°→7×7 盒平均→1.5°），参考 ERA5 1.5°；读当次观测；评估分析场；无预报、无循环 |
| 证据路径 | `outputs/obs_selection_h6/c0plus/`（git 忽略）：`audit/`（`neighbour_audit*.csv`、`missing_by_phase.csv`、`missing_2022_00Z.csv`、`missing_cycles.csv`、`missing_monthly_rates.csv`、`archive_audit.json`、`window_audit.csv`、`window_audit_recovery_aircar.csv`、`window_fetch_plan.json`）、`mask/`（`era5_lsm_1p5.npz`、`manifest.json`、`raw/`）、`profile/`（`profile.csv/json`、`io_cold_read.json`）、`configs/`（8 臂 × 2 种子）、`runs/`、`runs_serial/`、`smoke_results_s42.json`、`resume_ad_meta_s42.json`、`evaluation/`、`download_ledger.json`、`logs/`；缓存 `outputs/obs_selection_h6/c0/cache/{aircraft,drifter}/<签名>/`。小表副本 [`obs_selection_h6_c0plus_tables/`](obs_selection_h6_c0plus_tables/) |
| 结论 | §1；剩余风险与是否可开跑 §8 |

---

## 1. 一句话

**邻居策略定为 A 最近邻 K48、D 最近邻 K24（1000 km），C1 可以开跑，但有两项须研究端先裁决**（aircar 缺档月 > 5% 的处理；见 §8）。审计发现并修正了一个影响 C0 全部漏斗数字的数据问题：NNJA 同名文件只覆盖 obs ≈ t−3h15 … t，**C0 缓存漏掉了每个窗口 3–6 h 时段的全部合规报**；生产读取范围已改为 t−6h 与 t 同名两文件（t+6h 贡献恒为 0），2020 设计周期 token 中位 A 11,907 → **19,304**、D 2,136 → **4,179**，缓存签名更新、受影响审计已重跑。评分用的 ERA5 海陆掩码已对齐 1.5°（主海洋掩码 lsm < 0.5 占面积 71.3%）。气压分层选邻虽层保留率更高，但单步 +36–48% 超出成本规则，未采用。正式评估器、A/D/AD 的 Meta/Wind/Full/B0 真实批次冒烟、恢复路径、双卡冷读吞吐均已验证。

## 2. 数据完整性审计（§2.1–2.2）

### 2.1 缺档（`missing_by_phase.csv`、`missing_2022_00Z.csv`、`missing_monthly_rates.csv`）

- **aircar 2018–2022 缺 174 周期**（清单事实）：2018 年 6、2019 年 0、2020 年 15、2021 年 32、2022 年 121。**sfcshp 0 缺档**（B2 清单 7,304 = 全部）。
- 2021 年 32 周期 = **7/8/9/10 月各 25、26 日全部四相位**（每月 8 周期，占该月 6.5%）；2022 年 121 = 3 月 22 日 00Z 1 个 + **4 月整月 120 个**。
- **2022 年 365 个 00Z 中实际缺 31 次**：3 月 22 日 + 4 月 1–30 日（8.5%）。按分析集合的月缺档率：2021 年 7–10 月各 6.5%（> 5%，**待决**）；2022 年 00Z 的 4 月 100%（**待决**）、3 月 3.2%。
- 分类：对象缺失（清单）174；解码失败 0（本地已解码 281 个文件无一失败）；合法空报 0（无一解码文件 0 报；最小 aircar 文件 86 KB 的 2018-08-12 t06 未解码）；部分覆盖与恢复见 2.2；aircft / adpupa 在同一时段缺档（2021-07-25→、2022-04 整月），说明是 NNJA 高空流族的档案缺口而非 aircar 独有。
- 相邻对象可用性（HEAD，不计流量）：174 个缺档周期中 27 个至少一个相邻对象存在、7 个两端都存在；内部周期（如 2021-07-25T06 … 07-26T12、2022-04-01T06 … 04-30T12）两端都缺，**无法恢复**。

### 2.2 时间窗与相邻文件（`window_audit.csv`、`window_audit_recovery_aircar.csv`；下载 551 MiB 内完成）

| 周期 | 源 | 同名文件 token | **修正读档（t−6h + t）token** | 变化 | 年龄 p50（同名 → 修正） | 跨文件重复组（值不一致） | t+6h 贡献 |
|---|---|---:|---:|---:|---|---:|---:|
| 2021-01-15T00（跨日） | aircar | 21,201 | 32,661 | +54% | 1.87 → 3.48 h | 8,454（0） | 0 |
| 2021-01-15T06 | aircar | 12,246 | 23,994 | +96% | 2.20 → 4.00 h | 6,848（0） | 0 |
| 2021-01-15T12 | aircar | 6,767 | 9,187 | +36% | 1.70 → 2.42 h | 2,461（0） | 0 |
| 2021-01-15T18 | aircar | 19,037 | 25,977 | +36% | 1.62 → 2.60 h | 6,237（0） | 0 |
| 2020-01-05T00 | aircar | 35,308 | 53,591 | +52% | 1.93 → 3.79 h | 15,177（0） | 0 |
| 2020-01-25T12（稀） | aircar | 8,263 | 14,476 | +75% | 1.10 → 3.07 h | 1,352（0） | 0 |
| 2020-02-25T18 | aircar | 37,682 | 51,457 | +37% | 1.95 → 3.19 h | 16,942（0） | 0 |
| 2020-01-05 / 01-15 / 01-25 / 02-25 | sfcshp | 1,967–2,083 | 3,874–4,062 | +95–99% | 见下 | 0（跨文件） | 0 |
| 2021-01-15T00 | sfcshp | 528 | 1,049 | +99% | — | 0 | 0 |

- **结构**：每个 NNJA `bufr_d` 文件 t 的 obs 范围 ≈ t−3h15 … t+3h15、到报 ≈ t−3h12 … t+30 min；窗口 (t−6h, t] 由文件 t（年龄 0–3.25 h）与文件 t−6h（年龄 2.75–6 h）共同覆盖；t+6h 文件首条 obs ≈ t+2h45，**对所有周期贡献 0**。C0 只读同名文件，slot 4–5（4–6 h）token 恒为 0、slot 3 只有约 1/4（例：2020-01-05T00 的 6 个小时槽 7,941/10,718/12,922/3,661/0/0 → 6,679/6,479/7,078/8,706/11,856/12,741）。浮标同名文件只剩前 3 个小时槽（例：2020-01-05T00 的 607/637/681/0/0/0 → 607/637/680/658/657/672），修正后年龄 p50 3.0 h、p90 5.7 h。
- **生产修正**：`common.read_range_files` 按精确文件名取 t−6h、t、t+6h（不再按文件名戳 `contains`），QC、跨文件去重、抽稀不变；`decoded_inputs` 进入缓存签名。新读取器与"把相邻文件行并入同名文件后过旧管线"逐周期 token 数完全一致（`new_reader_equals_widened` 全 True）。
- **跨文件去重**：aircar 严格集里同平台+分钟+0.001° 的跨文件重复 1,352–16,942 组/周期，**值不一致 0 组**，最早到报多来自 t−6h 文件；生产去重键再含 50 hPa 带，结果一致。sfcshp 跨文件重复 0；同文件内"同平台同分钟"多行 100–200 组（不同变量集/值），由既有去重处理。修订报：CORN=1 与 BBB 在窗口严格集内为 0。
- **恢复**：2021-07-25T00 由 07-24T18 文件恢复 3–6 h 时段（23,121 token，仅该文件）；2022-04-01T00 由 03-31T18 恢复 26,180 token；2022-03-22T00、2022-04-30T18、2021-07-26T18 的相邻文件无窗口合规报（`missing_after_adjacent`）。即 **174 个缺档周期中只有 2 个可部分恢复**，其余为真实缺失。
- **窗口下界**：新源 QC 用 `age ≤ 6 h`（含等于）：obs 恰为 t−6h:00 的报计入——A 0.19%（最大 0.8%）、D 4.0%（最大 16.6%）的 token，主要是整点报文的漂流浮标；METAR 缓存为半开区间 `(t−W, t]`。两种口径并存，写入预注册待决项（§7-3），本轮未改以免与 B2 审计漂移。
- **新息的背景时刻**：新息 = 值_n − 背景_n，背景为 **t 时刻** AIFS（`background_<t>.npz`），对窗口内早于 t 的报告是**异时差值**（无时间插值）；修正后 A token 年龄 p50 2.4–4.0 h、p90 5–5.7 h、> 3 h 占 38–68%（逐周期见 `window_audit.csv`）。此约定与 METAR 历史（同样对比 t 时刻背景）一致，写入预注册。
- 本地样本的局限：24 个拟合周期（2018–2019）的 t−6h 文件未在 1 GiB 额度内下载（除 round-1 已有的 15 日 00Z 文件），其缓存仍为同名读档；冒烟训练集因此是**混合读档**，验证集 36 周期为修正读档。全量建缓存时全部周期统一为修正读档。

## 3. 邻居选择审计（§1；`neighbour_audit.csv`，36 周期，1000 km，生产选邻代码 `_select`）

### 3.1 复现与修正后的基线

| 项 | C0（同名读档） | **C0+（修正读档）** |
|---|---:|---:|
| A / D token 中位 | 11,907 / 2,136 | **19,304 / 4,179** |
| 有邻居格点占面积 | 34.1% / 32.5% | **39.6% / 34.9%** |
| 截断率（有邻居格点中候选 > 12；面积加权） | 55.8% / 38.1% | **58.5% / 53.7%** |
| 候选连接丢弃率（K12） | 96.3% / 79.1% | **97.0% / 86.2%** |
| 每有邻居格点候选数 p50 / p95 | 15 / 1,568（A）；6.5 / 206（D） | **17.5 / 2,129（A）；12 / 403（D）** |

同名读档的审计结果保留为 `neighbour_audit_samename_only.csv`（与 C0 数字一致）。

### 3.2 各配置保留的信息（36 周期中位；面积加权，未加权值差异 < 2%）

| 源 / 配置 | 从未入选 token | 入选独立平台 / 格点 | 最大单平台占比 | 6 小时槽保留率 | 最近 / 最远入选距离 km | 层保留率 | 200–300 hPa 风覆盖 | T2M / MSLP 覆盖 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| A 最近邻 K12（C0 默认） | 65.9%（P10 47.3 / P90 78.0） | 3.3 | 0.62 | 0.83 | 396 / 689 | 0.831（候选层 ≥ 2 的格点占 46.2%） | 0.884（候选 0.919） | — |
| A 最近邻 K24 | 51.4% | 4.7 | 0.57 | 0.92 | 396 / 763 | 0.893（+6.2 pt） | 0.907（+2.3 pt） | — |
| **A 最近邻 K48** | 34.5%（P10 17.1 / P90 54.2） | 6.5 | 0.54 | 0.97 | 396 / 818 | **0.944（+11.3 pt）** | **0.915（+3.1 pt）** | — |
| A 分层 K12 | 71.4% | 3.3 | 0.63 | 0.83 | 396 / 759 | 1.000（+16.9 pt） | 0.901（+1.7 pt） | — |
| A 分层 K24 / K48 | 59.8% / 42.8% | 4.6 / 6.3 | 0.59 / 0.55 | 0.92 / 0.97 | 396 / 816–859 | 1.000 | 0.915 / 0.919 | — |
| D 最近邻 K12 | 40.6%（P10 12.0 / P90 46.6） | 1.7 | 0.77 | 0.90 | 551 / 654 | 0.970 | — | 0.782 / 0.748（候选 0.800 / 0.784） |
| **D 最近邻 K24** | 13.7%（P10 4.2 / P90 17.0） | 2.2 | 0.71 | 0.99 | 551 / 701 | 0.977 | — | 0.785 / 0.777 |
| D 最近邻 K48 | 1.7% | 2.8 | 0.67 | 1.00 | 551 / 743 | 0.986 | — | 0.797 / 0.784 |

- 相位（A K12 → K48 从未入选）：00Z 72% → 41%、06Z 60% → 29%、12Z 47% → 21%、18Z 70% → 39%；密度三分位（A K12 → K48）低 49% → 20%、中 66% → 34%、高 76% → 46%。D K12 → K24：各相位 38–42% → 13–16%。
- 实际入选索引核查（生产 `_select`）：入选均为有效 token、每格点无重复、padding 槽位 `good=False` 且不参与注意力；K12 的选择是 K24/K48 排序的前缀（分层轮取亦满足）；数值维扰动后选邻逐位相同。
- 最近入选距离（面积加权）A ≈ 396 km、D ≈ 551 km：稀疏区占了大面积，"12 近邻"在密集区只看到很局部的航迹。

### 3.3 计算成本（`profile.csv`；GPU 2 同卡同批同预热；稠密 2020-01-05T00（A 53,591 token）/ 稀疏 2020-01-25T12（14,476））

| 配置 | 单步 ms（稠密 / 稀疏） | 相对单源 K12 单步 | 相对单源 K12 显存 | 结论（≤ +15% / ≤ +20%） |
|---|---|---:|---:|---|
| A K12 / K24 / K48 | 440/377 · 443/381 · 453/392 | +0.7–1.2% · +3.0–4.1% | +3.1% · +9.3–9.7% | 通过 |
| A 分层 K12 / K24 / K48 | 651/416 · 656/420 · 665/431 | **+10–48%** | +0.3–10% | **超限**（逐层 topk 实现成本随 token 数增长） |
| D K12 / K24 / K48 | 374/374 · 378/377 · 386/386 | +0.7–0.9% · +3.1% | +3.3% · +10% | 通过 |
| AD K12/K12（默认） | 477/413 | 0 | 0 | 基准 |
| AD K12/K24 · AD K48/K24（**选定**） | 480/427 · 494/432 | +0.6–3.2% · **+3.4–3.9%** | +3.2% · **+12.8%** | 通过 |
| AD 分层 K12/K12 等 | 696/463 … | +12–46% | — | 超限 |

### 3.4 按预设规则的选型

- **A**：成本达标者 = 最近邻 K24、K48（分层全部超限）。信息规则（多层格点平均层保留率 +≥10 pt 且 200–300 hPa 风覆盖下降 ≤ 1 pt）：K24 +6.2 pt（不达标）；**K48 +11.3 pt、覆盖 +3.1 pt → 达标** → 选达标者中最快者 = **最近邻 K48**。分层 K12 的 +16.9 pt 因成本未采用（若日后有更便宜的实现可复议，但不得按 2021/2022 误差选 K）。
- **D**：K24 使未入选 token 比例下降 26.9 pt（≥ 10），T2M / MSLP 覆盖均不下降（0.782→0.785、0.748→0.777），成本达标；K48 亦达标但更慢 → **最近邻 K24**。
- **联合 AD（K48 + K24）复测**：单步 +3.4–3.9%、显存 +12.8%（相对 AD K12/K12）在限内。C1 配置已按此生成（`c0plus/configs/*_s{42,43}.json`，`neighbour_policy` 字段）。

## 4. 评分掩码（§2.3；`mask/manifest.json`）

- 来源：ARCO-ERA5 `ar/1959-2022-6h-1440x721.zarr/land_sea_mask`（ERA5 lsm，0–1，单块 blosc/lz4，块 sha256 `03111ffe4a9d…`，0.8 MiB）；网格核验：lat 90 → −90 步长 0.25（721）、lon 0 → 359.75（1440）、北极行 0、南极行 1、撒哈拉 1、中太平洋 0、全球陆地面积占比 28.6%。
- 对齐：与背景降尺度**同一函数** `box7_stride6`（0.25° 7×7 盒平均、边界 edge 填充、步长 6）→ 121×240，lat 90 → −90、lon 0 → 358.5（与 `background_20210115T00.npz` 坐标逐位一致）。输出 `era5_lsm_1p5.npz`，sha256 `644c090f127b…`。
- 掩码：**主海洋 = land_fraction < 0.5（占面积 71.3%，19,210 格）**；敏感性 < 0.1（66.8%）；陆地 ≥ 0.5 占 28.7%。C0 的"300 km 内无 METAR"海洋代理（65.2%）废止，仅作历史记录。
- ACARS 覆盖掩码：由选邻前输入 token 产生（300 km 内 ≥ 1 个合规 A token；200–300 hPa 有风子区），同周期所有臂共用（评估器 `cycle_masks`）。

## 5. 正式评估器（`scripts/eval_h6_sources.py`）

- 逐周期输出：82 通道加权 SSE 向量与分母（→ 池化 score）、global / ocean(<0.5) / ocean(<0.1) / acov300 / outside / wind200_300 六个分层的 uv250 / uv500 / uv850 / uv10 / T250 / T500 / T2M / MSLP 的 SSE 与分母（背景同列）、score、缺档标记、token 数、面积占比；`summary.json` 按组池化（RMSE = √(ΣSSE/Σden)，向量取 u/v 方差均值）并分相位；`contrasts` 做 B0−Full / Meta−Full 的 7 日块配对 bootstrap（5,000 次）与 Holm。
- 在旧 C0 冒烟权重上的管线检查（36 周期，`evaluation/pipeline_check_oldc0ckpt/`）：H6 2020-01-05T00 全球 250 hPa 风矢量 RMSE 1.198 m/s（背景 1.208），逐通道 T2M 与训练器 `metrics()` 一致（0.33226 K）。**C0 勘误**：C0 评估脚本 `uv_rmse` 的括号错误（逐格开方后求和）使 C0 小表中的 `*_uv250_ms*`、`oceanproxy_uv10_ms*` 列不是 RMSE，已作废并在 C0 报告顶部加指引；脚本已修正。

## 6. 工程补验（§3；GPU 2/3，tmux 会话 `h6c0p_gpu` / `h6c0p_gpu2` / `h6c0p_tests` / `h6c0p_eval`；配置 A K48 / D K24，修正读档缓存）

### 6.1 真实批次冒烟（seed 42，trial 256 步；训练 24 个 2018–2019 拟合周期，验证 2020 36 周期；4 个加载进程；两卡并行、一臂一卡）

| 臂 | GPU | 验证 score（背景 0.88967） | 峰值显存 MiB | 计算 s / 等待 s（256 步） | 布尔检查 | 数值敏感性（归一化最大变化） | 分支梯度（A / D） | 邻居 ID 在数值扰动下逐位相同 |
|---|---|---:|---:|---|---|---|---|---|
| b0（两源 off） | 3 | 0.869766 | 15,311 | 87 / 58.5 | 5/5 | METAR 0.045、历史 0.60 | 0 / 0（关闭） | — |
| a_full | 2 | 0.869953 | 18,019 | 106 / 58.6 | 11/11 | A 0.076 | 0.161 / 0 | ✓ |
| a_meta | 2 | 0.869858 | 18,019 | 106 / 59.3 | 11/11 | **A 0.000（逐位不敏感）** | 0.154 / 0 | ✓ |
| a_wind | 3 | 0.870002 | 18,019 | 104 / 58.1 | 11/11 | 风 0.067；**对 T 扰动逐位不敏感** | 0.160 / 0 | ✓ |
| d_full | 3 | 0.869861 | 16,423 | 96 / 56.7 | 10/10 | D 0.114 | 0 / 0.173 | ✓ |
| d_meta | 2 | 0.869745 | 16,423 | 96 / 57.7 | 10/10 | **D 0.000** | 0 / 0.174 | ✓ |
| ad_full | 2 | 0.870201 | 18,696 | 115 / 59.1 | 16/16 | A 0.068、D 0.092 | 0.167 / 0.161 | ✓ |
| ad_meta | 3 | 0.869884 | 18,696 | 115 / 59.4 | 16/16 | **A 0.000、D 0.000** | 0.158 / 0.160 | ✓ |

- 所有臂：无观测 ≡ 背景、全 off ≡ H6 路径、源 off 贡献为零、源空块 ≡ 源 off、Meta 对原值扰动逐位不敏感、checkpoint 重载逐位相同；Full 臂对数值 +1 扰动有响应；**Meta/Wind 臂的梯度经元数据路径非零**（非空路径梯度有效）；入选索引均为有效 token、每格点无重复、padding 槽不参与注意力；Meta/Full/扰动值的邻居 ID 逐位相同（配对检查：基座配对初始化、邻居 ID、有效位、样本顺序同 C0，`config.json` 签名一致）。
- 256 步 score 只证明可训练可验证，不是结果（30 epoch 的 H6 在同一 36 周期池化 score 0.802）。

### 6.2 缺档与恢复

- 受控缺档（单测 `test_archive_missing_and_decode_failed_load_as_flagged_empty_blocks`）：`archive_missing` / `decode_failed` 周期 → 空块 + 告警标记、真实空不标记、`strict_sources` 抛错、缓存文件缺失抛 `FileNotFoundError`；训练器 `evaluate` 逐周期累计 `source_archive_missing_cycles`（本轮 36 周期均为 0，C1 将看到 2021 年 32 / 2022 00Z 31 个）。
- 断点恢复（ad_meta）：100 步 → `last.pt` → 恢复至 256 步：末步相同，验证 score 0.86988434352 vs 0.86988434357（10 位一致），参数最大差 **1.9e-6**（小于运行间 4.5e-6 的 GPU 非确定性基线）。

### 6.3 双卡数据加载

- 并行（a_full 在 GPU 2，另一臂同时在 GPU 3）vs 单卡（a_full 独占 GPU 2）：计算 **0.412 vs 0.412 s/步**，数据等待 **0.229 vs 0.232 s/步**——两卡并行互不拖慢。等待偏高的原因是冒烟每 epoch 只有 24 步（每 epoch 重建加载进程的启动开销被摊到 24 步上），H6 正式运行（4,384 步/epoch）实测等待可忽略（142 s / 131,520 步）。
- 冷读（背景文件逐出页缓存，`io_cold_read.json`）：单进程 0.23–0.25 s/样本（23–24 MiB/s），双进程各 0.23–0.24 s/样本（合计 37 MiB/s，低于 HDD 50 MiB/s），4 个加载进程足以喂满 0.4 s/步的训练。

### 6.4 正式评估器与测试

- `eval_h6_sources.py` 在 8 个冒烟权重 + H6 上跑通 36 周期（`evaluation/smoke_s42/`）：分层面积 ocean 71.3% / <0.1 66.8% / acov300 18.1% / wind200_300 15.9%；池化 RMSE 例：H6 全球 250 hPa 风 1.022 m/s（背景 1.037）、海洋 T2M 0.175 K（0.199）、海洋 MSLP 20.45 Pa（22.50）； contrasts（7 日块 bootstrap 5,000 + Holm）在 36 个日期上执行。**管线检查，不是结果。**
- 全套回归：**227 过 0 败，41 未选**（224 + 3 项新增：分层选邻与计划规则的逐查询暴力实现对拍、K12 为 K24 前缀、`selected_neighbours` 有效性/唯一性/模式无关、`read_range_files` 与签名变化）；`logs/pytest_regression_c0plus.log`。

## 7. 下载 / 缓存 / 墙钟修订

| 项 | C0 估计 | **C0+ 修订** |
|---|---|---|
| 原始下载 | 116.55 GiB | 116.55 GiB；实测 551 MiB / 246 s = 2.2 MiB/s → ≈ 14.5 h |
| 解码 | ≈107 CPU·h | 不变（24 进程 ≈ 2.3 + 2.1 h） |
| token 缓存 | ≈17 GiB | **≈19.7 GiB**（A 2.49 MiB/周期、D 0.27 MiB/周期；建缓存 2.4 CPU·h） |
| 磁盘峰值 | ≈145 GiB | ≈148 GiB（同存）；分批删原始 ≈31 GiB |
| 单次训练 | A 15.8 / D 15.2 / AD 17.4 h | **A ≈ 17.0 / D ≈ 15.6 / AD ≈ 18.7 h**（profile 相对 B0 +24% / +13.5% / +36%，H6 实测 13.7 h 基线，±10%） |
| 14 次合计 | ≈225 GPU·h，2 卡 4.7 天 | **≈239 GPU·h，2 卡 ≈ 5.0 天**（不含数据准备） |
| 双卡冷读 | 未测 | 背景文件逐出页缓存后：单进程 0.23–0.25 s/样本（23–24 MiB/s），双进程各 0.23–0.24 s/样本（合计 37 MiB/s < 50 MiB/s），4 个加载进程即可喂满 0.4 s/步的训练（`io_cold_read.json`） |

## 8. 剩余风险与是否可开跑

**可开跑条件已满足的部分**：双源管线、修正读档、邻居策略（A K48 / D K24）、海陆掩码、覆盖定义、评估器、恢复路径、双卡吞吐、预算均有实测依据；C1 配置与预注册协议已冻结（哈希见协议 §1）。

**须研究端先裁决（预注册 §7）**：
1. **aircar 缺档月 > 5%**：2021 年 7–10 月各 6.5%、2022 年 4 月 100%。建议保留分母、空支路训练、结果分列并另报剔除敏感性；若要求剔除，则 2021/2022 的主检验分母改为 1,428 / 334 并在协议中写明。
2. 拟合周期的本地缓存仍为同名读档（仅影响本轮冒烟，不影响 C1 全量）；C1 全量重建后须复核 36 个设计周期 token 中位 ≈ 19,304 / 4,179 并记录新签名。
3. 气压分层选邻的实现成本（+36–48%）是本实现的性质；若研究端希望保留该选项，需先优化实现再按同一规则复测，不得绕过成本规则。
4. 异时新息（背景 t vs 报告年龄 ≤ 6 h）是既定约定，修正读档后 A 的年龄分布明显变老（p50 2.4–4.0 h）；对 A 的 T/u/v 新息的影响未单独评估（本轮不做实验）。
5. 2022 年只有 00Z；D 的风仍屏蔽（主指标改为海洋 T2M / MSLP）；Meta/Wind 臂的收益方向未知（本轮冒烟不作结论）。

**本轮不做**：正式训练、全量下载、SYNOP、AIFS 预报、按误差选邻居。完成 C0+ 后暂停，等待正式训练批准。

## 9. 交付清单与可复制命令

**代码**（新增/修改）：`src/offgrid_da/obs_selection/c0plus.py`（路径、1 GiB 账本、HEAD/下载）；`src/offgrid_da/obs_sources/common.py`（`read_range_files`）、`aircraft.py` / `drifter.py`（按精确文件名读 t−6h/t/t+6h，漏斗记录 `rows_by_file`）、`cache.py`（输入含 C0+ 解码文件，`decoded_inputs` 入签名，`resolved_params`）；`src/offgrid_da/models/multisource_analysis.py`（`_select` 生产选邻：最近邻 / 气压分层轮取、`selected_neighbours` 审计接口）、`source_branch.py`（`selection` / `band_edges`）；`scripts/h6_sources_lib.py`（邻居策略配置、按当前代码签名取缓存）；`scripts/train_h6_sources.py`（邻居一致性、Wind 模式检查）；`scripts/eval_h6_sources.py`（正式评估器）；`scripts/c0plus_{mask,archive_audit,window_audit,neighbour_audit,profile,smoke}.py`；`scripts/run_h6_sources_c0.py`（勘误修正）；`tests/test_h6_sources.py`（+3 项）。

```bash
.venv/bin/python scripts/c0plus_mask.py                                   # ERA5 lsm → 1.5° 掩码（账本）
.venv/bin/python scripts/c0plus_archive_audit.py                          # 缺档清单（仅清单 + HEAD）
tmux new-session -d -s h6c0p_window 'cd <repo> && .venv/bin/python scripts/c0plus_window_audit.py fetch'   # 相邻文件下载 + 解码（551 MiB）
.venv/bin/python scripts/c0plus_window_audit.py analyse                   # 同名 vs 合并相邻 vs 新读取器
.venv/bin/python -m offgrid_da.obs_sources.cache aircraft && .venv/bin/python -m offgrid_da.obs_sources.cache drifter   # 修正读档缓存
tmux new-session -d -s h6c0p_audit 'cd <repo> && OMP_NUM_THREADS=24 .venv/bin/python scripts/c0plus_neighbour_audit.py'   # 邻居审计（CPU）
tmux new-session -d -s h6c0p_prof 'cd <repo> && CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/c0plus_profile.py --gpu 2'  # 成本（GPU 2）
.venv/bin/python scripts/c0plus_smoke.py configs --max-tokens-aircraft 48 --max-tokens-drifter 24 --selection nearest
tmux new-session -d -s h6c0p_gpu 'cd <repo> && CUDA_VISIBLE_DEVICES=2,3 .venv/bin/python scripts/c0plus_smoke.py smoke --gpus 2 3 --arms a_meta a_wind d_meta ad_meta a_full d_full ad_full b0'
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/c0plus_smoke.py resume --gpu 2 --arm ad_meta
.venv/bin/python scripts/c0plus_smoke.py io --n-files 48                   # 双卡冷读
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/eval_h6_sources.py --groups b0=h6:<H6 best.pt>:42 a_full=src:<ckpt>:<cfg.json> ... --split train --indices-json <idx> --out <dir>
.venv/bin/python -m pytest tests -m "not slow and not requires_gcs" -q
```

**交接**：实验 ID `obs_selection_h6` ｜ 阶段 **C0+ 已完成评估，等待研究端裁决预注册 §7 并批准 C1** ｜ 服务器端执行 → 下一接手端 研究端 ｜ 分支 `main`，基线 `c8f69b1`，交付 SHA 见提交记录 ｜ 计划 §C0+、本报告、预注册协议、证据 `outputs/obs_selection_h6/c0plus/` ｜ 已验证 §2–§6；限制 §8 ｜ 下一步：裁决缺档规则后启动 C1（14 次、2 卡 ≈ 5.0 天）；停止条件：源全空、泄漏、掩码错位、超预算、未解释缺档超限。
