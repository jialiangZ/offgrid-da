# obs_selection_h6 ｜ B2 补充筛选（B2.1–B2.4）：飞机资料复核、S1/S2 补查、S5/S6/S3 时刻与成本核查、十一类候选综合评估 ｜ 复核报告

| 项 | 值 |
|---|---|
| 实验 ID | `obs_selection_h6`（B2）；计划 [`docs/OBSERVATION_SELECTION_PLAN.md`](../OBSERVATION_SELECTION_PLAN.md) @ `e2ef36b`（§B2.1–B2.4）；首轮报告 [`2026-12-16_obs_selection_h6_PhaseAB_审计与筛选报告.md`](2026-12-16_obs_selection_h6_PhaseAB_审计与筛选报告.md)（main @ 2d27210，**原文与产物只读**） |
| 日期 | 运行 **2026-12-16 23:10 → 12-17 04:40**（本机 128 核 / 219 GiB / 4×RTX PRO 6000；GPU 1 仅用于合并支路冒烟）；报告日期 2026-12-17 |
| 分支 / 工作区 | `main`；`git pull --ff-only` 至 `e2ef36b`；开始时工作区干净、无运行中的训练/评估作业（Step 8.5 保持暂停）；本轮改动在其后本地提交（§9） |
| 配置与模型版本 | **无 checkpoint 参与、无训练**。代理只用 ERA5 1.5° 分析、AIFS-single-1.1 6 h 背景与原始观测（2018–2019 拟合、2020 验证）；冒烟用未训练 `MultisourceAnalysisModel` Tiny（随机初始化 seed 42）。解码环境：隔离 `venv-bufr`（pybufrkit 0.2.26） |
| 数据与时段 | **清单**：NNJA `sfcshp`/`adpsfc` 2018–2022 全部对象（仅列元数据）；NNJA-AI `gs://nnja-ai` 分区清单。**下载**：B2 独立账本 4 GiB 上限，实用 2,740.5 MiB（首轮 2,042.8 MiB 只读、硬链接复用 14 个对象计 0 字节；累计 4,783.3 MiB）。**冻结样本**：2020 验证 36 个日期（每月 5/15/25 日，UTC 小时 = 6×[(月序号+日序号) mod 4]，每相位 9、每季 9）；拟合 2018–2019 同设计 24 周期（飞机、地面流）；工程核验 2021-01-15 四相位；2022 不参与筛选；2023 封存 |
| 比较臂 | 飞机：base / meta / wind（只开 u/v 与其新息）/ full（再加 T）；同容量 HistGradientBoosting、同一合并样本（QC + 跨流去重后）；S1/S2：base / meta / real_wind / real_full；冒烟：H6 vs H6+合并飞机支路（56k token） |
| 指标与单位 | RMSE（K / m·s⁻¹ / Pa）与相对改善 %（相对 base 与相对 meta）；按日期池化 SSE；日期配对 bootstrap 5,000 次（n=36）；计数、独立平台、分钟、面积占比、GiB、CPU·h、ms、MiB |
| DA 标注 | 单周期；背景 AIFS-single-1.1 6 h（N320→0.25°→盒平均→1.5°），参考 ERA5 1.5°；H6 = 读当次 METAR 的 6 h 逐小时序列基线；本轮**不运行 AIFS 起报、不训练、不改首轮缓存**；S5 仍受 t+30 min 到报截止 |
| 证据路径 | `outputs/obs_selection_h6/b2/`：`sample_manifest.json`、`download_ledger.json`、`source_inventory_b2_streams{,_monthly}.csv`、`nnja_inventory_b2_streams.json`、`aircraft_qc.csv`、`aircraft_cross_stream_sensitivity.csv`、`aircraft_units.json`、`proxy_by_date.csv`、`proxy_by_date_detail.csv`、`proxy_aircraft_manifest.json`、`coverage_s1.csv`、`coverage_s2.csv`、`surface_fields.json`、`proxy_surface.csv`、`proxy_surface_by_date.csv`、`satwnd_thinning.{csv,json}`、`ascat_receipt_evidence.json`、`s3_time_evidence.json`、`thinning.csv`、`smoke_merged_branch.json`、`cost.csv`、`shortlist.md`、`manifest.json`、`decoded/*_manifest.json`、`logs/`；代码 `src/offgrid_da/obs_selection/{b2,b2_aircraft,b2_surface,b2_checks,b2_smoke,b2_report}.py`、`scripts/obs_selection_h6_b2{,_download}.py`；测试 `tests/test_obs_selection_h6_b2.py`（9 项）。小表副本提交于 `docs/experiment_logs/obs_selection_h6_b2_tables/` |
| 结论 | §8 |
| 未验证项 | §10 |

---

## 1. 一句话

**S4 Aircraft 通过 B2.4 门槛**：许可与时刻可核实（逐报 NCEP 接收；RSRD 48 h 已过期）、去重与高度核验通过（AMDAR 约 1/3 仅 HMSL/HEIT 参考不明的报告被剔除并计数）、四季各有 9 个独立验证日期，**风矢量相对 meta 全年改善（观测点 u +1.42% / v +1.65%，固定 250 hPa 网格有覆盖格点 u +1.01% / v +1.02%）且四季全部同向**；温度在给定风后有小幅正贡献（T +0.62%）。S1（浮标）与 S2（SYNOP 新站）时刻可验证、各有独立验证日期，代理信号弱（漂流浮标风 +0.7–0.9%，SYNOP 新站 T2M +1.2%），列为第 2/3 顺位条件入围；S5 仍无接收时刻证据（仅回顾）、S6 的 NNJA-AI 低成本路径在 2018–2022 不存在（成本阻塞未解除）、S3/S3q 逐层时间不可证（结论同首轮）。B2 新增下载 2.68 GiB / 4 GiB，累计 4.67 GiB；**Phase C 未启动**。

## 2. 边界与可复现性

- 本轮只做观测筛选（计划 §B2 执行范围）：**未**启动 Phase C 重训、模型扩容、AIFS 预报、12/24 h METAR 或其他实验；首轮 A–B 产物与下载账本保持只读（B2 账本独立，硬链接复用记 0 新字节，报告累计成本）。
- 新增代码全部为加法：`b2*.py` 模块与两个脚本；首轮文件仅修正解码字段表中的两处**误标**（见 §3.2），不改变首轮结论。
- 回归测试：`tests/test_obs_selection_h6_b2.py` 9 项（冻结日期规则、独立账本与复用、预算拒绝、飞机高度规则/范围/去重、跨流判重与阈值敏感性、抽稀、S1 分类与 S2 别名匹配、解码字段表）；全套 `pytest -m "not slow and not requires_gcs"` **208 过 0 败**（199 旧 + 9 新，`b2/logs/pytest_regression.log`）。

## 3. B2.1 冻结样本、账本与预算

- 2020 验证日期按计划规则生成并在看到任何结果前冻结：36 个日期，每相位 9 个、每季 9 个（DJF: 1 月 5/15/25、2 月 5/15/25、12 月 5/15/25 …）；首轮 15 日 00Z 日期中仅 2020-04-15 / 08-15 / 12-15 在表内（首轮 2020-04-15 00Z 两流复用为硬链接），其余首轮日期按计划单列复现于首轮 `proxy_S.csv`。
- 拟合集：飞机与地面流用 2018–2019 同设计 (月序号+日序号) mod 3 == 0 的 24 周期（覆盖四相位与四季；首轮仅 15 日 00Z 的 24 周期作为对照保留）。
- 账本：`b2/download_ledger.json` 逐对象记录来源、S3 Last-Modified（版本）、字节、sha256、下载秒、复用与说明；无失败重试。分源：NNJA-AI_v1 2 MiB, NNJA-AI_v2 51 MiB, S1_sfcshp 235 MiB, S2_adpsfc 871 MiB, S4_aircar 1085 MiB, S4_aircft 489 MiB, S5_ascatw 7 MiB。实用 2,740.5 MiB / 4,096 MiB；累计（含首轮）4,783.3 MiB。

## 4. B2.3 飞机资料专项复核

### 4.1 跨流去重与 QC（`aircraft_qc.csv`，2020 验证 36 日中位）

| 指标 | ACARS (aircar) | AMDAR (aircft) |
|---|---:|---:|
| 原始子集/周期 | nan | nan |
| 定位且范围合格 | nan | nan |
| 窗口内 (t−6h,t] | nan | nan |
| 严格组（接收 ≤ t+30） | nan | nan |
| 去重后 | nan | nan |
| 高度可用（最终） | nan | nan |
| 仅 HMSL/HEIT 参考不明 → 剔除 | 0 | 3,476 |
| 独立平台 | 932 | 454 |
| 巡航 <700 hPa 占比 | 68% | 61% |
| 订正版 BBB（保留，最早接收优先） | 0 | 424 |
| RSRD 48 h 受限标记 | 32,566 | 4,104 |

- 跨流判重阈值：|Δt| ≤ 60 s、距离 ≤ 1 km、|Δp| ≤ 5 hPa、|Δwspd| ≤ 0.5 m/s、|Δwdir| ≤ 10°、|ΔT| ≤ 0.5 K；冲突处理：保留最早接收者（平局 ACARS）；同航迹不同高度的升降段永不合并。敏感性（验证日中位）：×0.5: 18 对/周期; ×2.0: 134 对/周期。合并样本中去重损失 验证日中位 40 对/周期（≈合并样本的 0.10%）。
- 版本过滤：CORN=1 订正报为 0；AMDAR 的 BBB 订正版（验证日中位 425 报/周期）保留但以最早接收者为准。

### 4.2 高度与单位核验（`aircraft_units.json`）

ACARS 只有 010070 IALT（指示高度 = 气压高度，全部报告），AMDAR 依次为 007010 FLVLST（验证日中位占多数）、007197 FLVL、007196 PSAL；007004 PRLC 直接气压在样本中未出现；007002 HMSL「height or altitude」与 007007 HEIT「height」参考不明（AMDAR 验证日中位 3,476 报/周期，约 1/3）→ 剔除并计数。单位：TMDB K（限 180–340）、PRLC Pa→hPa、WDIR/WSPD 度/m/s；风分量由 WDIR/WSPD 派生（u=−s·sin dir，v=−s·cos dir），核验样例：WDIR 270°/WSPD 20 m/s → u=+20、v=0。**首轮误标更正**：NCEP 本地表 011031/011032/011033 是 DGOT 颠簸度/颠簸高度，不是 u/v 分量（首轮 `n_valid_uv_components` 列作废，首轮原文不改写）。

### 4.3 四臂代理（`proxy_by_date.csv`；2020 36 日；按日期池化；日期配对 bootstrap 5,000 次）

| proxy | target | n_fit | n_val | n_val_dates | base_rmse_val | meta_rmse_val | wind_rmse_val | full_rmse_val | wind_gain_vs_base_pct | wind_gain_vs_meta_pct | full_gain_vs_base_pct | full_gain_vs_meta_pct | wind_dates_improved_vs_meta | full_dates_improved_vs_meta | wind_gain_vs_meta_pct_ci95 | full_gain_vs_meta_pct_ci95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| obs_point | y_u | 2164699 | 1708972 | 36 | 0.743 | 0.743 | 0.732 | 0.732 | 1.48 | 1.42 | 1.47 | 1.41 | 25 | 27 | [0.93, 1.92] | [0.912, 1.908] |
| obs_point | y_v | 2164699 | 1708972 | 36 | 0.771 | 0.771 | 0.758 | 0.758 | 1.66 | 1.65 | 1.7 | 1.69 | 27 | 27 | [1.087, 2.125] | [1.128, 2.207] |
| obs_point | y_T | 2164699 | 1708972 | 36 | 0.263 | 0.263 | 0.263 | 0.261 | -0.07 | -0.107 | 0.659 | 0.622 | 19 | 26 | [-0.262, 0.026] | [0.321, 0.898] |
| grid250 | y_u250 | 696960 | 1045440 | 36 | 1.61 | 1.61 | 1.61 | 1.62 | -0.084 | -0.136 | -0.271 | -0.323 | 24 | 22 | [-1.495, 1.453] | [-1.702, 1.26] |
| grid250 | y_v250 | 696960 | 1045440 | 36 | 1.37 | 1.37 | 1.38 | 1.38 | -0.694 | -0.625 | -0.28 | -0.211 | 13 | 18 | [-1.336, 0.141] | [-0.975, 0.547] |
| grid250_covered | y_u250 | 112990 | 96847 | 36 | 1.05 | 1.05 | 1.04 | 1.04 | 1.15 | 1.01 | 1.4 | 1.25 | 23 | 24 | [0.489, 1.481] | [0.753, 1.698] |
| grid250_covered | y_v250 | 112990 | 96847 | 36 | 1.06 | 1.06 | 1.05 | 1.05 | 1.01 | 1.02 | 1.11 | 1.12 | 25 | 25 | [0.433, 1.6] | [0.512, 1.718] |

- **观测点风矢量**（飞机所在层；合并样本 1.71M 报告 / 36 日）：wind 臂相对 meta u **+1.42%** [[0.93, 1.92]]、v **+1.65%** [[1.087, 2.125]]；改善日期 25/27 of 36；**四季全部同向**（u: {'DJF': 0.847, 'JJA': 2.109, 'MAM': 1.488, 'SON': 1.755}；v: {'DJF': 1.316, 'JJA': 2.245, 'MAM': 1.816, 'SON': 1.527}）；按 UTC 小时差异大（00Z/12Z 1.9/2.5%，06Z/18Z 0.17/0.02%；v 同形 {'0': 2.359, '6': -0.01, '12': 2.008, '18': 0.769}）——06/18Z 为美国夜间，ACARS 报告量低、以 AMDAR 为主；按来源分层方向一致（u: {'aircar': 1.444, 'aircft': 1.296}；v: {'aircar': 1.74, 'aircft': 1.188}）。相对 base：u +1.48% / v +1.66%（meta 臂本身 ≈0：0.7428 vs base 0.7433 m/s），即改善来自数值而非元数据。
- **温度**：wind 臂对 T 目标 ≈0（-0.11%，关闭 T 后无旁路）；full 臂（再加 T）T **+0.62%** [[0.321, 0.898]]，26/36 日，四季 {'DJF': 0.853, 'JJA': 0.625, 'MAM': 0.204, 'SON': 0.691} 均为正；T 对 u/v 无增量（full ≈ wind：+1.41/+1.69%）。按计划 §C 的定义，Meta−Wind（飞机风贡献）≈ 1.42%，Wind−Full（给定风后的温度贡献）≈ 0.62%（T 目标）。
- **固定 250 hPa 网格风矢量代理**（格点上 ERA5−AIFS 的 u/v@250；特征 = 背景 + 时间/地点 + H6 + 150 km 内 200–300 hPa 带飞机聚合）：有覆盖格点（97k 格点·日，占全部 9.3%）wind 相对 meta u **+1.01%** [[0.489, 1.481]] / v **+1.02%** [[0.433, 1.6]]，23/25 of 36 日；全球全部格点 ≈0 或为负（u -0.14% / v -0.62%，区间跨零）→ 飞机信息局限于有报告的格点，不能把巡航混合高度的观测点残差称为全球 250 hPa 技巧。
- 口径：代理只用 H6 可见特征（背景 + 时间/地点 + 最近 METAR），未复现完整时序模型；改善是 2020 全年 36 个独立日期按日期池化 SSE 的 RMSE 比，bootstrap 区间只反映日期抽样（n=36），不构成正式统计结论。

单流独立代理（同设计、同臂；用于判断合并是否有增量）：

| proxy | target | n_fit | n_val | base_rmse_val | meta_rmse_val | wind_rmse_val | wind_gain_vs_base_pct | wind_gain_vs_meta_pct | wind_dates_improved_vs_meta | wind_gain_vs_meta_pct_ci95 |
|---|---|---|---|---|---|---|---|---|---|---|
| obs_point_single_S4_aircar | y_u | 1680395 | 1409445 | 0.744 | 0.743 | 0.733 | 1.452 | 1.34 | 28 | [0.883, 1.859] |
| obs_point_single_S4_aircar | y_v | 1680395 | 1409445 | 0.775 | 0.775 | 0.762 | 1.577 | 1.613 | 27 | [1.113, 2.182] |
| obs_point_single_S4_aircft | y_u | 489674 | 302236 | 0.744 | 0.744 | 0.734 | 1.383 | 1.275 | 22 | [0.683, 1.738] |
| obs_point_single_S4_aircft | y_v | 489674 | 302236 | 0.754 | 0.754 | 0.745 | 1.191 | 1.16 | 22 | [0.41, 1.852] |

### 4.4 抽稀与分桶（`thinning.csv`）

| mode | n | retention | n_platforms | neighbours_1000km_p95 | frac_cells_truncated_cap12 | frac_cells_any | area_100km | area_300km | new_area_300km_vs_H6 | thin_cpu_seconds | compact_64B_GiB_5y |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cell_1deg | 2.225e+04 | 0.4612 | 1598 | 318 | 0.2784 | 0.394 | 0.0887 | 0.2186 | 0.0916 | 0.019 | 9.69 |
| full | 4.475e+04 | 0.9736 | 1633 | 642 | 0.2948 | 0.394 | 0.0896 | 0.219 | 0.0924 | 0.001 | 19.48 |
| track_10min | 2.255e+04 | 0.468 | 1633 | 298 | 0.2617 | 0.3934 | 0.087 | 0.2176 | 0.092 | 0.022 | 9.82 |

### 4.5 合并支路冒烟（`smoke_merged_branch.json`，2021-01-15 00Z，GPU 1，未训练）

合并 token 55,993（ACARS 55,300 + AMDAR 1,732，跨流重复 20）。初始化：分析 ≡ 背景（H6 单独与带支路均逐位相等）；零输出头在首步阻断对新模块的梯度（冻结设计）；一步 SGD 后：空源（mask 全 False）分析 ≡ H6 单独分析（逐位）、H6 侧查询张量逐位相同（METAR 邻居不变）、支路改变分析、元数据臂（数值维置零）对测量值扰动完全不敏感、meta ≠ real、数值维梯度非零（3.48e-08）、前向逐位可重复。单步（前向+反向）H6 335 ms → 合并支路 413 ms（+23%），显存 15370 → 16579 MiB。

## 5. B2.2 未查来源补齐

### 5.1 S1 浮标与船舶（NNJA `sfcshp`；`coverage_s1.csv`，2020 36 日中位）

- `sfcshp`：定位报告 17026/周期（7.5k–19k；另 2021 样本中 15k 条 NCEP 内部 IOB 小时浮标公报无位置、需站表 → 排除）；窗口内 9443；严格组 7464；延迟 p50 32 / p95 58 min（t+30 min 截止损失 21%）。
- 分平台（严格组中位）：NDBC 固定浮标 2247 报 / 273 平台（风 704，T 842，气压 928）；美国海洋固定站 SXUS（NWS 5 位站号，湖泊/海岸，**非船舶**）2466 报 / 174 站；漂流浮标（BPID/DB 呼号）2762 报 / 444 平台（风 1913，T 1726，SST 1812）；**移动船舶（有呼号）几乎不存在**：36 日中仅 4 日有、最多 2 报；屏蔽平台（MASKSTID）4 报。
- 覆盖：300 km 面积合计 7.3%，相对 H6 新增 3.7%（漂流浮标独占 3.6%；固定浮标/美国海洋站几乎全在 H6 站 100 km 内，新增 ≈0）；80% 报告在 H6 站 100 km 内；与 ASCAT 100 km 内：2020 无同周期 ASCAT 解码，2021-01-15 00Z 样本全类 13.0%、漂流浮标 19.2%（S5 与 S1 的重叠很小）。
- 风定义：TIWM（011002）漂流浮标以 8/12（风速计）为主；**真实风/相对风无标志位**，船舶风的平台运动订正由报告方完成；传感器高度 HSAWS 只出现在无位置的 IOB 公报中；海陆掩码未单独套用（以与 H6/ASCAT 距离代之）。
- 代理（2018–2019 拟合 24 周期 / 2020 36 日；`proxy_surface.csv`）：real_full 相对 meta——全类 uv10 +0.17% / +0.84%，T2M +0.83%；漂流浮标 uv10 +0.70% / +0.93%（22/36 日），T2M +1.44% [[0.603, 2.307]]；NDBC 固定浮标 u +0.54% / v -0.01%；美国海洋固定站 ≈0（+0.14% / +0.03%）。固定平台与 H6 高度共位（80% 在 100 km 内）→ 新增信息主要来自漂流浮标（开阔海洋）。

### 5.2 S2 SYNOP（NNJA `adpsfc`；`coverage_s2.csv`，2020 36 日中位）

- `adpsfc`：定位报告 75538/周期，其中 METAR 副本（ICAO，与 WB2 同源）严格组 26030（**与 H6 重复，不加**）；SYNOP（WMO 号 + 位置）严格组 18581，别名规则（0.02°、±15 min、T2M ±0.15 K）识别 **同站补报 678**（其中留出站孪生 122，须从输入隔离），**新增物理站 17892 报 / 7608 站**（T2M 17326）；无 ID 定位报告 1496；另 30927 条无位置行（IS… 公报）需站表 → 排除。延迟 p50 17 / p95 65 min；站高中位 131 m。
- 覆盖（新增站）：100/300/1000 km 面积 16.6% / 37.5% / 74.0%，相对 H6 新增 9.8% / 12.5% / 14.5%；65% 新站在某 METAR 站 100 km 内（陆地加密为主，35% 为 >100 km 的新区域）；别名站 96% 在 H6 站 100 km 内（无空间新增 → 降级为补报，不进输入）。
- 单位/别名：T K、PRES/PMSL Pa、风 m/s、站高 m（`surface_fields.json` 的 units_check）；WMO 号 ↔ ICAO 别名由位置+时刻+T2M 匹配得出，非站表。代理：新站 T2M real_full 相对 meta **+1.22%** [[0.86, 1.601]]，32/36 日；MSLP +0.32%（区间跨零）。

### 5.3 S5 ASCAT 到报时间（`ascat_receipt_evidence.json`）

ascatw BUFR 无接收字段；NNJA prepbufr 子集不含 ASCAT；NNJA-AI v2 `conv/prepbufr/ASCATW` 与 `amv/satwnd` 仅自 2025-07-10 起（近实时流），其 ASCATW parquet 有 DHR 无 RCT。同周期文件内可验证类型的接收时刻（2021-01-15 00Z，相对周期 t）：ACARS p50 -0.2 h / 最大 3.92 h，AMDAR 0.13 / 5.75 h，AMV 0.77 / 3.6 h；观测跨 (t−3.25 h, t+3.3 h]。与 GDAS dump 发布时间一致（earth2studio 记载：GDAS dump 约 t+6 h、GFS 早期 dump 约 t+3 h），即周期文件是事后汇总，**文件名/上传时刻不是当时可用时间**。ASCAT 观测年龄分布（00Z 文件）：0–1 h 44.9k、1–2 h 51.0k、2–3 h 54.4k。结论：无逐报接收时间、无有文档支持的历史上界 → 保持 t+30 min 截止，严格组不可证明，仍列回顾组；最早可用于下一周期（12 h 窗口）。2022 缺 165 周期（清单）。

### 5.4 S6 AMV 低成本 Parquet 与稀疏化（`satwnd_thinning.{csv,json}`）

- NNJA-AI（`gs://nnja-ai`，公开）：**v2** `amv/satwnd/NC0050xx/OBS_DATE=…/satwnd.*.parquet` 与 `conv/prepbufr/{ASCATW,AIRCAR,SATWND,…}` 首个 OBS_DATE=**2025-07-10**（近实时流），2018/2019/2020/2021 抽查日期均为空 → **2018–2022 无低成本 Parquet**；**v1** 只有 adpsfc/adpupa 的日 parquet（1.6–5 MB/日，SYNOP/RAOB 子集）。v2 样本（2025-07-10，NC005081）：325,980 矢量、90.9 B/行，含 TSIG/PRLC/AMVQIC 但无接收时刻。
- 原始 BUFR 经济：238 MiB/周期、71.0 B/矢量、pybufrkit 852 CPU·s/周期（24 进程 190 s）；解码 parquet 10.18 B/行。
| cell_km | n_strict | n_thinned | retention | area_100km_full | area_100km_thinned | area_100km_lost_frac_of_full | new_area_300km_vs_H6_thinned | compact_64B_GiB_5y_thinned |
|---|---|---|---|---|---|---|---|---|
| 25 | 313739 | 220721 | 0.7035 | 0.5828 | 0.5828 | 0.0001 | 0.423 | 96.09 |
| 50 | 313739 | 189062 | 0.6026 | 0.5828 | 0.5826 | 0.0003 | 0.423 | 82.31 |
| 100 | 313739 | 125767 | 0.4009 | 0.5828 | 0.5815 | 0.0022 | 0.4229 | 54.75 |
- 稀疏化（cos-lat 网格 × 25 hPa 层、PCCF 优先）后 100 km 覆盖几乎无损，紧凑缓存 159 → 55 GiB，但原始下载（1.75 TiB）与解码 CPU（1,715 h）不变（稀疏只能在解码后）→ 成本阻塞未解除；NNJA-AI v2 的 satwnd parquet 即便对 2025+ 也不比 BUFR 小。

### 5.5 S3/S3q 逐层时间（`s3_time_evidence.json`）

adpupa：逐部分接收时刻（RCTS+RCYR–RCMI）在 100% 的 TEMP 部分可得；逐层实测时间不存在（1,651,713 层无时间字段）；IGRA ETIME <0.1 % (2026-12-13 audit)；HRDR（逐层漂移时间）只存在于业务 prepbufr 格式（acft_profiles 样本可见），NNJA prepbufr 子集无探空报告。结论：只能证明整段到报，不能证明单层在 t 前完成 → S3/S3q 保持「整廓线受最晚 TEMP 部分到报约束」的严格组与回顾组，首轮结论不变。

## 6. 十一类候选最终状态与推荐名单

| 候选 | 主指标 | 可用性 / 时刻 | 2020 代理（相对 meta） | 五年成本 | 状态 | 理由 |
|---|---|---|---|---|---|---|
| V1 云底/云量 | 全球 T2M | **源中缺失**（WB2 43 列无云层） | NA | — | 剔除（源缺） | 需换源；B2 adpsfc SYNOP 副本含 TOCC/HBLCS 但属 S2 |
| V2 能见度 | 全球 T2M | 严格可用（本地） | 首轮 +0.30% T2M（相对 base） | 零下载 | 待定（弱） | 首轮结论不变 |
| V3 阵风 | 全球 10 m 风 | 严格可用（8–21% 站有值，天气触发） | 首轮 ≈0 | 零下载 | 剔除（无信息） | 首轮结论不变 |
| V4 实测站压 / QNH | 全球 MSLP | 站压**源中缺失**，仅 QNH | 首轮 MSLP +0.45%（风为负） | 零下载 | 剔除 | 首轮结论不变 |
| S1 浮标/船舶 | 海洋 10 m 风 | 严格可用（逐报接收，延迟 p50 32 min，t+30 损失明显）；移动船舶几乎不可定位 | uv10 real_full +0.17% / +0.84%（全类）；固定浮标 +0.54%；漂流浮标 +0.70% | sfcshp 39.7 GiB | **入围（S 类第 2）** | 时刻可验证、覆盖为 H6 未覆盖海洋（新增 3.7%）；平台运动/相对风无标志，船舶几乎全为屏蔽/固定站 |
| S2 SYNOP（新站） | 陆地 T2M | 严格可用（逐报接收，p50 17 min）；别名/留出站已识别 | 新站 T2M real_full +1.22%；MSLP +0.32% | adpsfc 107 GiB（含 METAR 副本） | **入围（S 类第 3，条件：仅新站）** | 新增物理站 17892/周期，相对 H6 新增面积 12.5%（300 km）；去重后同站补报无独立信息 |
| S3 探空 T/u/v | 全球 T500 | 严格可用但稀疏（逐部分接收；逐层时间不可证） | 首轮 NA（严格组 3–16 廓线/周期） | adpupa 6.1 GiB | 待定（时刻证据同首轮） | B2 复核：仅逐部分到报可证，HRDR 仅存在于业务 prepbufr，NNJA 子集无探空 |
| S3q 探空湿度 | 全球 q@700 | 同 S3 | 首轮回顾组 +6.3% | 新增 0 | 条件入围（随 S3） | 首轮结论不变；时刻证据不足→仅回顾 |
| **S4 Aircraft** | 全球 250 hPa 风矢量 | **严格可用**：逐报接收；RSRD 48 h 已过期；QC 去重 + 高度核验通过（AMDAR HMSL/HEIT 参考不明剔除）；跨流重复 40/周期（验证日中位） | 观测点 wind vs meta：u +1.42% / v +1.65%（25/27 of 36 日同向，≥3 季：是）；250 hPa 网格（有覆盖）u +1.01% / v +1.02%；按来源 {'aircar': 1.444, 'aircft': 1.296} | 原始 106 GiB；解码 47 CPU·h；缓存 21 GiB（抽稀后更小） | **推荐（通过 B2.4 门槛）** | 许可与时刻可核实、四季各有独立验证日期（36 日）；风矢量相对 meta 全年改善且 ≥3 季同向 |
| S5 ASCAT | 海洋 10 m 风 | **仅回顾**（无接收时刻；文件名非上界；NNJA-AI 无 2018–2022） | 首轮回顾 +5.3–6.6% | ascatw 48 GiB | 探索候选（12 h 窗口/回顾） | B2 核查未找到逐报接收时间或有文档支持的历史上界 |
| S6 AMV | 全球 250 hPa 风 | 严格可用（接收 + 最后影像） | NA | 原始 1.75 TiB；解码 1,715 CPU·h | 待定（成本阻塞） | NNJA-AI v2 无 2018–2022；稀疏化只减缓存不减下载/解码 |

## 7. 五年增量存储与计算预算（`cost.csv`）

| stream | candidate | raw_5y_GiB | decoded_parquet_5y_GiB | cpu_decode_h_5y | compact_cache_64B_GiB | compact_cache_76B_GiB | download_h | source |
|---|---|---|---|---|---|---|---|---|
| S3q_adpupa | S3q | 6.08 | 1.59 | 3.9 | 0 | 0 | 1.5 | round-1 inventory/budget |
| S4_aircar | S4 | 76.9 | 9.6 | 37.1 | 16.8 | 19.9 | 19.1 | round-1 inventory/budget |
| S4_aircft | S4 | 28.9 | 3.18 | 10 | 4.14 | 4.91 | 7.2 | round-1 inventory/budget |
| S4_acftprof | S4 | 89.8 | 24.2 | 70 |  |  | 22.3 | round-1 inventory/budget |
| S5_ascatw | S5 | 47.8 | 23.2 | 44.4 | 57.3 | 68.1 | 11.9 | round-1 inventory/budget |
| S5_ascatt | S5 | 223 | 12.8 | 475 |  |  | 55.6 | round-1 inventory/budget |
| S6_satwnd | S6 | 1.75e+03 | 198 | 1.71e+03 | 159 | 189 | 435 | round-1 inventory/budget |
| S6_merged | S6 | 191 |  |  |  |  | 47.6 | round-1 inventory/budget |
| prepbufr | shared | 528 | 80.6 | 766 |  |  | 132 | round-1 inventory/budget |
| S1_sfcshp | S1 | 39.7 | 1.67 | 45.5 |  |  | 9.4 | B2 inventory (listing) + decode timing |
| S2_adpsfc | S2 | 107 | 11 | 191 |  |  | 25.3 | B2 inventory (listing) + decode timing |

## 8. 结论

1. **S4 Aircraft 通过 B2.4 门槛，推荐进入 Phase C**（条件全部满足：许可/时刻可核实、去重与高度核验通过并已计数、四季各 9 个独立验证日期、风矢量相对 meta 全年改善 u +1.42% / v +1.65%（36 日配对 bootstrap 区间不含零）且 4/4 季同向；固定 250 hPa 网格有覆盖格点 u +1.01% / v +1.02%）。单流独立代理（`proxy_single_stream.csv`）：ACARS 单独 u +1.34% / v +1.61%（28/27 of 36 日，四季同向，区间不含零）；AMDAR 单独 u +1.28% / v +1.16%（22/22 of 36 日，四季同向，区间不含零）；合并相对 ACARS 单独的增量 u +0.08% / v +0.03%，在 bootstrap 区间宽度内，**无显著增量** → 按计划「合并收益无增量则选低成本方案」：两单流均过门槛，默认取证据最强的 **ACARS 单流**（77 GiB），AMDAR 单流（29 GiB）为低成本备选，合并仅作可选臂——由研究端定夺。温度在给定风后有小幅贡献（+0.62%），按计划用 A-Meta/A-Wind/A-Full 三臂分解。
2. **S1 浮标/船舶**：时刻可验证、覆盖为 H6 未覆盖海洋（漂流浮标），但代理信号弱（漂流浮标风 +0.70% / +0.93%，固定浮标 ≈0，移动船舶在 NNJA 中几乎不存在）→ 列为 S 类第 2 顺位条件入围（主指标海洋风矢量；Phase C 单独臂）。
3. **S2 SYNOP**：新增物理站 17892 报 / 7608 站每周期、相对 H6 新增面积 12.5%（300 km），新站 T2M 代理 +1.22%（32/36 日）→ S 类第 3 顺位条件入围（只加新站，隔离别名/留出站；adpsfc 107 GiB 含 METAR 副本，解码 191 CPU·h 为最大成本）。
4. **S5 ASCAT**：无接收时刻证据，仍仅回顾组；**S6 AMV**：NNJA-AI 无 2018–2022 低成本路径，稀疏化只减缓存不减下载/解码，待定；**S3/S3q**：逐层时间不可证，结论同首轮。
5. **V 类**：V2 弱（首轮）、V1/V4 源缺、V3 无信息 → 空缺不变。
6. **正式训练建议（未执行）**：S4 按计划专用设计 6 次训练（A-Meta/A-Wind/A-Full × s42/s43），单次 ≈ 17.1 h（含合并支路单步 +23%）→ ≈ 103 GPU·h，B0 复用 H6；数据准备 106 GiB 下载 + 47 CPU·h 解码 + 抽稀后 ≈ 9.7 GiB 缓存；S1/S2 在 Phase C 以单独臂评估。**本轮到此停止。**

## 9. 配置、测试与提交

- 代码：`src/offgrid_da/obs_selection/{b2,b2_aircraft,b2_surface,b2_checks,b2_smoke,b2_report}.py`、`scripts/obs_selection_h6_b2.py`、`scripts/obs_selection_h6_b2_download.py`；解码字段表修正（`decode.py`：011031 DGOT 非风分量；007010 FLVLST、007002 HMSL、007007 HEIT）。
- 测试：`tests/test_obs_selection_h6_b2.py` 9 项；全套 `pytest -m "not slow and not requires_gcs"` **208 过 0 败**（199 旧 + 9 新，`b2/logs/pytest_regression.log`）。
- 提交：本轮改动所在提交见交接消息；推送状态见交接。

## 10. 未验证项与风险

- 代理是观测点/格点处的树模型信息量（只用 H6 可见特征），不是匹配重训收益；2020 验证仅 36 个独立日期，bootstrap 区间只反映日期抽样；S4 风场结论限于 2020。
- AMDAR 高度：约三分之一报告只有 HMSL/HEIT（参考不明）被剔除；PRLC 直接气压在样本中未出现。ACARS 只有 IALT（气压高度）。
- 飞机 WVCQ/POAF/DPOF 语义未逐码解读；S1 风的真实/相对定义与平台运动订正无标志位；S1/S2 的海陆掩码以与 H6/ASCAT 距离代之。
- S5 严格组仍不可证明；S6 的 NNJA-AI 低成本路径在 2018–2022 不存在；S3/S3q 逐层时间不可证。
- 首轮 `n_valid_uv_components` 列把 DGOT 误当风分量（已更正，首轮原文不改写）。

## 11. 真实命令

```bash
cd /home/user/ssd/jialiang/Projects/offgrid-da && git pull --ff-only && git rev-parse HEAD   # e2ef36b
.venv/bin/python scripts/obs_selection_h6_b2.py sample-manifest
.venv/bin/python scripts/obs_selection_h6_b2_download.py            # 独立 4 GiB 账本；首轮对象硬链接复用
# 解码（隔离 venv-bufr）：飞机 2020/2018-19 + 2021-01-15；地面 sfcshp/adpsfc 2020+拟合；ascatw 2022 样本（并行分块见 logs/decode_surface.log）
venv-bufr/bin/python -m offgrid_da.obs_selection.decode decode aircraft <files> --out outputs/obs_selection_h6/b2/decoded --tag aircar_b2val
.venv/bin/python scripts/obs_selection_h6_b2.py aircraft-qc
.venv/bin/python scripts/obs_selection_h6_b2.py checks                 # S6 稀疏化、S5 到报证据、S3 逐层时间（无新下载）
.venv/bin/python scripts/obs_selection_h6_b2.py thinning
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/obs_selection_h6_b2.py smoke --gpu 1
OMP_NUM_THREADS=32 .venv/bin/python scripts/obs_selection_h6_b2.py aircraft-proxy   # 36 日验证、配对 bootstrap
OMP_NUM_THREADS=16 .venv/bin/python scripts/obs_selection_h6_b2.py surface
.venv/bin/python scripts/obs_selection_h6_b2.py shortlist --copy
.venv/bin/python -m pytest tests/test_obs_selection_h6_b2.py tests/test_obs_selection_h6.py -q
```

## 12. 交接

实验 ID `obs_selection_h6`（B2）｜ 当前阶段：**B2.1–B2.4 完成，Phase C 未启动** ｜ 负责端：服务器端（执行/取证）→ 下一接手端：研究端复核 ｜ 分支 `main`，计划 `e2ef36b`，交付 SHA 随交接消息提供 ｜ 计划/报告/证据：本表 ｜ 已验证：清单、下载账本、解码、QC、四臂代理、S1/S2 审计与代理、S5/S6/S3 核查、抽稀、冒烟、9 项新测试 + 全套；未运行：Phase C 重训、扩容、AIFS 预报 ｜ 下一步与停止条件：见 §8。
