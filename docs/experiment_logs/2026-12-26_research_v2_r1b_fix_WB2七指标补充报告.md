# research_v2_r1b_fix ｜ WB2 风格七指标补充报告（零 GPU，基于既有 F3 全量评分的只读后处理）

> 实验 ID `research_v2_r1b_fix` ｜ 报告日期 **2026-12-26**（正式后处理 14:19:10 CST = 06:19:10Z）｜ 数据年 **2021**（开发验证年）｜ 规范 [`docs/AI4DA_EVALUATION_METRICS.md`](../AI4DA_EVALUATION_METRICS.md) §1–§2、§4 ｜ 基线 `main@225eb58`（rev6 裁决 `R1BFIX_PASS_S42` 原文不改：[rev6 最终裁决报告](2026-12-26_research_v2_r1b_fix_rev6_最终裁决报告.md)）｜ 执行代码 **`5609d8c`**（库 `src/offgrid_da/research_v2/wb2.py`，脚本 `scripts/research_v2_r1b_fix_wb2.py`）｜ 一致性记录 **`outputs/consistency/20261226T061926Z_5609d8c_PASS.json` sha256 `5a07bf93f0257b776518bb01df50c2b05a3559a29cf86939383075a2696a96b0`**（`--diff 225eb58`；39 测试 0/0/0）｜ 原件 `outputs/research_v2_r1b_fix/20261225T072101Z/f3/`（HDD，只读）｜ 小表 [`research_v2_r1b_fix_tables/wb2_metrics/`](research_v2_r1b_fix_tables/wb2_metrics/)（`MANIFEST.json` 列全部 SHA）

## 0. 结论

- 用 rev6 已完成的 2021 F3 全量评分（1,460 周期 × 6 臂 × 82 通道逐周期 SSE）补出七类 WeatherBench-2 风格指标的 lead‑0 分析场物理 RMSE 与 REAL 相对收益。**六项可算：Z500、T850、T2M、MSLP、Q700、WV850；WS10 标记 `NOT_COMPUTABLE_FROM_SAVED_SSE`**——原产物只保存了 10u / 10v 分量 SSE，没有逐格点风速模长 SSE，也没有成对 U/V 格点场；按规范不用分量冒充，保留 U10 / V10 分量作当前诊断。
- **REAL vs META 的分变量收益几乎全部在 T2M：+2.44% [2.39, 2.50]**（REAL vs NC **+3.20% [3.12, 3.28]**）；T850 +0.015% [0.012, 0.018]、Q700 +0.013% [0.011, 0.014]（区间 > 0 但量级极小）；Z500 中性（−0.0015% [−0.014, +0.011]，frac ≤ 0 = 0.58）；MSLP −0.065% [−0.075, −0.054]、WV850 −0.0024% [−0.0031, −0.0017]（REAL 略逊于 META，与 rev6 的「MSLP +0.1%、风近中性」一致）。REAL vs NC 除 Q700（−0.017% [−0.020, −0.014]）外全部改善：Z500 +0.34%、T850 +0.31%、MSLP +0.20%、WV850 +0.022%。
- 本表是**事后补报**：复用预注册 `decide()` 的同一套日期块（seed 20261223，5,000 次，7 日循环块；3 / 14 日与 Bonferroni 97.5% 作敏感性），先用 J 复现 `bootstrap_summary.json`（最大绝对差 **0.0**）证明块相同，再按变量计算；它不是预注册主假设，不改变 `R1BFIX_PASS_S42`、J 阈值或任何历史数字，也不构成独立确认（单种子 42、开发年 2021）。
- 本轮 **GPU 0 s、无模型前向、无原始天气 / 观测数值读取、2022 / 2023 读取 0**；未重跑 `decide`、未重评分、未写入运行根；seed 43 / R2 / 预报 / 解封均未启动。

## 1. 口径与数据流追踪（quantity ｜ 单位/域 ｜ 形状与维序 ｜ 身份 ｜ 掩码/分母）

| 边界 | 量 | 单位 / 域 | 形状 · 维序 | 身份命名空间 | 掩码 / 分母 |
|---|---|---|---|---|---|
| 输入 `f3/final_s42.jsonl` | 每周期每臂 82 通道 cos‑lat 加权 SSE | 物理（m/s, K, Pa, m²/s², kg/kg, Pa/s 的平方 × cosφ） | 记录 `{sample_id, hour, month, den, sse{arm: [82]}, strata, status, n_tokens, coverage}`；脚本内 `sse[arm]` = (cycles=1,460, 82)，按 `MT.IDX`（= 冻结 `CHANNELS_SHORT` 顺序：4 地表 + 6 变量 × 13 层，变量主序） | `sample_id` = `YYYYMMDDTHHZ`（UTC 六小时轴）；1,460 个唯一 ID，与 decide() 排序一致 | 每周期 `den` = `MT.DEN_UNIT` = 18,333.602（Σcosφ·n_lon，121×240）；总 D = 1,460 × DEN_UNIT = 26,767,059.26；无额外掩码 |
| 输入 `f3/final_s42.json` | `physical_rmse_by_channel[arm][ch]` | 各通道物理单位 | {arm: {82}} | 同上 | 同上 D（GPU 评估遍累计的 float64 SSE） |
| 标量 RMSE | Z500 (`z_500`=11)、T850 (`t_850`=53)、T2M (`2t`=2)、MSLP (`msl`=3)、Q700 (`q_700`=65) | m²/s² ｜ K ｜ K ｜ Pa ｜ kg/kg | 标量 | — | sqrt(Σ_{i,g} a_g e² / D)，先池化再开方；不用 J 的归一化 / 组权重 |
| WV850 | `u_850`(=27)、`v_850`(=40) 矢量误差 | m/s | 标量 | — | sqrt((SSE_u + SSE_v)/D)，**无 0.5**（`metrics.wind_vector_rmse` 含 0.5，是另一种分量平均 RMS，未改、未用） |
| WS10 | sqrt(10u² + 10v²) 逐格点模长的误差 | m/s | — | — | **无已保存的风速模长 SSE → `NOT_COMPUTABLE_FROM_SAVED_SSE`**（§4） |
| 分量诊断 | U10 (`10u`=0)、V10 (`10v`=1) | m/s | 标量 | — | 同 D；仅诊断，**不是 WS10** |
| 相对收益 | gain% = 100·(RMSE_ref − RMSE_new)/RMSE_ref | % | 每重采样一值 | 由比较名固定：REAL=`REAL_ema`，META=`META_ema`，NC=`nc`，BG=`bg` | 同一重采样的周期集合与同一分母给两臂（配对） |
| bootstrap | 日块循环重采样 | — | (5,000, 371) 日索引（53 块 × 7 日，mod 365） | 日 = 2021 年内日序（365 日 × 4 相位） | 同 decide()：`rng.integers(0,365,(5000,53))` @ 20261223；与 `score._resamples` 逐元素相等（测试） |

显示换算（所有臂与真值同一因子，收益不变）：Z500 m²/s² ÷ 9.80665 → gpm；MSLP Pa ÷ 100 → hPa；Q700 kg/kg × 1000 → g/kg。

## 2. 七指标物理 RMSE（lead 0 分析场；2021，1,460 周期；era5 同周期分析为真值）

背景：固定 **AIFS-single-1.1 +6h**（N320 → 0.25° → 7×7 box → 1.5°，121×240，82 通道）；评价为同周期 ERA5 分析误差，retrospective 单周期分析（lead 0），无实际 AIFS 调用。臂：**BG** 原背景 ｜ **NC** 冻结 A0 s42（`8bfdb03a…`，只订正背景，不读观测）｜ **META** 旧 s42 EMA best（`d10edc7b…`，只读观测的存在/位置等元数据，不读数值）｜ **REAL** REAL_s42_fix EMA best（`37be17c8…`，step 43,840，读物理新息 y − H(x_phys)）；RAW last 仅作对照。

| 指标（原生单位 ｜ 显示单位） | BG | NC | META EMA | **REAL EMA** | META RAW | REAL RAW |
|---|---:|---:|---:|---:|---:|---:|
| Z500（m²/s² ｜ gpm） | 19.855 ｜ 2.0247 | 18.129 ｜ 1.8487 | 18.068 ｜ 1.8424 | **18.068 ｜ 1.8424** | 18.069 ｜ 1.8425 | 18.070 ｜ 1.8426 |
| T850（K） | 0.31135 | 0.28879 | 0.28792 | **0.28788** | 0.28793 | 0.28787 |
| T2M（K） | 0.42981 | 0.37490 | 0.37199 | **0.36291** | 0.37202 | 0.36289 |
| **WS10（m/s）** | — | — | — | **`NOT_COMPUTABLE_FROM_SAVED_SSE`** | — | — |
| MSLP（Pa ｜ hPa） | 26.056 ｜ 0.26056 | 21.917 ｜ 0.21917 | 21.860 ｜ 0.21860 | **21.874 ｜ 0.21874** | 21.859 ｜ 0.21859 | 21.874 ｜ 0.21874 |
| Q700（kg/kg ｜ g/kg） | 2.6279e‑4 ｜ 0.26279 | 2.5110e‑4 ｜ 0.25110 | 2.5117e‑4 ｜ 0.25117 | **2.5114e‑4 ｜ 0.25114** | 2.5119e‑4 ｜ 0.25119 | 2.5115e‑4 ｜ 0.25115 |
| WV850（m/s） | 0.83742 | 0.77862 | 0.77844 | **0.77845** | 0.77844 | 0.77846 |
| *诊断* U10 / V10（m/s，分量，非 WS10） | 0.38419 / 0.39220 | 0.33755 / 0.34615 | 0.33701 / 0.34588 | **0.33704 / 0.34591** | 0.33702 / 0.34588 | 0.33705 / 0.34591 |

两条独立路径（F3 遍自身累计 SSE 的 `physical_rmse_by_channel` vs. 本脚本从 1,460 条逐周期记录重新池化）对六项指标 × 6 臂的最大相对差 **3.7e‑15**（脚本断言 < 1e‑12，否则拒绝出表）。全表见 `headline_rmse_by_arm.csv`。

## 3. REAL 相对收益与配对置信区间（同一日期块；7 日循环块，5,000 次 @ 20261223）

| 指标 | 比较 | 点估计 % | 95% CI | 3 日块 CI | 14 日块 CI | Bonferroni 97.5%（两项 REAL 比较，敏感性） |
|---|---|---:|---|---|---|---|
| Z500 | REAL vs META | −0.0015 | [−0.0143, +0.0108] | [−0.0123, +0.0093] | [−0.0170, +0.0126] | [−0.0162, +0.0122] |
| Z500 | REAL vs NC | +0.3378 | [0.2984, 0.3781] | [0.3034, 0.3740] | [0.2930, 0.3825] | [0.2923, 0.3844] |
| Z500 | META vs NC | +0.3393 | [0.3001, 0.3791] | [0.3053, 0.3754] | [0.2942, 0.3827] | — |
| T850 | REAL vs META | +0.0148 | [0.0122, 0.0176] | [0.0125, 0.0172] | [0.0117, 0.0180] | [0.0118, 0.0180] |
| T850 | REAL vs NC | +0.3139 | [0.2820, 0.3466] | [0.2910, 0.3362] | [0.2712, 0.3569] | [0.2769, 0.3505] |
| T850 | META vs NC | +0.2991 | [0.2660, 0.3328] | [0.2756, 0.3218] | [0.2550, 0.3436] | — |
| **T2M** | **REAL vs META** | **+2.4427** | **[2.3888, 2.4963]** | [2.3908, 2.4970] | [2.3867, 2.5013] | [2.3812, 2.5047] |
| **T2M** | **REAL vs NC** | **+3.1999** | **[3.1245, 3.2763]** | [3.1350, 3.2669] | [3.1142, 3.2930] | [3.1146, 3.2874] |
| T2M | META vs NC | +0.7762 | [0.7300, 0.8245] | [0.7411, 0.8117] | [0.7168, 0.8389] | — |
| MSLP | REAL vs META | −0.0645 | [−0.0748, −0.0542] | [−0.0738, −0.0550] | [−0.0754, −0.0538] | [−0.0762, −0.0529] |
| MSLP | REAL vs NC | +0.1988 | [0.1764, 0.2218] | [0.1779, 0.2204] | [0.1741, 0.2226] | [0.1733, 0.2247] |
| MSLP | META vs NC | +0.2632 | [0.2398, 0.2868] | [0.2409, 0.2858] | [0.2381, 0.2883] | — |
| Q700 | REAL vs META | +0.0128 | [0.0115, 0.0142] | [0.0117, 0.0139] | [0.0112, 0.0144] | [0.0114, 0.0144] |
| Q700 | REAL vs NC | −0.0167 | [−0.0198, −0.0136] | [−0.0193, −0.0142] | [−0.0206, −0.0127] | [−0.0203, −0.0132] |
| Q700 | META vs NC | −0.0296 | [−0.0336, −0.0256] | [−0.0328, −0.0263] | [−0.0344, −0.0246] | — |
| WV850 | REAL vs META | −0.0024 | [−0.0031, −0.0017] | [−0.0030, −0.0018] | [−0.0032, −0.0016] | [−0.0032, −0.0016] |
| WV850 | REAL vs NC | +0.0216 | [0.0178, 0.0255] | [0.0183, 0.0251] | [0.0171, 0.0262] | [0.0172, 0.0260] |
| WV850 | META vs NC | +0.0240 | [0.0202, 0.0280] | [0.0207, 0.0275] | [0.0195, 0.0285] | — |

参考（DA / 订正相对原始背景的总收益）：REAL vs BG ｜ NC vs BG（点估计 [95% CI]）——Z500 **+9.00 [8.82, 9.17]** ｜ +8.69 [8.51, 8.87]；T850 **+7.54 [7.42, 7.66]** ｜ +7.25 [7.13, 7.38]；T2M **+15.57 [15.14, 15.99]** ｜ +12.77 [12.28, 13.25]；MSLP **+16.05 [15.81, 16.29]** ｜ +15.88 [15.64, 16.13]；Q700 **+4.43 [4.34, 4.52]** ｜ +4.45 [4.36, 4.54]；WV850 **+7.04 [6.96, 7.13]** ｜ +7.02 [6.93, 7.11]。

读法：REAL vs META = 真实观测数值的边际归因；REAL vs NC = DA 总收益；META vs NC = 结构 / 元数据对照。三项合成关系成立（(1 − REAL/META)(1 − META/NC) = 1 − REAL/NC）。全部 30 行（含 boot 均值、frac ≤ 0）见 `headline_gains.csv`；WS10 无收益行。预注册的 J 主检验仍是 rev6 报告 §2.2 的数字（REAL vs META +0.2096% [0.2030, 0.2164]），本表不改。

## 4. WS10：为何缺失，下次评估如何补齐

- 定义：对每个时间、每个格点先算预测与真值的 10 m 风速模长 sqrt(10u² + 10v²)，再对其差平方做 cos‑lat 池化后开方。它是成对 U/V 格点场的非线性函数。
- 已保存产物里只有 `sse[arm][10u]`、`sse[arm][10v]` 两个**分量** SSE（`final_s42.json` 全文无任何 speed / ws 键；逐周期记录、分层、邻域、留出真站四类产物均只有 U10 / V10 分量；F1 replay 的 1,459 个 npz 只含站点级双线性值 `var/val/gid/local/day/mv_bg/mv_nc/mv_ema/ok`，无格点场）。分量 SSE 不能确定风速模长 SSE：预测 (3, 4) vs 真值 (−3, 4) 的分量 SSE 与预测 (6, 0) vs 真值 (0, 0) 完全相同，而前者风速误差 0、后者 6 m/s（契约测试 `test_ws10_same_speed_opposite_direction_and_component_sse_ambiguity`）。因此 sqrt(RMSE_U² + RMSE_V²) 及其 /√2 都不是 WS10，本表不报任何替代值。
- **补齐方式（不构成授权）**：下一次独立获授权的 GPU 评估在同一次前向中，用 `research_v2.wb2.speed_sse` 对每周期每臂保存逐格点模长 SSE 到逐周期记录 `sse_extra.ws10[arm]` 与汇总 `physical_rmse_extra.ws10[arm]`；本库在两键齐全时按同样的两路径一致性检查计算 WS10（单边存在则拒绝）。不为此重跑模型或原始评分。

## 5. 独立复算依据

| 项 | 内容 | 证据 |
|---|---|---|
| 输入 SHA 核对 | `final_s42.json bf58e014…`、`final_s42.jsonl 3e748c28…`、`heldout_s42.json 7c1d90ae…` == 账本 `F3-decide-start` 记录；`final_s42.jsonl` == rev6 `MANIFEST.hdd_only`；`bootstrap_summary.json 3b154c0a…`、`decision.json a4384097…`、`metrics_by_channel.csv de7547bf…` 与提交的 rev6 小表字节相同且等于其 MANIFEST SHA；全部 11 项 true | `wb2_summary.json.sha_checks` |
| 对齐 | 1,460 个唯一 2021 ID（`20210101T00Z` → `20211231T18Z`），365 日 × 4 相位，每周期分母 = DEN_UNIT | `wb2_summary.json.data` |
| 两路径一致 | 六指标 × 6 臂：F3 自身累计 vs 逐周期重池化，最大相对差 3.7e‑15 | `headline` 表 `max_rel_diff_paths` |
| 日期块相同 | 用 `wb2.circular_block_resamples` 复算 J 的 block_7d / 3d / 14d / Bonferroni 共 14 个区间，与 `bootstrap_summary.json` 的 mean / lo / hi / frac ≤ 0 **最大绝对差 0.0**；J 点值与 decision.json 差 0.0 | `J_reproduction_of_decide` |
| 契约测试（设备无关） | 10 项：通道身份与单位（索引来自冻结 `CHANNELS_SHORT`；反例：METAR 变量 id 0 = T2M ≠ 通道 0 = 10u）、WV850 3‑4‑5 例（0.5 与 /√2 反例；不同分母使 sqrt(RMSE_u²+RMSE_v²) 失效）、WS10 同速异向例与分量 SSE 歧义、先池化再开方、采样器与 `score._resamples` 逐元素相等（换种子不等）、方向由名字固定、对齐拒绝（重复 / 年份 / 分母 / 形状 / NaN / 负值）、两路径一致与篡改拒绝、WS10 三态（缺 / 全 / 单边拒绝）、收益序列与直接计算及 decide() 公式一致、每个比较绑定自己的臂（反例即本轮修正的 Bonferroni 列错误） | `tests/test_research_v2_wb2.py` |
| 正式门禁 | `consistency_check.py --diff 225eb58` → **PASS** `20261226T061926Z_5609d8c`（sha `5a07bf93…`；4 文件 / 2 领域 / 39 测试 0/0/0；GPU 路径标记「changed」且故意不绑 GPU 证据 → 正式 GPU 启动被拒，本轮无 GPU 启动） | `consistency_gate_5609d8c.log` |

复现命令：`CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/research_v2_r1b_fix_wb2.py --out outputs/research_v2_r1b_fix_wb2_metrics/<新目录>`（CPU 38.8 s；拒绝写入运行根、拒绝覆盖非空目录；输入 SHA 或 J 复现不符即退出）。

## 6. 解释限制

1. **事后补报、非预注册**：七指标区间不是预注册主假设；规范未为其登记多重比较校正规则，Bonferroni 97.5% 仅作敏感性。Z500 的 REAL vs META 区间跨 0，T850 / Q700 的 REAL vs META 区间 > 0 但量级 0.01–0.015%，不宜作显著性主张。
2. 单种子（42）、2021 为开发验证年；本表与 rev6 裁决同源，不增加独立证据。
3. 分变量图像与 J 一致：REAL 相对 META 的收益集中在 T2M（+2.44%），其余变量中性或 ±0.1% 内；MSLP / WV850 略逊于 META 但优于 NC。
4. 绝对值是 **lead 0 分析误差**（+6h AIFS 背景经订正后 vs 同周期 ERA5），不是预报误差，不可与公开 WB2 预报曲线直接比较。
5. U10 / V10 分量行只是诊断，不是 WS10；留出真站（METAR）T2M / U10 / V10 / MSLP 的 report‑equal / station‑equal 结果见 rev6 报告 §2.3，本表不重复。

## 7. 资源与边界

GPU·s **新增 0**（累计仍 15,200.7 s = 4.2224 h）；CPU 38.8 s；无模型前向、无原始天气 / 观测数值加载；2008–2017 / 2022 / 2023 读取 0；2023 封存链、A0 / 旧 META / 权重 / 评分原件 / 账本均未触碰（脚本只读 `f3/` 与 `ledger/events.jsonl`，不写运行根）；无 tmux 遗留；GPU 2/3 未占用。

## 8. 交付、交接与 STOP

产出：`outputs/research_v2_r1b_fix_wb2_metrics/5609d8c/{headline_rmse_by_arm.csv, headline_gains.csv, wb2_summary.json, MANIFEST.json}` + 运行日志；提交副本与证据 `research_v2_r1b_fix_tables/wb2_metrics/`（含 `MANIFEST.json`、`run_5609d8c.log`、`consistency_gate_5609d8c.log`）。

交接：`research_v2_r1b_fix` ｜ WB2 七指标补充表**已完成评估（纯后处理）**；WS10 **NOT_COMPUTABLE_FROM_SAVED_SSE** ｜ 服务器 agent → **研究端**（阅读 / 复核；决定是否补 seed 43）｜ branch `main`，code `5609d8c`（一致性记录 `5a07bf93…`），交付 SHA 见本记录所属提交 ｜ 规范更新：[`AI4DA_EVALUATION_METRICS.md`](../AI4DA_EVALUATION_METRICS.md) §4 标注完成状态与 WS10 补齐方式 ｜ 已核实：§1–§5 ｜ 未核实：WS10（缺数据）、多种子 / 非开发年 ｜ **执行端 STOP**：不启动 seed 43 / R2 / AIFS 预报 / 解封 2023，不重评分，不续跑。

## 附：工程尝试记录（全部 CPU，均未写出任何产物或触碰原件）

| 尝试 | 结果 |
|---|---|
| run1 | SHA 核验字典里混入布尔值 → `AttributeError`，EXIT=1（日志 `…_run1.log`） |
| run2 | `bonferroni_97p5` 键名解析成整数失败 → `ValueError`，EXIT=1（日志 `…_run2.log`） |
| dev | 未提交树上的开发运行（`…_dev/`），结果与正式运行一致 |
| 823efbd（首个正式运行，门禁 PASS `b41f9460…`） | 读表发现 Bonferroni 敏感性列复用了 decide() 复现循环残留的臂，使 REAL vs META 带 REAL vs NC 的区间；主 95% CI 在各自推导式中计算、不受影响（`headline_rmse_by_arm.csv` 修正前后字节相同）。修正进库为 `wb2.headline_gains`，加回归测试（恒等重采样下每个区间塌缩为自身点估计），重跑门禁与正式运行（`5609d8c`）；823efbd 的产物已删除、未使用，其门禁记录保留 |
