# research_v2_r2_forecast_value ｜ 48 周期 AIFS +6h 预报价值先导（R2.3 最终报告）

> 实验 ID `research_v2_r2_forecast_value`（Research V2 R2）｜ 阶段 `R2.3` ｜ 报告日期 **2026-12-27**（本地 CST；run id `20261227T075200Z`）｜ 计划 [`docs/RESEARCH_V2_R2_FORECAST_VALUE_PILOT_PLAN.md`](../RESEARCH_V2_R2_FORECAST_VALUE_PILOT_PLAN.md)（`d9dbce3`，索引 `a2a72a1`，内容 sha `0a3b4458…`；基准 `b495a19`）｜ 预注册 [`2026-12-27_research_v2_r2_forecast_value_预注册记录.md`](2026-12-27_research_v2_r2_forecast_value_预注册记录.md) ｜ 运行记录 [`2026-12-27_research_v2_r2_forecast_value_运行记录.md`](2026-12-27_research_v2_r2_forecast_value_运行记录.md) ｜ 小表 [`research_v2_r2_forecast_value_tables/r2_3/`](research_v2_r2_forecast_value_tables/r2_3/)（`MANIFEST.json` 列全部 SHA）｜ 原件 HDD `/home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_forecast_value/20261227T075200Z/`

## 0. 裁决：`R2_PILOT_POSITIVE`（`PREREGISTERED_CRITERIA_MET`）

在固定 **48 个 2021 周期**、才结双种子 **A0 / META / REAL** 与 **AIFS-single-1.1** 原生写回管线上，+6h **T2M 主比较**的联合（两 seed 等权均值）结果为：

- **REAL vs META：+0.4459%**，95% CI **[+0.3853, +0.5027]**，`η* = 0.00225` 百分点；seed 42 `+0.4482%` / seed 43 `+0.4435%`；四个 seed×replicate 增益 `+0.4482 / +0.4529 / +0.4435 / +0.4433%`；留一日期簇最小增益 `+0.4052%`、无符号翻转；12/12 日期簇逐日增益为正（`+0.0389` … `+0.8360%`）。
- **REAL vs 同 seed NC：+0.2296%**，95% CI **[+0.1768, +0.2761]**，`η* = 0.00126` 百分点；seed 42 `+0.2400%` / seed 43 `+0.2192%`；四个 seed×replicate 增益 `+0.2400 / +0.2437 / +0.2192 / +0.2176%`；留一日期簇最小增益 `+0.1912%`、无符号翻转；12 日簇中 9 个为正、3 个为轻微负（最差 `−0.2716%`，在其余日期簇保留时总体仍稳定为正）。
- 预注册门限：联合主点增益均 ≥ **0.10%**；95% CI 下界均 **大于各自 η\***；两 seed 与两 replicate 方向均正；无留日/留簇符号翻转；**无未决保护风险**（REAL / META 保护标志全为空）。Holm 校正的 `frac ≤ 0` p 值均为 **0**。
- 绝对 T2M +6h RMSE（两 seed 均值，K）：REAL **0.45330** ｜ NC 0.45434 ｜ META 0.45533 ｜ BG 0.48566。
- 裁决文件 `formal/analysis/decision.json` sha256 `09c960a53ef77c69729af47d83ae03bf1e58c936dfa5d86576f6d443aacab1fa`；`state.json` → **`R2_PILOT_POSITIVE`**；`final_state.json` sha256 `09af2c7a57f04a152ff4cd073216211c1d0a0e5949c33ea9629c00b83b2bc1dd`。

**性质与限度**：这是固定 **2021 开发验证年**上的 48 周期、+6h 单周期起报预报价值先导，不是独立年确认；两 seed 共享相同 48 周期与 ERA5 真值，bootstrap 只反映 12 个日期簇的天气时间不确定性；七项物理 RMSE 与 J 是预注册的报告/辅助诊断，不构成七重同时显著结论。结论仅支持“在本预注册 48 周期 +6h 设置下存在可分辨的主信号”，不自动进入 R3/FVL、DIO、长时效、循环同化、重训或 2022/2023 解封；**STOP**。

## 1. 数据、模型与版本（按 AGENTS §7）

| 项 | 内容 |
|---|---|
| 背景 / 预报模型 | **AIFS-single-1.1** 冻结 checkpoint sha `6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`（993,937,386 B）；contract sha `c88b171a…`；constants sha `0cf82666…`；权重矩阵 0.25°→N320 sha `7b6bbe37…`、N320→0.25° sha `fd804ec5…`；N320、BF16 autocast、chunks=32；每次 forward 仅 GPU2/3 单卡 |
| 背景构造 | 2021 固定 48 周期，每周期 `t−12h` 与 `t−6h` 两个 0.25° 历史 AIFS 输入帧（60 个唯一 2021 帧 SHA 锁定，11.57 GiB）→ AIFS 原生 N320 → 0.25° → 7×7 box / stride 6 下采样到 1.5°（121×240、82 通道）；48 个归档背景与 V1 清单 SHA 一致 |
| 再分析真值 | 1.5° ERA5 6h（`experiments/archesweather-reproduction/data/era5_240/full` 的 2021 `0h`/`6h` 两个分片；仅只读继承 R1b-fix 账本 SHA 并做 stat 绑定，分片 SHA 账本 sha `e639adb5…`）；lead0 对 ERA5(t)，+6h 对 ERA5(t+6)；目标仅在评分进程读取，不进入 DA/AIFS worker |
| 观测 | **Dataset V1.0.1** 三源视图：METAR、ACARS/NNJA、Drifter；48 周期 × 3 源 × 2 seed = 288 个状态检查全部 `ok`（`metar:ok 48`、`aircraft:ok 48`、`drifter:ok 48` 每 seed）；**NC 不读观测；META 只读元数据（测量/新息置零，保留 `h_norm`）；REAL 读物理新息** `(y_phys − H(xc_phys) − μ_d)/σ_d`；固定 48 周期单周期诊断，不循环同化 |
| 候选 / 模型版本 | 冻结双种子：`A0_s42` sha `8bfdb03a…`、`A0_s43` sha `5aa38cd5…`（NC42/NC43）；`META_s42` sha `d10edc7c…`、`META_s43` sha `d0ee72ad…`；`REAL_s42_fix` sha `37be17c8…`、`REAL_s43_fix` sha `36100b80…`；候选清单文件 sha `c5085ad38712734e08ad984d1769057c5d2190da3af8a44cc6b4991803fca8fc`（commit `27407e7`） |
| 写回与原生状态 | `state_cur = B(t) + U(x_arm − xb)`，`U` 为显式周期经度坐标 1.5°→0.25°→N320；仅写当前帧 82 个投影通道；`state_prev = ARCO(t−6)` N320 原生帧；8 个非投影预报输入、常量、t−6 帧逐位不变；BG 零写回（`U(0)` 零路径）并做同状态逐位恒等、非投影与常量不变检查 |
| 评估形态 / 时效 | **单周期分析 + 原生起报 +6h 预报**（不是 cycling）：lead0 归档场与 `D(state_cur_arm)` 原生起报再下采样分别报告；+6h 从原生状态在前向中自然生成 valid `t+6`，对 ERA5(t+6)；不外推长时效；2022/2023 数值读取 0，2008–2017 未读取 |
| 归一化 / 指标 | 冻结十年 state mean/std、10 组损失权重、V1.0 静态场；七项物理 RMSE 与 J 按 [`AI4DA_EVALUATION_METRICS.md`](../AI4DA_EVALUATION_METRICS.md) 和 `src/offgrid_da/research_v2/{metrics,wb2}.py`：统一 float64 cosφ 面积 SSE、共同分母、先池化后开方；WS10 逐格点 `sqrt(u²+v²)` 自身速度 SSE 两路径独立复算；WV850 无 0.5；Q700 kg/kg（报告显示 g/kg）；Z500 原生 m²/s²（显示 gpm）；MSLP Pa（显示 hPa） |

**共同分母**：单周期 `DEN_UNIT = 18,333.602234672653`（240×Σcosφ）；48 周期合计 `D = 880,012.907264`（48×DEN_UNIT；分析/评分以该共同分母与分层共同分母使用；见 `formal/score/score_summary.json.strata_den`：land 5,262.7512109996、ocean 13,070.8510236730、high_terrain 776.0256342714、low_terrain 17,557.5766004013）。全 cohort 固定为每月 5 日 00/06/12/18Z 的 48 周期（12 日期簇、四季各 3 簇），所有臂、seed、控制组共享同一周期、掩码与分母。

## 2. 执行、控制与门禁

- **R2.0**：协议 `63aebd4a…`、输入锁 `8dfbf54e…`、表 48 `b3ff306c…`；60 帧 + 48 背景 + 144 观测视图 + ERA5 分片 stat 绑定；R2.0 数值解码调用 0。首试 run `20261227T074855Z` 因阈值文件/内容 SHA 混淆被阻断并保留为历史，不用于任何数值；修正后以本 run 预注册。
- **R2.1 真实路径诊断**（4 周期 `20210105T00Z / 20210405T00Z / 20210705T00Z / 20211005T00Z`）：DA/原生写回/重启/评分/自检全部通过；身份检查 `ok=true`，所有臂写回 `all_post_ok=true`，零路径逐位恒等，新进程 BG restart 逐位重现，S43 lead0 锚点 **逐位**（NC/META/REAL 两 seed 与 BG seed42；逐周期 SSE 与 WS10 max_abs_diff 0.0），WS10 两条路径最大差 `1.82e-12`，E-v2 控制门 0 主阈值超限，合成 +0.5 K 探针响应通过，selfcheck **92/92**。诊断含首次工程重跑共 **1,419.43 GPU·s**（初次诊断系列 1,100.06 s + seam 修正后再次 4 周期诊断 319.37 s）。
- **正式 R2.2**（run 2026-12-27 16:52–17:24 CST / 08:52–09:24 UTC；GPU 2、3 各一单卡队列；固定日期簇→GPU：0–5→GPU2，6–11→GPU3）：48 周期全部完成；每周期 7 臂 × 2 replicate + BG + `BG_zero` + `BG_restart` 共 **30 条记录**，合计 **1,440** 条评分记录（`records.jsonl` sha `0362cc50c881c69baa944f7da81f9ad8a8604cb0d62b01944e5948ccfc41494c`）。全部 48 周期：身份/写回/零路径/新进程 restart `ok`（`analyze` 工程门 `aifs_records_ok_and_identity`、`writeback_invariants_ok`、`restart_ok` 全 true）；DA 两 seed 各 48 周期完成（manifest `formal/da/s{42,43}/manifest_s{42,43}.json`，候选均 `ok`，非投影输入/状态检查通过）；`formal/run_manifest.json` sha `e7610d57…`。
- **科学锚点与噪声门**：48/48 周期归档 lead0 的 NC/META/REAL 两 seed（及 BG seed42）逐周期 SSE 与 WS10 与冻结 S43 全量评分记录 **逐位相同**（48/48，`max_abs_diff=0.0`；BG 共享单个 seed42 锚点）；目标表示采用冻结 S43 的归一化 float32→torch float32 反归一化口径（`target_representation` 记录于 `score_summary.json`），raw target 物理往返最大差 `0.0078125`（float32 1 ULP，记录为评估表示口径而非模型/数据变更）；WS10 两路径 `max_abs_diff=1.8189894035458565e-12`；控制场噪声 E-v2 主阈值超限 **0/144**（`BG_r2_vs_r1`、`BG_zero_vs_BG_r1`、`BG_restart_vs_BG_r1` 各 48 周期，主阈值 0；`BG_restart` 有 4 个仅 max 报警，不触发门）；`control_gate_ok=true`、`anchor_s43_ok=true`、`ws10_crosscheck_ok=true`、`score ok=true`。
- **预注册工程偏差与追认**：R2.1 期间修复 16 项纯工程/数值合同问题（见 `research_v2_r2_forecast_value_tables/engineering_fixes_r21.json`），包括：冻结模型输出中 q 通道的少量负值单元（46/48 周期有极少量 `−1e‑6 … −6.5e‑5 kg/kg` 负值，逐周期记录为 physical anomaly 不裁剪、粗阈值 fail-closed）、写回 float32 舍入容差、ERA5 naive UTC、AIFS result lead/90 变量读取、seam 输出检查（见下）、S43 目标表示对齐、以及分析脚本 DA 路径定位。首次正式尝试（16:24–16:44 CST）在 `20210805T18Z` BG/1 被旧的 seam 1.5× 启发式误报（`seam_exceeds_interior_max_channels=['v_850']`，实际为冻结 edge-padded box-7 自然经度接缝），按工程门停止并归档于 `formal_attempt1_aborted_seamcheck/`（大字段剔除以守住 HDD 20 GiB 峰值；保留日志/小记录，GPU 1,665.51 s 已计账）；修正 seam 判据为“有限极点 + gross wrap >4× 参考”并补 9 项契约测试后重新诊断、重新门禁、重跑完整 48 周期，未复用失败产物中的任何大字段。
- **一致性门禁**：正式执行树 `f93fd82`（代码 fingerprint `993019142b92…`）绑定 PASS `outputs/consistency/20261227T085155Z_f93fd82_PASS.json` sha `1710bbcf…`（`--diff b495a19`，67 测试 0/0/0，15 份 GPU 证据）；最终报告/分析树 `821330a`（代码 fingerprint `b0cae382b553…`，仅分析脚本 DA 路径修补）重跑 PASS `outputs/consistency/20261227T092710Z_821330a_PASS.json` sha `a17a06e8…`（67 测试 0/0/0，6 份 formal GPU 证据；`--require-record --for-gpu-run` PASS）。两份记录均不改变协议、阈值、候选、数据或裁决规则。

## 3. 结果

### 3.1 主指标：+6h T2M（REAL vs META / 同 seed NC；主 replicate 1）

| 比较 | 联合点增益 | 联合 95% CI | η*（百分点） | seed42 / seed43 | rep1/rep2（两 seed） | 留一日期簇范围 | 保护风险 |
|---|---:|---|---:|---:|---|---:|---|
| **REAL vs META** | **+0.4459%** | **[+0.3853, +0.5027]** | 0.00225 | +0.4482 / +0.4435 | +0.4482/+0.4529；+0.4435/+0.4433 | [+0.4052, +0.4763]，无翻转 | 无 |
| **REAL vs NC** | **+0.2296%** | **[+0.1768, +0.2761]** | 0.00126 | +0.2400 / +0.2192 | +0.2400/+0.2437；+0.2192/+0.2176 | [+0.1912, +0.2671]，无翻转 | 无 |

- 预注册阈值：两项点估计均 ≥ 0.10%；两项 CI 下界均 > 各自 η*；所有 seed×replicate 增益 > 0；两项留一日期簇均不翻号；保护标志为空。`verdict_checks` 5 项全 true；Holm 校正 p（`frac_le_0`）= 0（两项均无 bootstrap 抽样 ≤0）。
- 绝对 T2M +6h RMSE（两 seed 均值；K）：**REAL 0.45330**（s42 0.45315 / s43 0.45345），NC 0.45434（0.45424 / 0.45445），META 0.45533（0.45519 / 0.45547），BG 0.48566。

### 3.2 七项物理 RMSE 与 J（+6h，replicate 1，两 seed 均值；显示单位）

| 指标（显示单位） | BG | NC（两 seed） | META（两 seed） | **REAL（两 seed）** | REAL vs META 联合增益 [95% CI] | REAL vs NC 联合增益 [95% CI] |
|---|---:|---:|---:|---:|---|---|
| Z500（gpm） | 2.5405 | 2.5160 (2.5173/2.5148) | 2.5117 (2.5131/2.5104) | **2.5135** (2.5148/2.5121) | **−0.0690%** [−0.0952, −0.0408] | **+0.1018%** [+0.0148, +0.1836] |
| T850（K） | 0.40624 | 0.39975 (0.39976/0.39973) | 0.39884 (0.39881/0.39888) | **0.39880** (0.39880/0.39880) | +0.0108% [+0.0045, +0.0173] | +0.2373% [+0.2011, +0.2734] |
| **T2M（K）** | 0.48566 | 0.45434 (0.45424/0.45445) | 0.45533 (0.45519/0.45547) | **0.45330** (0.45315/0.45345) | **+0.4459%** [+0.3853, +0.5027] | **+0.2296%** [+0.1768, +0.2761] |
| WS10（m/s，真实模长） | 0.48026 | 0.46597 (0.46605/0.46590) | 0.46598 (0.46606/0.46590) | **0.46595** (0.46603/0.46587) | +0.0060% [+0.0022, +0.0094] | +0.0048% [−0.0101, +0.0196] |
| MSLP（hPa） | 0.33180 | 0.31700 (0.31712/0.31687) | 0.31685 (0.31694/0.31676) | **0.31691** (0.31694/0.31689) | −0.0195% [−0.0534, +0.0154] | +0.0268% [−0.0537, +0.1062] |
| Q700（g/kg） | 0.36075 | 0.35645 (0.35640/0.35650) | 0.35644 (0.35638/0.35650) | **0.35643** (0.35640/0.35647) | +0.0016% [−0.0018, +0.0051] | +0.0042% [−0.0015, +0.0094] |
| WV850（m/s） | 1.0914 | 1.0690 (1.0691/1.0690) | 1.0689 (1.0690/1.0688) | **1.0690** (1.0690/1.0689) | −0.0049% [−0.0088, −0.0013] | +0.0045% [−0.0049, +0.0136] |
| J（辅助，越低越好） | 1.2857 | 1.2575 (1.2576/1.2574) | 1.2573 (1.2574/1.2573) | **1.2570** (1.2570/1.2569) | +0.0294% [+0.0246, +0.0342] | +0.0418% [+0.0301, +0.0529] |

参考联合增益（+6h rep1）：REAL vs BG — T2M **+6.6638%**、WS10 +2.9802%、MSLP +4.4867%、Z500 +1.0644%、T850 +1.8319%、Q700 +1.1966%、WV850 +2.0570%、J +2.2307%；META vs NC — T2M **−0.2172%**、Z500 +0.1707%、T850 +0.2265%、WS10 −0.0011%、MSLP +0.0462%、Q700 +0.0026%、WV850 +0.0095%、J +0.0124%。完整 6 比较 × 4 条件 × 8 指标（含 3/14 日敏感性）见 `headline_gains.csv` / `bootstrap_summary.json`。

**读法（不作夸大）**：在主预注册的 +6h T2M 上，REAL 对 META 和同 seed NC 均有可分辨正增益；T850 与 WS10 对 META 的小幅正向 CI 不跨零，但量级 ≤0.011%；Z500、WV850 对 META 的点估计为负且 CI 上界 <0（约 −0.07% / −0.005%），MSLP、Q700 对 META 接近中性；REAL vs NC 的七指标点估计多为正或近零，但 WS10、MSLP、Q700、WV850 对 NC 的 95% CI 跨零。J 辅助指标 +6h 仅 +0.029%（对 META）/ +0.042%（对 NC），而 lead0 归档 J 增益 +0.221% / +0.352%，提示分析场收益向 +6h 的传递明显衰减；这只是同物理量的描述性比较，不是跨变量因果证据。七指标按计划并列报告，不做多重显著宣称。REAL43 与 REAL42 分 seed 的七指标方向大体一致，但 seed 间有轻微符号差异（如 +6h T2M 对 META 都正；MSLP 对 META seed42 +0.002%、seed43 −0.041%；Q700 −0.004% / +0.007%）。

### 3.3 lead0 归档 / lead0 原生起报 / lead6 连接

| 指标（显示单位） | lead0 归档（BG / NC / META / REAL，两 seed 均值） | lead0 原生 `D(state_cur_arm)`（BG / NC / META / REAL） | lead6 均值（BG / NC / META / REAL） |
|---|---|---|---|
| Z500（gpm） | 2.0122 / 1.8383 / 1.8335 / **1.8335** | 2.0122 / 1.8372 / 1.8326 / **1.8325** | 2.5405 / 2.5160 / 2.5117 / **2.5135** |
| T850（K） | 0.30998 / 0.28803 / 0.28712 / **0.28705** | 0.30998 / 0.28937 / 0.28865 / **0.28859** | 0.40624 / 0.39975 / 0.39884 / **0.39880** |
| **T2M（K）** | 0.42727 / 0.37326 / 0.37109 / **0.36183** | 0.42727 / 0.37886 / 0.37736 / **0.36763** | 0.48566 / 0.45434 / 0.45533 / **0.45330** |
| WS10（m/s） | 0.38104 / 0.32290 / 0.32234 / **0.32233** | 0.38103 / 0.32915 / 0.32890 / **0.32889** | 0.48026 / 0.46597 / 0.46598 / **0.46595** |
| MSLP（hPa） | 0.25944 / 0.21862 / 0.21823 / **0.21826** | 0.25943 / 0.22020 / 0.21992 / **0.21996** | 0.33180 / 0.31700 / 0.31685 / **0.31691** |
| Q700（g/kg） | 0.26509 / 0.25307 / 0.25314 / **0.25312** | 0.26509 / 0.25450 / 0.25465 / **0.25462** | 0.36075 / 0.35645 / 0.35644 / **0.35643** |
| WV850（m/s） | 0.83631 / 0.77728 / 0.77717 / **0.77718** | 0.83631 / 0.78218 / 0.78240 / **0.78242** | 1.0914 / 1.0690 / 1.0689 / **1.0690** |
| J（辅助） | 1.0069 / 0.91674 / 0.91553 / **0.91351** | 1.0069 / 0.92344 / 0.92272 / **0.92058** | 1.2857 / 1.2575 / 1.2573 / **1.2570** |

- **lead0 归档**（冻结 R1b 分析场，用于 S43 逐位锚点）：T2M 联合增益 REAL vs META **+2.4943%** [+2.2668, +2.7298]、vs NC **+3.0611%** [+2.7926, +3.3287]；lead0 原生 `D(state_cur)` 的 T2M 联合增益为 **+2.5784%** [+2.3617, +2.7977] / **+2.9649%** [+2.7108, +3.2199]；+6h T2M 降至 **+0.4459%** / **+0.2296%**。归档与原生 lead0 的七指标绝对差异来自原生状态重建/再下采样路径（见 §3.5 保真度），不是同一物理场；两者均显著优于 BG，且 lead0 的 ANAL 优势没有等量保留到 +6h。
- 连接图见 [`figure_lead0_to_lead6_seven_metrics.png`](research_v2_r2_forecast_value_tables/r2_3/figure_lead0_to_lead6_seven_metrics.png) / `.pdf`（横轴明确区分 lead0 archived、lead0 native、+6h forecast valid t+6）。

### 3.4 Score noise、η / η*、控制与保护

**噪声包络（+6h，joint 两 seed；百分点）**

| 指标 | 比较 | η_rep | BG zero/restart 扰动 `delta_control` | η* | G(1,1) | 4 组合范围 |
|---|---|---|---:|---:|---:|---|
| T2M | REAL vs META | 0.00225 | 0.00107 | **0.00225** | +0.4459 | +0.4459 … +0.4481 |
| T2M | REAL vs NC | 0.00126 | 0.00107 | **0.00126** | +0.2296 | +0.2294 … +0.2308 |
| Z500 | REAL vs META | 0.00162 | 0.00299 | 0.00299 | −0.0690 | −0.0716 … −0.0660 |
| T850 | REAL vs META | 0.00243 | 0.00104 | 0.00243 | +0.0108 | +0.0090 … +0.0108 |
| WS10 | REAL vs META | 0.00096 | 0.00226 | 0.00226 | +0.0060 | +0.0050 … +0.0069 |
| MSLP | REAL vs META | 0.00200 | 0.00216 | 0.00216 | −0.0195 | −0.0210 … −0.0180 |
| Q700 | REAL vs META | 0.00142 | 0.00143 | 0.00143 | +0.0016 | +0.0003 … +0.0023 |
| WV850 | REAL vs META | 0.00092 | 0.00062 | 0.00092 | −0.0049 | −0.0058 … −0.0042 |
| J | REAL vs META | 0.00032 | 0.00052 | 0.00052 | +0.0294 | +0.0286 … +0.0297 |

- BG 重复评分噪声：BG repeat2 vs repeat1 T2M 增益 `−0.00132%`；BG zero-writeback vs repeat1 `+0.000094%`；BG new-process restart vs repeat1 `+0.001074%`；`δ_control = max(|zero|, |restart|) = 0.00107` 百分点。各臂自身 score 波动最大值：非 J `0.00457%`，J `1.00e-5`（`score_noise_by_arm.csv`）。
- **保护诊断（vs 同 seed NC，+6h，replicate 1）**：REAL42/43 与 META42/43 全部标志 false。REAL42/43 地表退化 2t `−0.240% / −0.219%`、10u `−0.023% / −0.014%`、10v `−0.065% / −0.068%`、msl `−0.059% / +0.005%`（均 ≤0.5% 阈值，其中 3 项为改善）；七指标均无 >1% 退化；10 组无 >1%；无 ≥3 相邻层 >1%；海洋 06/18Z U/V10 最大绝对值 <0.2%（阈值 >1%）；w_1000 `+0.085% / +0.109%`（阈值 >1%）；native 初始保真 `T2M` 增量相关中位 0.966（阈值 <0.5）；无未解释 native 失真。完整见 `protections.json` / `protections.csv`。

### 3.5 保真度、机制与分层诊断

- **D(B) − archived xb**（E-v2 场统计，48 周期）：2t RMSE 中位 0.00201 K、10u 0.00334 m/s、10v 0.00352 m/s、msl 0.210 Pa、z_500 0.152 m²/s²、t_850 0.00241 K、q_700 1.72e-6 kg/kg；`identity_all=true`，无 E-v2 主阈值超限。原生起报再下采样对归档场保真：REAL T2M 增量相关中位 0.966、RMS 中位 0.101 K；原生 `D(state_cur_arm)` 与归档 `x_arm` 的 T2M RMSE 中位约 0.099–0.102 K（各臂），分层（land/ocean/high/low terrain）见 `fidelity_summary.json` 与 `fidelity_*_summary.csv`。
- **同物理变量机制（描述性，不作跨变量因果）**：+6h REAL−NC 与 META−NC 增量响应 RMS 比值中位：2t 约 2.10、10u 1.05、10v 1.04、msl 1.07、多数层 q/w/u/v ~0.84–1.27；余弦中位 2t 0.416、msl 0.800、10u 0.815、10v 0.779、z_500 0.930 等。仅说明布局/幅度，不解释为因果。
- **分层/邻域/组诊断**：`strata_metrics.csv`、`grouped_metrics.csv`、`neighbourhood.csv` 覆盖 land/ocean/high_terrain/low_terrain、四相位/季节/ACARS 状态与有无观测邻域；均基于同一 48 周期与共同分母，仅报告不做多重宣称。分析中 REAL vs NC 的 3 个负逐日簇集中在 9–11 月（见 `cluster_effects_T2M.csv`；留一簇不翻号）。

## 4. 资源账本与边界

| 项 | 数值 / 证据 |
|---|---|
| 新增 GPU 总账本（本 run，含诊断重跑、失败尝试、控制组、评分） | **6,676.09 GPU·s = 1.85447 GPU·h ≤ 14,400 s（4 h）**；剩余 7,723.91 s |
| 分解 | R2 诊断全部（3 次 4 周期诊断+评分）：1,419.43 s（初次 1,100.06 + seam 修正后再诊断 319.37）；失败正式尝试 1（seam 误报，已归档）：1,665.51 s；成功正式 48 周期：3,591.15 s（DA 43.88 + AIFS main 2,849.00 + restart 453.24 + score 244.03）|
| HDD / 设备 | 新 run 根当前约 **12.27 GiB**，估算峰值 **20 GiB**（上限 20）；仅空闲 GPU **2/3**（0/1 从未占用）；失败尝试大字段移除后保留小记录/哈希；无 NVMe、无外部科学下载；tmux 任务已结束清理 |
| 数据边界 | 2022/2023/2008–2017 数值解码 0；2023 封存链、旧 R1b 裁决与候选未改；无重训、无 FVL/DIO、无长时效、无 cycling；无自动后续 |
| 小表与原始证据 | 小表副本 `docs/experiment_logs/research_v2_r2_forecast_value_tables/r2_3/`（`MANIFEST.json`）；`r2_1/`（诊断）、`prereg/`（R2.0）、`engineering_fixes_r21.json`；HDD 原件 `formal/{da,aifs,score,analysis,run_manifest.json}`、`ledger/events.jsonl`、`logs/`、`diag/`、`formal_attempt1_aborted_seamcheck/` |

## 5. 限制与 STOP

- **单一年份/固定 48 周期开发验证**：2021 已在 R1b/R1b-fix 训练/选模中使用过，48 周期为预注册小样本；不构成独立年确认；两 seed 共享大气样本与 ERA5，跨 seed CI 不是跨种子总体或独立年区间。
- **只评估 +6h**：没有更长 lead，不能外推；lead0 收益显著大于 +6h 收益，且部分变量对 META 中性或微负，需后续研究决定是否授权新假设，但本轮不启动。
- **NaN/异常处理**：未裁剪少量负 q 值；按预注册仅记录不阻断；无其他 gross 异常。
- **结论使用**：本报告仅给出预注册 `R2_PILOT_POSITIVE` 与诊断事实；**STOP**。不进入 R3/FVL、DIO，不重训，不循环同化，不改候选/权重/阈值，不打开 2022/2023。

## 6. 交接摘要

- 实验 ID：`research_v2_r2_forecast_value` ｜ 阶段/状态：`R2.3` / **`R2_PILOT_POSITIVE`**（`PREREGISTERED_CRITERIA_MET`）｜ run `20261227T075200Z` ｜ 执行分支 `main`；正式执行树 `f93fd82`（门禁 `1710bbcf…`）；最终报告/分析树 `821330a`（门禁 `a17a06e8…`）｜ 负责人 / 交接：research side 完成本轮报告；**未启动任何后续阶段**。
- 证据：HDD `…/data/research_v2_r2_forecast_value/20261227T075200Z/{prereg,formal,diag,ledger,logs}`；小表 `docs/experiment_logs/research_v2_r2_forecast_value_tables/{prereg,r2_1,r2_3}/`；运行记录、索引与注册表更新于同日提交。
