# obs_time_pilot ｜ 多源观测（METAR 逐小时历史、探空）与时间窗口 ｜ Phase A–C 审计与实现记录

| 项 | 值 |
|---|---|
| 实验 ID | `obs_time_pilot`（计划：`docs/offgrid-da_Multisource_Temporal_Plan.md`，2026-12-13 修订版；本轮执行至 **Phase C 结束**，D–E 不启动） |
| 日期 | 运行 **2026-12-13 16:40–18:45**（本机）；报告日期 2026-12-13。基线审计基于 git `d573f0b`（Step 8.5 报告 §7.1b 同一提交），本轮改动在其后本地提交 |
| 分支 / 工作区 / 设备 | `main`；开始时工作区仅未跟踪的计划文档；机器 128 核 / 219 GiB / 4×RTX PRO 6000 Blackwell 97 GB；GPU 0 被其他用户占用（95 GB），本轮只用 **GPU 2** 做只读评估（2 min）、冒烟（1 min）与测试（2.5 min），**无训练** |
| Step 8.5 状态 | **保持暂停**：`offgrid-step8-5-scaling` 瞬时服务与 `offgrid-step8-5-summary.timer` 均未启动；`outputs/step8_5_scaling_da12/runs/` 下任何 checkpoint 未被修改（Tiny DA s42 `last.pt` 停在 step 118,000） |
| 配置与模型版本 | 历史臂：`outputs/single_da_12_aifs_background/seed{42,43}/{da,neural_correction}/formal/best.pt`（10 ep，step 43,840）；NC30：`outputs/step8_5_scaling_da12/runs/tiny/nc/seed42/best.pt`（sha256 `d62ec0a6…`，step 131,520）；loss_statistics sha `bb22d606…`；normalization（da_12 `input_std`）；逐文件 sha 见 `outputs/obs_time_pilot/baseline_audit/baseline_audit_manifest.json`、`per_cycle_2021_o0_extra_manifest.json` |
| 数据与时段 | 评估：2021 全相位 1,460 周期（result.json）、2021 每日 00Z 365 周期（Step 7 逐周期 + 本轮 NC30 补评）、2022 每日 00Z 365 周期（Step 8.5 逐周期）。数据审计：**32 个试点周期**（2021-01/04/07/10 各 15–16 日，00/06/12/18 UTC，计划 §A.2 预先固定，先跑 1 个再跑全部，未按结果换日）；只查 2018–2022 清单，2023 未触碰。外部下载合计 ≈ 220 MiB（METAR 120 个小时分区 33.5 MiB；NNJA adpupa 32 个周期 26.9 MiB + 1 个 prepbufr 探查样本 69 MiB；IGRA 3 站全记录 + 1 站当年 ≈ 97 MiB），远低于 2 GiB 上限 |
| 比较臂 | 审计：NC10（s42/s43）、NC30（s42）、DA10（s42/s43）、DA30（**NA**，未完成）、背景；实现冒烟：M1、L6、H6、M1+R、H6+R（Tiny 128×4，同配对初始化） |
| 指标与单位 | 82 通道物理 RMSE（实际 `input_std` 尺度：K / Pa / m/s / m²/s² / kg/kg / Pa·s⁻¹）；82 通道 score（da_09 冻结权重，无量纲）；增益正 = 改善；计数、分钟、站/廓线数、格点面积占比 |
| DA 实验标注 | 背景 AIFS-single-1.1 6 h（N320→0.25°→盒平均→1.5°），参考 ERA5 1.5°；NC 不读当次观测，DA 读 (t−60 min, t] METAR；**单周期**；评估对象为**分析场**（无预报）。本轮无新训练臂，所有评估均复用现有 checkpoint |
| 证据路径 | `outputs/obs_time_pilot/`：`baseline_audit/`、`metar_history/`、`radiosonde/`（含 `raw_nnja/`、`igra/`、`decoded/`，git 忽略）、`samples/`、`smoke/`、`summary/summary.md`；代码 `src/offgrid_da/obs_time/`、`src/offgrid_da/models/{temporal_encoder,radiosonde_encoder,multisource_analysis}.py`、`scripts/obs_time_pilot.py`、`scripts/nnja_bufr_decode.py`、`scripts/obs_time_pilot_setup_bufr_env.sh`；测试 `tests/test_obs_time_pilot.py`（17 项） |
| 结论 | 见 §8 |
| 未验证项 | 见 §9 |

---

## 1. 一句话

四臂统一表证实 NC 延长训练的收益遍及全部 82 通道且在 00Z 子集上已超过历史 DA；METAR 逐小时历史**可直接支持** 1/3/6/12/24 h 窗口（本地需补约 6.3 GiB 分区），6 h 窗口使可用 (站,变量) 对增加 9%、风的线性信息量显著增加；探空方面 NNJA adpupa BUFR **带可验证到报时间**（TEMP AA 中位 96 min 后到达），因此严格组每周期只有 6–24 条廓线（覆盖 6–8% 格点面积），而 IGRA 无到报时间只能做回顾组。两个输入模块与五臂冒烟全部通过，Tiny 下 H6R 单步 +15.5%。

## 2. 边界与可复现性

- 不恢复训练、不启动 timer、不改任何已有 checkpoint；不下载多年全量数据；不改 AIFS 权重；不推送。
- 新增代码全部为**加法**：`MultisourceAnalysisModel` 继承冻结的 `CrossAttentionAnalysisModel`，旧路径逐位等价（测试 `test_multisource_old_path_is_bitwise_identical_and_strict_load`），历史 da_12 checkpoint 可 `strict=True` 加载进旧路径（`test_historical_da12_checkpoint_loads_strictly_into_old_path`，step 43,840）。
- 原始报文（METAR parquet 分区、adpupa BUFR、IGRA zip）与解码 parquet、样本 `.pt` 均在 `outputs/`（git 忽略），不入库。
- BUFR 解码使用**隔离环境** `/home/user/ssd/jialiang/offgrid-da/venv-bufr`（pybufrkit 0.2.26 纯 Python；pandas 3.1.2 / pyarrow 26.0.1），由 `scripts/obs_time_pilot_setup_bufr_env.sh` 重建；项目 `.venv` 未改动（PyPI `eccodes`+`eccodeslib` 2.50 为 GRIB-only 构建，不能解 BUFR，已实测）。

## 3. A/§0.2 统一基线表 `baseline_audit.csv`

`outputs/obs_time_pilot/baseline_audit/baseline_audit.csv`：656 行 = 8 个 (seed, 年, 相位) × 82 通道；列含 BG / NC10 / NC30 / DA10 / DA30（全 NA）、各自周期数与 score、以及同一误差口径下的 `gain_NC10_minus_NC30`、`gain_DA10_minus_DA30`（NA）、`G10`、`G30`（NA）、`DA10_minus_NC30`、`BG_minus_NC10/NC30`。逐通道值按 Step 7 channels82 的固定比例 `input_std/physical_std` 从 result.json 的 da_09 尺度换算（比例与 normalization.json / loss_statistics.json 逐位一致，脚本内校验）。

| 年 | 相位 | seed | 周期 | BG | NC10 | NC30 | DA10 | DA30 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 00Z | 42 | 365 | 0.980880 | 0.927037 | **0.922699** | 0.924097 | NA |
| 2021 | 00Z | 43 | 365 | — | 0.927850 | NA | 0.924781 | NA |
| 2021 | all | 42 | 1,460 | — | 0.817031 | **0.811382** | 0.813950 | NA |
| 2021 | all | 43 | 1,460 | — | 0.817253 | NA | 0.814027 | NA |
| 2022 | 00Z | 42 | 365 | 0.983898 | 0.931859 | **0.927698** | 0.929309 | NA |
| 2022 | 00Z | 43 | 365 | — | 0.932447 | NA | 0.929886 | NA |

同一误差口径（s42，T2M；四地面变量组相对均值）：

| 年 | 相位 | ΔNC = NC10−NC30 (K) | G10 = NC10−DA10 (K) | DA10−NC30 (K) | ΔNC 地面4组 | G10 地面4组 | DA10−NC30 > 0 的通道数 /82 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2021 | all | 0.002982 | 0.001842 | +0.001140 | 0.98% | 0.58% | 81 |
| 2021 | 00Z | 0.003226 | 0.002527 | +0.000699 | 0.75% | 0.55% | 71 |
| 2022 | 00Z | 0.003267 | 0.002538 | +0.000729 | 0.71% | 0.48% | 72 |

- **2021-00Z 对齐子集由本轮补齐**：NC30 s42 只读评估 365 周期（`eval-nc30-2021o0`，与 Step 8.5 评估同一代码路径），同轮重算 DA10 s42 作为锚点：T2M 与 Step 7 记录差 3.2e-6 K（门 1e-4；全通道最大差 2.9e-4，源于本机重生成的 AIFS 背景非逐位一致，与 Step 8.5 报告 §9 一致）。
- **分母不同不得直接比较**：00Z 子集的 G10（0.00253 K）约为全相位（0.00184 K）的 1.4 倍；2022（仅 00Z）与 2021 全相位之差不能相减归因。NC30 在 00Z 子集上 T2M 已优于 DA10（2021 +0.0007 K，2022 +0.0007 K），但在全相位 82 通道上 DA10 仍在 81/82 通道占优（NC30 在 00Z 子集 71/72 通道占优）——两种口径方向一致：**网格口径下 NC 的训练收益已接近/超过历史 DA 的观测收益**；留出站实测上 DA 的优势未被本轮检验（需 DA30）。
- **§7.1b 聚合方式复核**：score 复现 0.817031→0.811382；「占总分改善」列 = loss 权重加权的 score² 降幅份额，逐组复现（12.2/12.8/13.0/13.8/11.2/4.9/4.3/5.6/8.5/13.5%）。**「组内归一化 MSE 改善」列是另一种聚合**：`1 − mean_i(mse30_i)/mean_i(mse10_i)`（组内未加权的归一化 MSE 均值，由归一化误差最大的层主导），与 loss 加权值不同：位势 1.90% vs 1.57%、u 0.73 vs 0.66、v 0.52 vs 0.60、T 0.52 vs 0.80、q 0.92 vs 1.04、w 0.90 vs 1.57。w 的权重份额显示 0.0% 是舍入（未舍入 ≈ 0.03%），13.5% 来自其 score² 降幅。后续报告建议两列并列注明口径。2022 展示值相减 −0.004161 与摘要 −0.004162 的差异属末位舍入，全精度 score 0.9318593075930458 → 0.9276978050437020。
- 未独立复算的项：DA30 全部 NA；NC30 s43、Small/Base 未开始；DA10−DA30、G30、G30−G10 均 NA。

## 4. METAR 逐小时历史可用性（32 周期，W = 1/3/6/12/24 h）

数据：WB2 `metar-timeObs-by-hour`（MADIS，43 列；`timeObs`/`timeReceived` 逐报可验证）。本地原缓存只含每日 12 个小时（围绕 00/06/12/18 的 1 h 窗口读取的小时），本轮补下 120 个分区（33.5 MiB）；`outputs/cache` 现 6.2 GiB，补齐 2018–2022 全部小时约需再 6.3 GiB（43,824 分区 × 0.29 MiB ≈ 12.5 GiB 总量）。

| W (h) | 上下文站（任一变量） | T2M 站 | u10 站 | MSLP 站 | 最新 (站,变量) 对 | T2M 最新报告年龄 p50 / p95 (min) | 相对 W=1：站 / T2M / 风 / 对 |
|---|---:|---:|---:|---:|---:|---|---|
| 1 | 3,806 | 3,784 | 3,598 | 1,502 | 16,050 | 4 / 10 | — |
| 3 | 3,928 | 3,904 | 3,844 | 1,539 | 17,018 | 5 / 15 | +3.2 / +3.2 / +6.8 / +6.0 % |
| **6** | **4,025** | **4,004** | **3,975** | **1,542** | **17,500** | 5 / 60 | +5.8 / +5.8 / +10.5 / **+9.0 %** |
| 12 | 4,160 | 4,141 | 4,112 | 1,570 | 18,052 | 5 / 213 | +9.3 / +9.4 / +14.3 / +12.5 % |
| 24 | 4,226 | 4,205 | 4,188 | 1,580 | 18,359 | 5 / 305 | +11.0 / +11.1 / +16.4 / +14.4 % |

- 32 周期中位数；W=6 的 T2M 站数 3,408–4,092（最稀疏 2021-07-15 00Z，源端缺口）；相位与月份中位数差异 <3%。
- **延迟**：收到−观测 p50 7 min、p95 14 min；每周期仅 ≈50 条窗口内报文因收到晚于 t+30 min 被排除。**敏感性**：若截止改为「收到 ≤ t」，W=1 的最新对从 16,050 降到 13,310（中位 −17%，首个周期 −31%）——+30 min 到报宽限是主线可用性的前提，计划 §A.4 的 t 截止敏感性必须单列。
- **样本一致性**：W=1 的逐站逐变量逐值结果与生产 token 缓存（`metar_multivar_cache`）完全一致（32/32 样本 `M1_consistent=True`，单元测试 `test_w1_equals_frozen_build_records_and_dedup`）；重复报文以最早收到者为准、事后订正不替换、迟到报文内容不影响输入（测试 3 项）。
- **L6 / H6 样本**（`outputs/obs_time_pilot/samples/`）：L6 对数/M1 = +7.9%（00Z +11.5%、06Z +6.8%、12Z +5.8%、18Z +12.7%）；H6 六个 hourly 槽填充率 92%，97–99% 的 token 有 ≥2 个有效槽（可做计划 B1 的打乱诊断）。
- **历史槽能提供什么（任务 5，线性代理）**：以站点处双线性 ERA5 为参考、只用 ≥2 槽的 token 合并拟合——上一小时槽对 T2M 的 R² 增量 +0.0009（0.9614→0.9623）、MSLP 0（0.9724）、**u10 +0.036（0.599→0.634）、v10 +0.072（0.571→0.643）**。即历史值对风的增量信息最明显，对 T2M/MSLP 在线性意义上几乎为零；这是对站点处格点值的代理，不代表对网格分析误差的作用，H6 的价值须由匹配重训判定。原始 METAR 还含 `pressChange3Hour`（3 h 变压）等未用字段，可作为后续"无序历史汇总"特征。
- **别名/重叠**：每周期 5,223–5,307 个站名中，同址（0.02° 内）异名且 context/heldout 角色混合 5–7 组，并集 7 组（CNDT/CYIO、CVRA/CYRV、CWVT/CYVT、CWZT/CYDN、CYCY/CZCY、CYGH/CZGH、PTPN/PTTP，均为新旧 ICAO 码同址）。建议：新实验在输入端把 context 别名与其 heldout 孪生站一并屏蔽，评估站集合不变；本轮未改缓存。

## 5. 探空数据

### 5.1 NNJA（NOAA/NASA Joint Archive，AWS S3 公共桶 `noaa-reanalyses-pds`，CC BY 4.0，Frolov et al. 2026 BAMS）

清单 2018–2022（只列表、未下载全量；`outputs/obs_time_pilot/radiosonde/nnja_inventory_2018_2022.json`）：

| 流 | 周期覆盖 2018 / 2019 / 2020 / 2021 / 2022 | 体积/年 | 中位文件 |
|---|---|---:|---|
| `conv/convbufr/adpupa`（高空 BUFR，含到报时间） | 1459/1460 · 1460/1460 · 1449/1464 · 1428/1460 · 1340/1460（缺 1/0/15/32/120 周期） | 1.2 GiB | 0.8–1.4 MiB |
| `conv/convbufr/adpsfc`（地面 BUFR） | 1459 · 1460 · 1449 · 1460 · 1460（缺 1/0/15/0/0） | 20–24 GiB | 14–17 MiB |
| `conv/prepbufr` | 全 | 92–121 GiB | 62–87 MiB |

2021 年缺 2021-07-25–26 等整天，2022 年缺 120 个周期（清单不保证各年各周期齐全，与计划 §A.3 提示一致）。adpupa 全量 2018–2022 ≈ 6.1 GiB，在本轮预算内可一次取回（未做）。

**解码审计**（32 周期，`venv-bufr/bin/python scripts/nnja_bufr_decode.py` → `decoded/adpupa32_*.parquet`；12,727 报告 / 47,697 部分 / 1,095,785 层；文件 sha 见 `raw_nnja/manifest_adpupa_32cycles.json`）：
- 消息布局：NCEP 重编码 WMO 3-10-200（centre 7，master 29，local 1），标称 YEAR/MNTH/DAYS/HOUR + **每部分一条接收时间**（RCTS 008202 = NCEP 本地表 0-08-202：1=NCEP、2=NWSTG、4–7 = TEMP AA/BB/CC/DD、8–11 = PILOT AA..DD；RCYR/RCMO/RCDY/RCHR/RCMI）+ 公报头（BUHD/BORG/BULTIM/BBB）+ RPID/WMOB/WMOS/经纬/站高 + 放球时刻 UALNHR/UALNMN（67.5% 报告有）+ 每部分 RATP/A4ME/CORN（订正标识，0.7% 报告 CORN=1）/UAPART + 层（VSIG、PRLC Pa、GP07/10、TMDB K、TMDP K、WDIR/WSPD、SDMEDIT 质量码）。
- **无逐层时间**；且所有部分头位于**一个**延迟复制之前，层无法归属到单独部分 → 廓线按报告整体处理，整条受其 TEMP 部分最晚到报时间限制（计划 §A.5 整报一次到达规则）。
- 放球 − 标称：p50 −30 min（p5 −60，p95 +15）；收到 − 标称：**TTAA p50 96 / p95 160 min（16.2% 在 30 min 内）**，TTCC 117 / 166（0.6%），TTBB 94（16.9%），TTDD 113（0.7%）；PILOT PPBB 40 min（34.8%）。
- **严格组**（放球 ∈ (t−6h, t] 且 TEMP 部分收到 ≤ t+30 min）：00Z 中位 **16 条**（6–18，窗口内 TEMP 报告 ≈571）、12Z 13（11–24）、06Z 3（2–9）、18Z 2（0–7）；1000 km 内有严格廓线的格点面积 7.1% / 5.9% / 1.0% / 1.2%，而只看到报时 58% / 59% / 14% / 14%。即**到报延迟是严格组稀疏的唯一原因**，06/18Z 还叠加"00Z 放球在窗口外"。
- 延迟到报的廓线（仅回顾组）：00Z ≈686 条/周期，其 T/u/v 在 ≥850 / 500–850 / <500 hPa 三段均有 ≥98% 覆盖。

### 5.2 IGRA 2.2（NCEI）

站点清单 2,932 条，末年 ≥2018 的 1,049 条、≥2022 的 976 条；`data-y2d` 814 站在报。抽样 3 站全记录（Abu Dhabi、Melbourne、Shionomisaki；Buenos Aires 2018–2022 无探空）：每年 700–820 次（00/12Z，放球约标称前 1 h），规定层 13–14/16 层 T/W/Z ≥99%，露点 ≥400 hPa 100%、更高层 66–91%，~98 层/次。**ETIME 逐层时间在 2018–2022 几乎全缺（<0.1%）**；无到报时间；QC 为气候态事后检查 → **仅回顾性**。

### 5.3 逐源结论

| 源 | 结论 | 依据 |
|---|---|---|
| METAR（WB2/MADIS 逐小时） | **严格可用**（1/3/6/12/24 h 均可；+30 min 宽限必需） | §4 |
| NNJA adpupa 探空 | **严格可用但稀疏**（00/12Z 每周期 6–24 条，6–8% 面积）；**仅回顾性** 组 98%+ 可用 | §5.1 |
| IGRA 2.2 探空 | **仅回顾性** | §5.2 |
| NNJA prepbufr / adpsfc | **尚不确定**（prepbufr 528 GiB 未解码；adpsfc 地面 106 GiB 未取样） | 仅清单 |
| 浮标/船舶/SYNNOP | **缺失**（本轮未查，按计划排在探空之后） | — |

## 6. 实现、测试与资源（Phase C）

模块（`src/offgrid_da/`）：
- `obs_time/metar_timeline.py`：小时桶 `(t−k−1h, t−kh]`、严格截止、每站每变量每桶最新、L6 最新、审计与别名扫描；`obs_time/radiosonde.py`：NNJA 清单/下载、解码 parquet 读取、放球/到报规则分层（strict / by_t / retrospective_only / launch_outside_window / received_missing）、三段 band 汇总、1000 km 格点覆盖、IGRA 解析；`obs_time/sample_builder.py`：M1/L6/H6/R 样本；`obs_time/smoke.py`、`history_information.py`、`reporting.py`、`baseline_audit.py`。
- `models/temporal_encoder.py`：共享标量编码 + 真实时间差嵌入 + 变量嵌入 + 单层因果自注意力（显式组合掩码，全屏蔽行只开对角，保证无 NaN），取最后有效步，空序列输出严格零；`models/radiosonde_encoder.py`：15 维段特征 → LayerNorm/MLP；`models/multisource_analysis.py`：在冻结模型上加 temporal（token 相加）与 radiosonde（独立注意力支路，半径 1000 km、每查询 ≤12 token）两个可选模块，所有源为空时增量严格为零。

测试 `tests/test_obs_time_pilot.py` 17 项全过；全套 `pytest -m "not slow and not requires_gcs"` **179 过 0 败**（`outputs/obs_time_pilot/pytest_regression.log`）。覆盖：窗口端点半开与跨日跨年、迟到/订正/重复、迟到报文内容不改输入、风向转换与静风/缺风向、留出站别名、W=1 与冻结 `build_records` 一致、全缺测无 NaN、探空窗口/到报/未来廓线/放球缺失回退、气压单位与分段、IGRA 解析缺测码、旧路径逐位等价与严格加载、因果性与掩码不变量、空源严格为零、L6/H6 邻居一致、首步零输出头阻断与第二步新模块梯度、历史 da_12 checkpoint 严格加载。

冒烟（真实样本 4 个：2021-01-15 00/06/12/18Z；Tiny 128×4，batch 1，前+反向；`outputs/obs_time_pilot/smoke/smoke_tiny.json`）：

| 臂 | 参数（新增） | 单步中位 ms（范围） | 峰值显存 MiB | 相对 M1 |
|---|---:|---|---:|---|
| M1 | 1,610,194（0） | 327（323–328） | 14,854 | — |
| L6 | 1,610,194（0） | 329（329–330） | 14,862 | +0.7% |
| H6 | 1,697,618（87,424） | 338（337–338） | 15,303 | +3.3% |
| M1+R | 1,695,344（85,150） | 367（363–368） | 15,447 | +12.3% |
| H6+R | 1,782,768（172,574） | 377（376–379） | 15,896 | +15.5% |

五臂 × 4 样本全部通过：空源恒等（分析 = 背景）、初始化恒等、82 通道、有限；新模块在第 2 步有梯度；探空屏蔽 ≡ 无探空（逐位）、有探空时输出改变（严格组 9–43 段）；历史屏蔽 ≡ 无历史。探空支路开销主要来自对 29,040 个格点查询再做一次注意力（+12%），与段数无关。

年度预算估算：METAR 逐小时全量 12.5 GiB（补 6.3 GiB）；L6/H6 token 缓存约为现有 12 GiB 的 1.2–1.5 倍；adpupa 全量 6.1 GiB（解码 parquet ≈ 3–4 倍）；建缓存 CPU ≈ 1.3 s/周期（26 分区 + 解析）→ 5,844 周期 ≈ 2.1 CPU·h，一次性；GPU：H6R 30 epoch ≈ 13.8 h 纯计算（含 I/O 约 14–16 h，按 Step 8.5 Tiny DA 实测速率外推），显存 ≈ 16 GB。

## 7. 真实命令

```bash
cd /home/user/ssd/jialiang/Projects/offgrid-da
# 0) 隔离 BUFR 环境（一次性）
scripts/obs_time_pilot_setup_bufr_env.sh
# 1) 统一基线表（复用现有统计量；DA30 = NA）
.venv/bin/python scripts/obs_time_pilot.py audit-baseline
# 2) NC30 Tiny s42 的 2021 每日 00Z 只读评估（+DA10 s42 锚点）——GPU 2，约 2 min
.venv/bin/python scripts/obs_time_pilot.py eval-nc30-2021o0 --gpu 2
.venv/bin/python scripts/obs_time_pilot.py audit-baseline        # 重建含 2021-00Z NC30 的表
# 3) METAR 逐小时历史审计（先 1 个周期，再 32 个；补下载缺失小时分区）
.venv/bin/python scripts/obs_time_pilot.py audit-metar --cycles first --allow-download
.venv/bin/python scripts/obs_time_pilot.py audit-metar --cycles all --allow-download --download-budget-mib 256
# 4) NNJA 清单（只列表）与探空审计（解码在隔离环境）
.venv/bin/python scripts/obs_time_pilot.py audit-nnja-listing
/home/user/ssd/jialiang/offgrid-da/venv-bufr/bin/python scripts/nnja_bufr_decode.py \
   --files outputs/obs_time_pilot/radiosonde/raw_nnja/gdas.2021*.adpupa.bufr_d.nr \
   --out outputs/obs_time_pilot/radiosonde/decoded --tag adpupa32
.venv/bin/python scripts/obs_time_pilot.py audit-radiosonde
# 5) 样本、历史信息量、冒烟、汇总
.venv/bin/python scripts/obs_time_pilot.py build-sample --cycles all --with-radiosonde
.venv/bin/python -c "import sys; sys.path[:0]=['src','scripts']; from offgrid_da.obs_time import history_information as hi; hi.run()"
.venv/bin/python scripts/obs_time_pilot.py smoke --gpu 2 --scale tiny --steps 3 --arms M1,L6,H6,M1R,H6R
.venv/bin/python scripts/obs_time_pilot.py summarize
# 6) 测试
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m pytest tests/test_obs_time_pilot.py -q
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m pytest -m "not slow and not requires_gcs" -q
```

## 8. 结论（按用户五项）

1. **基线审计**：统一表建成；NC10/NC30/DA10 的 2021 全相位、2021-00Z（NC30 为本轮补评）、2022-00Z 数字全部由现有统计量或只读评估复现；DA30 = NA。NC 延长训练的收益遍及 82 通道，且在 00Z 子集（与 2022 同频次）上 NC30 T2M 已优于历史 DA10（2021/2022 各 +0.0007 K），G10 在 00Z 子集为 0.0025 K（全相位 0.0018 K）——**相位组成影响观测增益，不可跨分母比较**。§7.1b 两列聚合口径不同已定位并记录。
2. **METAR 逐小时历史**：支持 1/3/6/12/24 h 全部窗口；W=6 增 9% 最新对（风 +10.5% 站），W=12/24 边际递减；延迟 p50 7 min / p95 14 min，但 t 截止敏感性会丢 17–31% 的最新报告。线性信息量代理显示历史对风最有增量（u10 R² +0.036、v10 +0.072），对 T2M/MSLP 几乎为零。
3. **探空**：NNJA adpupa 有可验证到报时间（每个 TEMP/PILOT 部分），2018–2022 周期覆盖 90%（2022 缺 8%）；TEMP AA 中位 96 min 到达，严格组每周期 6–24 条、6–8% 格点面积；无逐层时间（两源皆然）；IGRA 仅回顾性。
4. **实现/测试/资源**：两个输入模块 + 多源模型 + 数据工具链完成，17 项新测试与全套 179 项通过，五臂冒烟通过，H6R 单步 +15.5%。
5. **能提供什么**：历史 METAR 直接作用变量为 T2M/Td/U10/V10/MSLP（风的增量信息最明确；间接经背景订正映射影响全层，NC30 已证明低层订正可外溢到高空）；探空直接对应 T/u/v 的全部 13 个规定层（10–1000 hPa，≥99% 覆盖）、Td ≥400 hPa 100%（更高 66–91%），可间接约束位势/q/w；但**严格组太稀疏**，无法作为主检验的依据。

## 9. 未验证项与风险

- DA30、NC30 s43、Small/Base 全部待训练；G30、G30−G10、DA10−DA30 为 NA；留出站实测口径的 NC30 vs DA10 未在本轮检验（需 Step 8 的逐报告评估扩展到 NC30）。
- 32 个试点周期的探空/METAR 数字是 2021 单年四季抽样，不代表 2018–2022 全部；NNJA 2022 缺 120 个周期。
- 历史信息量是站点处线性代理，不是网络效果；H6/L6 的实际收益须由 D 阶段匹配重训判定。
- prepbufr（528 GiB，可能含每层到报信息）与 adpsfc 地面 BUFR 未解码；海洋观测未查。
- 探空层无法归属到 TEMP 的 AA/BB/CC/DD 部分，CORN=1 订正报与原始报的去重只按收到时间先后；跨源（SYNOP/METAR/探空地面层）同站别名只做了 METAR 内部扫描。
- 本轮补下载的 METAR 分区与 NNJA/IGRA 原件在 `outputs/`（git 忽略），重建机器需重跑上述命令。

## 10. 下一步正式实验建议（D 阶段；需另行获得训练安排）

1. **先决条件**：(a) 补齐 METAR 逐小时分区（≈6.3 GiB，公开 GCS）并建立 L6/H6 逐周期 token 缓存（全部 5,844 周期，≈2 CPU·h）；(b) 在输入端屏蔽 7 组别名孪生站；(c) 决定探空组别。
2. **探空组别决策**（建议）：严格组（6–24 条/周期）不足以支撑 +6 h T500 主检验；建议主检验改用 **"下一周期可见"组**（到报 ≤ t+6h30，即 00Z 廓线用于 06Z 分析，覆盖 ~58% 面积但延迟 6 h）或 **回顾组**（全部窗口内廓线）并在报告中明确标注为回顾性；严格组保留为敏感性表。三者不可混用。
3. **五组匹配重训**（M1/L6/H6/M1R/H6R，seed 42/43，Tiny 128×4，锁定 Step 8.5 配方：30 epoch、balanced loss、同静态输入、同选模）：每次 13.8–15 h 纯计算，10 次 ≈ 6–7 天单卡；按 Step 8.5 的 systemd 队列模式启动，并与 Step 8.5 剩余臂（DA s42 续跑、s43 对、Small/Base）协调 GPU 顺序。
4. **评估**：按计划 §D/E 输出 82 行长表、G/Δ 差中差、7 日块 bootstrap；补 H6 打乱诊断与"无序历史汇总"臂。
5. **等待 Step 8.5 主线完成后再确定 D 阶段基线**（NC30 s43、DA30），避免以单种子 NC30 作为唯一对照。
