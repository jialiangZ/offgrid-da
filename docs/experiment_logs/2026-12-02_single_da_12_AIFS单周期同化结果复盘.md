# single_da_12（AIFS-1.1 背景）单周期同化结果复盘

| 项 | 值 |
|---|---|
| 复盘日期（本次讨论） | **2026-12-02** |
| 原始实验日期 | 2026-11-11（P0 环境/冒烟）～ 2026-11-19（P4 收官、契约冻结）；formal 训练 2026-11-17 10:47–20:26 |
| 原最终报告日期 | 2026-11-19（git `cbfb75e`） |
| 本次服务器核验日期 | 2026-12-02，分支 `main`，HEAD `328fdf6`，核验前工作区干净 |
| 原最终报告（归档后路径） | [`2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md`](2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md)（正文原文保留） |
| 冻结协议 | `docs/P3_PROTOCOL_FREEZE.md`（2026-11-15） |
| 契约 | `configs/forecast/aifs_single_1_1_6h_contract.json`（frozen_on 2026-11-19） |

**一句话**：把 82 通道背景从 ArchesWeather-250k 换成 AIFS-single-1.1 后，在**完全匹配**的训练配方下，2021 验证年全球 T2M 分析 RMSE 从 0.4351 K（da_09 DA）降到 0.3760 K（da_12 DA），但其中 **96.7%** 的降幅由无观测的 NC 臂独立取得，当次 METAR 观测的边际贡献只有 **0.00176 K（相对 NC 0.47%）**，比 da_09 时代的 0.00365 K 减半。2022 测试年（仅 00Z 相位、365 周期）复现 DA 分析精度，但该年**没有评估 NC 臂**，观测边际无法在跨年口径下复核。**没有任何实验把 AIFS 版分析场写回 AIFS 再预报**，预报收益为零证据。

---

## 1. 三个比较对象与时间顺序

### 1.1 以 12 UTC 为例的一条样本链（按代码核实）

| 步骤 | 内容 | 证据 |
|---|---|---|
| ① 输入 | ARCO ERA5 0.25° 分析场 **00 UTC 与 06 UTC** 两帧（各 90 通道）→ earthkit 线性重网格到 N320 | `experiments/aifs-background/run_aifs_background.py` 第 139–151 行：`t_prev = t − 6h`，`flat[0::2]=prev, flat[1::2]=cur` |
| ② 背景 | AIFS-single-1.1 以 `date=t(=06Z)`、`lead_time=6h` 前向一步 → **x_b(12 UTC)**；输出 N320→0.25° 线性→7×7 盒平均→stride-6 → 1.5°（240×121）82 通道物理值 npz | 同文件第 153–163 行；契约 `time.history_pair: for valid time V the model consumes state at V-6h (init) and V-12h (prev)` |
| ③ NC | 只读 x_b(12 UTC)，输出分析 x_a(12 UTC)；`observations_unused: true` | `scripts/train_error_balanced.py` 第 47–48 行（NC = `trainer.BackgroundCorrection(torch_model)`）；`outputs/single_da_12_aifs_background/seed*/neural_correction/formal/result.json` `checks` |
| ④ DA | 读同一 x_b(12 UTC) **+ 当次窗口内 METAR**，输出 x_a(12 UTC) | 同文件 `model(x,o)['analysis']`；配置 diff：DA 与 NC 的 `config.json` 仅 `name` 不同 |
| ⑤ 参考 | ERA5 1.5°（era5_240，面积平均产品）12 UTC 场；两者分别与之比较 | `src/offgrid_da/data/full_state_data.py`；`error_balanced.py` |

**结论**：AIFS 的 12 UTC 背景**确实**由 00 与 06 UTC 两帧产生（历史描述正确）。NC 与 DA **并行读取同一背景**，DA 额外读取 11:00–12:00 的 METAR；两者各自给出 12 UTC 估计，与 12 UTC 的 ERA5 比较。**单周期**：每个周期独立，分析场从不回传给预报模式。

### 1.2 观测时间窗口与接收截止（区分"发生时间"与"收到时间"）

按 `src/offgrid_da/data/metar_multivar.py` `POLICY` 与 `build_records()`（第 20、45–46 行）及 `qc.py`：

| 量 | 字段 | 规则（对有效时刻 t 的分析） |
|---|---|---|
| 观测**发生**时间 | `timeObs` | `(t − 60 min, t]`，半开区间（`apply_time_window`） |
| 系统**收到**报告时间 | `timeReceived` | `≤ t + 30 min`（`apply_received_cutoff`，"latency tolerance"） |
| 变量 | — | 5 类：T2M / U10 / V10 / 2 m 露点 / MSLP（`SPECS`，ID 0–4） |
| 去重 | — | 每站每变量保留 `timeObs` 最新一条（`dedup_keep="last_timeObs"`） |
| 站点划分 | — | seed 42，heldout 20%；heldout 只做评估不进输入 |

即 12 UTC 的 DA 最多使用 **11:00–12:00 发生、且 12:30 前已收到**的报告。"58 分钟内发生"是观测发生时间，"30 分钟"是系统收到时间的容忍窗，两者是不同字段。

### 1.3 与 da_09 的匹配关系（唯一差异 = 背景来源）

`scripts/run_single_da_12.py` 以 `outputs/single_da_09_full82_loss_balanced/seed42/da/formal/config.json` 为底，只改 `seed / name / forecast_checkpoint_sha256 / background_source`。实测（`result.json`）：

| 项 | da_09 | da_12 |
|---|---|---|
| 结构 | `CrossAttentionAnalysisModel(channels=82, dim=128, heads=8, depth=4, injection=layered, radius_km=1000, max_neighbors=80, query_chunk=256)` | 同 |
| 配对初始化 sha | s42 `436cc3b2eb1bc9e5…` / s43 `25913743687d5a83…` | **逐字节同** |
| 损失统计 sha | `bb22d6060334db7a…` | 同（沿用 da_09 的 `loss_statistics.json`） |
| 预算 | 43,840 步（10 epoch × 4,384），batch 1 | 同 |
| 背景 | ArchesWeather-250k（ckpt `267641ee…`） | AIFS-single-1.1（ckpt `6acedcd2…`） |
| 数据签名 train | `614c6fff…` | `4d3dd74c…`（背景不同，预期不同） |

---

## 2. 主表：背景 / NC / DA（2021 验证年）

### 2.1 原始值（来自 `outputs/single_da_12_aifs_background/seed{42,43}/{da,neural_correction}/formal/result.json`，未舍入）

| 对象 | 读取当次观测？ | 全球 T2M RMSE（K） | 年份 | 时次数 | 种子数 |
|---|---|---:|---|---:|---:|
| 背景（AIFS-1.1 6h，盒平均 1.5°） | — | **0.429807** | 2021 | 1460 | 1（确定性；四臂 `baseline` 字段逐位相同） |
| NC（neural_correction） | 否 | s42 0.377711 / s43 0.377732 → **0.377722** | 2021 | 1460 | 2 |
| DA | 是（§1.2） | s42 0.375869 / s43 0.376055 → **0.375962** | 2021 | 1460 | 2 |

单位 K；参考场 ERA5 1.5°（非无误差真值）；cos-纬度加权、**先按时次池化再开方**（见 §2.3）。历史核对值 0.42981 / 0.37772 / 0.37596 **全部复现**。

### 2.2 派生量

| 量 | 定义 | 值 | 含义 |
|---|---|---:|---|
| 背景 − DA | 整个系统相对原始背景的总改善 | **0.053845 K**（背景的 12.53%） | 背景桥接 + 观测之和 |
| NC − DA | 与匹配无观测模型相比，使用当次观测的额外改善 | **0.001760 K**（相对 NC 0.466%） | 观测边际；历史值 ≈0.00176 K / 0.47% ✓ |
| (背景 − NC)/(背景 − DA) | NC 取得的总降幅比例 | **96.73%** | **特定指标**（全球 T2M RMSE）的降幅比例，不是普适"贡献率" |

按种子分别计算再平均：s42 NC−DA = 0.001842（0.488%）、s43 = 0.001677（0.444%）；NC 占比 96.58% / 96.88%。两种聚合法在 1e-5 K 内一致。

### 2.3 聚合方式与精度

- **指标定义**（`scripts/train_error_balanced.py::evaluate`，第 57–71 行）：对每个种子，`RMSE = sqrt( Σ_{1460 周期, 格点} cosφ·(分析−ERA5)² / Σ cosφ )`——先把 1460 个周期的加权误差平方和池化，再开方；纬度权重 `cos(90°→−90°, 121 行)` 并 `clamp_min(0)`。
- **种子聚合**：表中 NC/DA 为两种子**池化 RMSE 的算术平均**；派生量在此平均上计算（"先按种子平均，再作差"）。
- **精度**：全部由 `result.json` 的 float64 原值计算，表中 6 位小数可信；若只用报告的 5 位小数表值复算，三项分别为 0.05385 / 0.00176 / 96.73%，与原始值一致。
- **best_step = 43,840（末步）**，四臂皆然——与 da_09 相同的"best 停在末步"未收敛警示（cosine 尾部效应），不是收敛证据。

---

## 3. 对照：da_09（Arches）与 da_11

### 3.1 da_09 vs da_12（同 trainer / 损失 / 预算 / 初始化，仅背景不同；2021，1460 周期）

| 量 | da_09（ArchesWeather-250k） | da_12（AIFS-1.1） | 变化 |
|---|---:|---:|---|
| 背景 T2M | 0.441409 | 0.429807 | −2.63% |
| DA（s42/s43 → 均） | 0.434938 / 0.435161 → 0.435050 | 0.375869 / 0.376055 → 0.375962 | −13.6% |
| NC（s42/s43 → 均） | 0.438341 / 0.439058 → 0.438700 | 0.377711 / 0.377732 → 0.377722 | −13.9% |
| 背景 − DA | 0.006359 K（1.44%） | 0.053845 K（12.53%） | ×8.5 |
| **NC − DA** | **0.003650 K**（NC 的 0.831%） | **0.001760 K**（0.466%） | **减半** |
| (背景−NC)/(背景−DA) | 42.6% | 96.73% | NC 主导 |

原始值来自 `outputs/single_da_09_full82_loss_balanced/seed*/{da,neural_correction}/formal/result.json`；历史值 "NC − DA ≈ 0.00365" 复现（协议文本中的 0.0034 K 是 s42 单值 0.003403）。

### 3.2 da_11 单列（不与 da_09 拼组）

`single_da_11_multiscale` 是**结构实验**（per-layer radius/neighbors 调度），Arches 背景，**只有 DA 臂、无 NC 臂**，因此 **NC − DA 对 da_11 无定义**，不能与 da_09 合并为同一组"观测边际"对照。它的角色是传统 DA 比较的神经主臂：

| 臂（Arches 背景，2021，1460 周期，池化） | T2M (K) |
|---|---:|
| 背景 | 0.44141 |
| var3d / letkf | 0.43979 / 0.43905 |
| da_09 s42/s43 | 0.43494 / 0.43516 |
| **da_11 s42/s43** | **0.42842 / 0.42839** |
| nc s42（= da_09 NC s42） | 0.43834 |

来源：`outputs/traditional_da_v1/final/2021/comparison.json`；da_11 formal 原始值 `outputs/single_da_11_multiscale/seed*/da/formal/result.json` = 0.428423 / 0.428385。**AIFS 背景 × da_11 结构**的交叉实验未做（注册表待办"待立项"）。

### 3.3 冻结协议中 0.004 K 阈值对应哪一项差值

`docs/P3_PROTOCOL_FREEZE.md` 第 46 行原文：**"DA 整体收益收窄（< −0.004 K vs 背景）→ 背景改善挤压观测边际价值（SNR 挤压方向）"**——按字面，阈值作用于**整体收益（背景 − DA）**。

| 读法 | 对应差值 | 实测 | 判定 |
|---|---|---:|---|
| 协议字面 | 背景 − DA | 0.053845 K ≫ 0.004 | 落入"持平/放大 → 桥接价值上升"分支 |
| 最终报告实际套用（§3.3 表） | **DA − NC** | 0.001760 K < 0.004 | 报"观测边际挤压方向成立" |

结论：最终报告的"SNR 挤压"判定是对阈值**换了差值**后的事后解读（DA−NC 相对 da_09 的 0.00365 K 减半，方向上确与"挤压"一致），**不是预注册文本的直接命中**；协议字面分支（放大）也同时成立。两份文本应并列陈述，引用时须注明"阈值按 DA−NC 解读"。

### 3.4 2022 跨年评估：抽样与匹配臂

**实际抽样**（`scripts/eval_independent_2022_da12.py`，默认 `--stride 4 --offset 0`）：`idxs = range(0, 1460, 4)` → **每日 00 UTC 一个周期，共 365 个**，覆盖 2022-01-01T00 ～ 2022-12-31T00；**不是全年四相位**。00Z 相位系统偏易（TRADITIONAL_DA_V1_SUMMARY §4.7：背景 00Z 0.4207 vs 全年 0.4414）。

| 臂 | 2022 结果是否存在 | 口径 | T2M (K) | 证据 |
|---|---|---|---:|---|
| AIFS 背景 | ✅ | o0 / 365 | **0.408175** | `outputs/step6_independent_2022_da12/results_2022_o0.json` |
| da_12 DA s42 / s43 | ✅ | o0 / 365 | **0.348967 / 0.349200** | 同上 |
| **da_12 NC** | **❌ 未评估** | — | — | — |
| Arches 背景（匹配对照） | ✅ | o0 / 365 | 0.426012 | `outputs/step6_independent_2022/results_2022_o0.json` |
| da_09 s42 / s43（匹配对照） | ✅ | o0 / 365 | 0.415229 / 0.415397 | 同上 |
| da_11 s42 / s43（匹配对照） | ✅ | o0 / 365 | 0.410770 / 0.409786 | 同上 |
| NC（任何背景） | ❌ | — | — | step6 系列未评估 NC |

- 原报告 "vs da_09 2022 档案 0.4152 = −15.9%" 已核实：0.4152 = `results_2022_o0.json` 中 **da09_s42**（0.415229），与 da_12 同为 o0/365 口径，**抽样匹配**；(0.415229−0.348967)/0.415229 = 15.95%。
- 2021 锚点（同 o0 口径，`step6_independent_2022_da12/results_2021_o0.json`）：背景 0.409021，da_12 0.347864 / 0.347986 → 2021→2022 退化 +0.0011/+0.0012 K（报告"+0.001 K" ✓）。
- 2022 **全年四相位（1460）**只有 Arches 线（`results_2022_fullyear.json`：背景 0.444437，da_09 0.437310/0.437355，da_11 0.431836/0.431277）；AIFS 线无全年数字。
- **跨年验证支持的是最终分析精度**（DA vs 背景 +14.5%），**观测边际（NC − DA）在 2022 无匹配 NC，未验证**。

---

## 4. 分阶段真实状态（2026-12-02 服务器核验）

| 核查项 | 真实状态 | 证据路径 |
|---|---|---|
| **"2021 全年数据抽取暂停于 58%"** | **已完成**。58% = `prepare_inputs_2021.log` 的进度标记 "day 210/365"（57.5%）；抽取的是 **2021 年 ARCO 0.25° → 90 通道输入分片**（`prepare_aifs_inputs.py`，每日 4 片），分母 365 天（≈1460 时次 + 头）；它是 P2 全年背景评估和 P3 val-2021 背景的**必要输入**。日志已到 "day 360/365 … DONE …/aifs_inputs/2021"，mtime 2026-11-15 19:56。更早的"day ~130/365 提前终止"（11-12 STOP 决定）已被判决反转取代 | `experiments/aifs-background/prepare_inputs_2021.log`；`P0_NOTES.md` §P2 中期、§判决反转 |
| **P2 背景比较** | **已修正并完成**。权威口径：`eval_p2_paired82.py` **1458 个共同有效时次**（2021-01-01T06 ～ 2021-12-31T18 中 AIFS 与 Arches 共有时次；运行时 AIFS 侧 1459 文件含 2022-01-01T00 头、缺 2021-01-01T00 头），**82 通道**配对，两侧同规约 Σcosφ·M：T2M **0.42977 vs 0.44139**（ratio 0.974），**81/82 通道 AIFS 胜**。中间值 0.3513（分母伪影，撤回）、0.4333 vs 0.4462（902 时次，11-15 中期）均被取代 | `experiments/aifs-background/p2_paired82/{report.md,results.json}`（脚本生成，留原位）；`p2_final.log`（2026-11-15 21:44–21:54）；git `98c4633` |
| **P3 匹配训练** | **完成，4 个 formal 臂**。DA 与 NC **各两个正式种子**（42/43）。各臂配置 = da_09 配方 + AIFS 背景（§1.3）；背景版本 = 组装 manifest 5844（sha `ac9738c3…`）；checkpoint = `outputs/single_da_12_aifs_background/seed{42,43}/{da,neural_correction}/formal/best.pt`；结果目录同上 `formal/result.json`。trial 4 臂 × 256 步先过（`trial_driver.status` 全 rc=0），formal 2026-11-17 10:47 启动、**20:26:45 ALL FORMAL ARMS DONE fail=0** | `outputs/single_da_12_aifs_background/{trial,formal}_driver.status`、`preparation.json`、`backgrounds/manifest.json`；`experiments/aifs-background/run_p3_{trial,formal}.sh` |
| **2021 全年评估** | 背景 / NC / DA 三臂均有逐时次结果（验证循环写 `validation.jsonl`）。**唯一有效时次 1460**（`validation_indices` 0–1459），覆盖 2021-01-01T00 ～ 2021-12-31T18，**无缺失、无重复**（manifest 5844 条 6h 等距、0 重复）；单位 K；聚合 = 每种子池化后两种子算术平均。**分母：P2 = 1458，P3 = 1460**，背景 T2M 分别 0.42977 / 0.429807（差 4e-5） | `outputs/single_da_12_aifs_background/seed*/…/formal/{result.json,validation.jsonl}`；`backgrounds/manifest.json` |
| **2022 跨年评估** | 抽样 o0/365（§3.4）。**背景 ✅、DA s42/s43 ✅、NC ❌**；AIFS 2022 背景 1461 个已生成 | `outputs/step6_independent_2022_da12/`；`experiments/aifs-background/data/bg_aifs_2022/`、`bg_gen_2022.log` |
| **后续预报 / 循环** | **未做**。仓库中无任何脚本把 AIFS 版 DA/NC 分析场写回 AIFS 再预报（`grep -ri aifs scripts/` 仅命中组装/评估脚本）；所有 `run_cycling_*` / `run_full_update_*` 绑定 ArchesWeather-250k 冻结件与 da_04/05/08 权重，属**另一代模型**的循环结果，不能归到 AIFS 线。AIFS × da_11 交叉、背景×噪声曲面均为"待立项" | `scripts/run_cycling_15days.py` 第 25–39 行；`scripts/run_full_update_large_cycling.py` 第 31 行；`docs/EXPERIMENT_REGISTRY.md` 待办 |

---

## 5. 实验支持的结论

1. **背景替换有效且跨年稳定**：匹配训练下，AIFS-1.1 背景使 DA 的 2021 全球 T2M 分析 RMSE 相对 da_09 下降 13.6%，2022（00Z 相位）下降 15.9%（相对 da_09 同口径）；2021→2022 退化仅 ~0.001 K。
2. **收益主体是"背景→分析"的可学习映射，不是观测**：NC 臂无观测也拿到 +12.1%（占 DA 总改善 96.7%）。
3. **观测边际被挤压**：NC − DA 从 0.00365 K（da_09）减到 0.00176 K（da_12），方向与"背景越强、表面观测边际越小"一致；量级小于 0.004 K（按 DA−NC 解读）。
4. **本表衡量的范围**：单周期、全球、T2M、对 ERA5 参考场的分析误差；多变量结论见原报告 §3（score 0.814 vs 0.989）。

## 6. 仍需验证的问题

1. **2022 的观测边际**：需要给 da_12 两个 NC checkpoint 跑 `eval_independent_2022_da12.py`（需加 NC 组），否则"挤压"只有 2021 一年证据。
   > **2026-12-02 指引**：已完成，见 [`2026-12-02_single_da_12_NC匹配与跨年观测增益_结果报告.md`](2026-12-02_single_da_12_NC匹配与跨年观测增益_结果报告.md)——2022/2021 每日 00Z 的 Δ = RMSE(NC) − RMSE(DA) 为 0.00234 / 0.00242 K，区间在零上。
2. **2022 全年四相位**：AIFS 线只有 00Z 相位，不能与 Arches 线全年数字直接比较。
3. **0.004 K 判据的口径**：协议字面 vs 报告实际套用的差值不同（§3.3），收官叙事应注明（原报告 §3.3 处已加指引）。
4. **预报收益**：需从匹配的分析场重新起报（AIFS 单次起报 → 对比 DA/NC/背景初值的 6h+ 预报）；目前零证据，不能引用 Arches 循环结果代替。
5. **AIFS × da_11 结构交叉**：更强背景 + 近场结构桥接，是 P3 结果指向的新假设，未立项。
6. **best_step 停在末步**：四臂皆是，与 da_09 相同；预算充分性在 AIFS 背景下未单独检查（da_10 式延长未对 da_12 做）。
7. **AIFS 推理非逐位可复现**（~1e-4 级漂移，契约披露）：对 0.0018 K 量级的差值，该漂移可忽略但应知晓。

## 7. 历史记录与当前证据的差异（并列）

| 来源 | 记载 | 当前证据 | 判读 |
|---|---|---|---|
| 根 README（2026-11-13 快照） | P2 "配对口径 T2M 0.433 vs 0.446（−2.9%），全年终章待出" | 1458 配对 0.4298 vs 0.4414（−2.6%），2026-11-15 21:54 完成 | 过时；已更新 README |
| 根 README | "P3 已解锁待启动" | 4 臂 formal 2026-11-17 20:26 完成 | 过时；已更新 |
| 根 README | "2021 全年数据抽取暂停于 58%" | 抽取 DONE（11-15 19:56 前） | 过时；已更新 |
| 根 README | "Round 1 … k≈0.95 闭合" | 注册表与 Round1 报告 2026-11-15 已更正为 k≈0.78–0.83 | 过时；README 该行已加更正注记（2026-12-02） |
| 最终报告 §3.1 | "val 2021，1460 周期" | 四臂 `cycles: 1460` ✓ | 一致 |
| 最终报告 §2 | "P2 1458 配对" | `p2_paired82/report.md` n=1458 ✓；与 P3 的 1460 是**不同集合**（§4） | 一致，分母须分别报告 |
| 最终报告 §5 披露 3 | formal 0.3759 与 step6 0.3479 "不同规约" | 两处 T2M 都是 cos-lat 池化 RMSE；差异来自**周期子集**（1460 全相位 vs 365 仅 00Z，00Z 偏易 ~0.02 K） | 措辞不准确，数字无误；原报告 §5 处已加复核指引（2026-12-02） |
| 最终报告 §3.2 | "vs da_09 2022 档案 0.4152" | = `step6_independent_2022/results_2022_o0.json` da09_s42 | 一致，抽样匹配 |
| 最终报告 §3.3 / 契约 | "DA−NC 0.0018 K < 0.004 K 预注册" | 协议字面为"整体收益 vs 背景" | 口径偏差（§3.3）；原报告 §3.3 处已加复核指引（2026-12-02） |
| 注册表阶段 5 条 4 | "902 共同时次 0.4333 vs 0.4462" | 被 1458 配对终章取代 | 中间值，原文保留 |
| TRADITIONAL_DA_V1_SUMMARY §3.2 | da_11 标为"11 token 深度"、da_09 标为"9 通道消融" | da_11 = 多尺度邻居调度结构实验；da_09 = full82 误差配权 | 臂说明笔误，数字无误；原文保留，§3.2 处已加复核指引（2026-12-02） |
| IMPLEMENTATION_STATUS | "预报模型升级（AIFS）⬜ 调研完成待实施"、"k≈0.95" | AIFS 线 P0–P4 完成；k 已更正 | 过时；AIFS 行、日志指引、k≈0.95 / 94.8% 均已按真实结果更正（2026-12-02） |

## 8. 关键证据路径（仓库根相对）

- 原最终报告：`docs/experiment_logs/2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md`
- 冻结协议 / 契约：`docs/P3_PROTOCOL_FREEZE.md`、`configs/forecast/aifs_single_1_1_6h_contract.json`
- 工程全记录：`experiments/aifs-background/P0_NOTES.md`；P2：`experiments/aifs-background/p2_paired82/`、`p2_final.log`
- 数据抽取：`experiments/aifs-background/prepare_inputs_2021.log`（58% 来源）
- 训练产物：`outputs/single_da_12_aifs_background/seed{42,43}/{da,neural_correction}/formal/{config.json,result.json,validation.jsonl,best.pt}`；`{trial,formal}_driver.status`；`preparation.json`；`backgrounds/manifest.json`
- 代码：`scripts/run_single_da_12.py`、`scripts/train_error_balanced.py`、`scripts/error_balanced.py`、`experiments/aifs-background/run_aifs_background.py`、`experiments/aifs-background/eval_p2_paired82.py`、`scripts/eval_independent_2022_da12.py`、`src/offgrid_da/data/metar_multivar.py`、`src/offgrid_da/data/qc.py`
- 对照臂数字：`outputs/single_da_09_full82_loss_balanced/seed*/{da,neural_correction}/formal/result.json`；`outputs/single_da_11_multiscale/seed*/da/formal/result.json`；`outputs/traditional_da_v1/final/2021/comparison.json`
- 2022：`outputs/step6_independent_2022_da12/results_{2021,2022}_o0.json`、`run202{1,2}.log`；`outputs/step6_anchor_recheck_da12_line/`；`outputs/step6_independent_2022/results_2022_{o0,fullyear}.json`
- git：`cbfb75e`（收官报告+契约）、`b089945`（2022 确认）、`98c4633`（P2 终章）、`833d714`/`9f7b266`/`4b776af`/`54984b6`（P3 工程修复）
