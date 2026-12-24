# research_v2_r1b ｜ 真实观测归因报告（R1b：固定 A0 底座上的三源 REAL / META / NC 匹配对照）

> 实验 ID `research_v2_r1b` ｜ 报告日期 **2026-12-25**（运行 2026-12-25 CST 02:15 → 完成）｜ 计划 [`docs/RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md`](../RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md) @ `94ed52b67bdb85b8fefbc8419f8f0ae580491420` ｜ 交付 SHA `a1d839ec43aa885f2e2f286ef7d598ffc8479fe2`（同步起点）｜ 运行 ID `20261225T182136Z` ｜ 运行记录 [`2026-12-25_research_v2_r1b_运行记录.md`](2026-12-25_research_v2_r1b_运行记录.md)

## 0. 裁决

（待填写：`R1B_H1_DEV_PASS` / `R1B_MANUAL_REVIEW` / `R1B_H1_FAIL` / `R1B_INCONCLUSIVE` / `R1B_BLOCKED`。）

## 1. 问题与设计

**H1**：同一冻结 A0（两种子 EMA 底座）、同一观测位置 / 时间 / 有效掩码、同一容量与训练预算下，读真实观测数值的 REAL 优于只读元数据的 META，也优于无观测的 NC。分析增量与背景订正显式分离：x_a = x_c + U(F_{θ0}(x_b, g), O, M)，x_c = x_b + C_{θ0}(x_b, g)，共同 decade normalized 坐标，物理变换仅一次。本轮是**开发性归因证据**（2021 用于选模），不是独立年份确认；不计算预报价值（R2 未授权）。

**对照臂**：BG（只读背景）；NC = 冻结 A0 EMA（s42 `8bfdb03a…` / s43 `5aa38cd5…`，完全冻结、0 新训练）；META = 新 U 分支、所有测量数值字段（y、d、槽历史）在归一化域置零；REAL = 同结构同初值、真实数值。四种训练 = 两个配对重复（2 模式 × 2 seed）；固定 4,384 周期 × 10 epoch = 43,840 步、batch 1；AdamW 3e-4 / wd 0.01 / clip 1.0 / 500 warmup → 余弦 0.05×；EMA 0.999；每 epoch 完整 2021 1,460 验证，只按共同 ERA5 composite 选最小 EMA（平分取早），无早停。唯一训练目标：十年 state scale、cos-lat、冻结 10 组 × 0.1 权重的全 82 通道 normalized MSE。

**观测与数据**（V1.0.1 权威发布件）：METAR H6（context 站 × 变量，6 小时槽；原 20 % 留出 1,137 站与 7 组别名剔除）、ACARS（`c0_track_10min_50hpa_cap24` 抽稀，T/u/v）、Drifter（T/MSLP，风屏蔽）；窗口 t−6h < obs ≤ t、到报 ≤ t+30 min、V1 去重；背景 AIFS-single-1.1 +6h（ckpt `6acedcd2…`，N320 → 0.25° → 7×7 box → 1.5°），V1.0.1 组装清单 5,844 周期；参考 ERA5 1.5°；十年冻结统计 `f5c5902a…` / `78468c70…`；静态 8 字段 `42db6378…`。观测统计固定 2018–2020 各月 5/20 日 × 4 相位 288 周期（sha `b2cb39d8…`），两 seed 各以自身 A0 计算 d = y − H(x_c)（V1 算子、1050 hPa 钳制），float64 按源 × 变量、y 与 d 分开（s42 `f17ca2d6…` / s43 `6e33609d…`）；2021 不拟合任何尺度；留出站不参与训练 / 标准化 / 选模。

**模型**（385,204 参数）：冻结 A0 解码特征上的 2×2 patch query；每源独立编码器与 4 头局部交叉注意力（K 最近邻 1,000 km：METAR 80 / ACARS 48 / Drifter 24，仅由位置决定的索引与 mask，每头可学习 r/1000 km 距离偏置）；三源融合后与冻结特征 concat，零初始化 patch 头按 `OutputHeads` 布局写 82 通道 normalized 观测增量；无邻居 patch 写 0 并逐位返回 NC，全空周期逐位返回 NC。

## 2. 数据门禁与工程验收摘要

（B0 294/294；B1 36/36 + 16 冒烟 + 缺档 + 留出隔离 + 16 分片 + 观测统计；B2 不变量 / 重放 / 恢复 / 回归——详见运行记录 §1–§3，此处一行摘要。）

## 3. 四项训练（B3）

（待填写：逐臂 best/last、RAW/EMA、训练曲线、配对证据、GPU 账本。）

## 4. H1 主比较与保护（B4）

（待填写：J 表、G_{R,M} / G_{R,C} / G_{M,C} / vs BG、bootstrap CI、Holm、Bonferroni、3/14 日敏感性、保护项、分层、增量诊断、留出评分。）

## 5. 解释限制与交接

（待填写。）
