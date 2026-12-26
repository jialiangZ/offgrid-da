# research_v2_r1b_fix ｜ rev6 最终统计裁决报告（单种子 s42 开发快验）

> 实验 ID `research_v2_r1b_fix` ｜ 报告日期 **2026-12-26**（rev6 13:17 → 13:19 CST）｜ 计划 [`docs/RESEARCH_V2_R1BFix_REV6_DECISION_CLOSEOUT_PLAN.md`](../RESEARCH_V2_R1BFix_REV6_DECISION_CLOSEOUT_PLAN.md) @ `d7b072f`（用户 09:21 HKT 批准）｜ 运行 ID `20261225T072101Z` ｜ 运行记录 [`2026-12-26_research_v2_r1b_fix_rev6_运行记录.md`](2026-12-26_research_v2_r1b_fix_rev6_运行记录.md) ｜ 执行代码 `85c3e3dc`（一致性记录 `828ae784…`）｜ 前序事实：[resume_03 快验报告（阻断）](2026-12-26_research_v2_r1b_fix_快验报告_resume_03.md)（正文不改）、[运行记录 resume_03](2026-12-26_research_v2_r1b_fix_运行记录_resume_03.md) ｜ 小表 `research_v2_r1b_fix_tables/rev6/`（`MANIFEST.json` 列 HDD 原件 SHA）

## 0. 裁决

**`R1BFIX_PASS_S42`**（原协议 §5.1，预注册入口 `scripts/research_v2_r1b_fix_score.py decide` 于 2026-12-26 13:18:55 CST 产出 `f3/decision.json`，sha `a4384097…`）。工程 / 数据 / 预算门全部通过；主检验：**REAL（单位修正新息）vs META +0.2096%，7 日循环块 bootstrap 95% CI [0.2030, 0.2164]**（Bonferroni 97.5% [0.2022, 0.2174]；Holm p = 0；5000 次重采样 0 次 ≤ 0）；**REAL vs NC +0.3769%，CI [0.3688, 0.3852]**；留出真站 T2M 双口径均不劣于 NC 且无反向证据；保护项 / 稳定性 / 组层风险全部通过。

**性质**：单种子（42）开发快验，2021 为开发验证年；**不是**独立确认，不是双种子候选，不自动启动 seed 43 / R2 / 解封（计划 §5）。本轮 **新增 GPU 0 s**（累计 15,200.7 s = 4.2224 h ≤ 6 h），不重训、不重评分。

## 1. 本轮做了什么（零 GPU）

| 项 | 内容 | 证据 |
|---|---|---|
| 同步 | `2ed18f0 → 4a58306`（快进 2 提交：rev6 计划 + 索引） | — |
| 唯一修复（工程修正 #5） | `score.py::decide()` L272：分层 T2M RMSE 读池化后的 **(82,)** 分层 SSE 的第 `MT.IDX["2t"]`(= 2) 通道，原 `[:, 2]` 把它当 (cycles, 82) 索引（resume_03 停止原因）；分母 / 开方 / 单位不变。对已保存评分独立复算：4 分层 × 6 臂，累计 SSE 与逐周期第 2 通道池化**完全一致（最大差 0.0）**，两条路径 RMSE 相同；反例（`[:, 2]` → IndexError；篡改累加；(cycles, 82) 形状；非正分母）进入设备无关契约测试 | `engineering_fix_5.json`、`tests/test_research_v2_r1b_fix.py` |
| rev6 授权（仅裁决） | 只能从 `F2_REAL_S42_FIX_DONE + BLOCKED_F3`（文本含 L272 IndexError）恢复；核验 F1 ready ✓、F2 43,840 + pair ✓、F3 final 完整（1,460 × 6、非 smoke / stand-in、选模逐位复现）✓、MANIFEST 锚（`best.pt 37be17c8…`、`final_s42.jsonl 3e748c28…`）✓、日历 1,460 唯一 ID（== 旧 META 选模 ID == F2 选模 ID）、逐周期同分母、留出真站 1,084 / 1,137（T2M 1,083）✓、封存链 / A0 / 旧 META / 旧根 ✓、**代码差分证明**（训练 / GPU final 计算路径自 `1fe549a` 字节一致；score.py 仅 decide / precheck / main 内的授权改动；train / audit 仅 decision-only 拒绝行）✓；rev5 授权、原 F1 证书、`BLOCKED_F3`、全部 F2 / F3 原件只读归档（SHA 绑定）；**cap / 首次 accounting_since / 账本前缀 / 已花秒逐字继承，不重签**（`gpu_seconds_added_by_rev6 = 0`，之后每次入口重验）；新 PASS 绑定 | `resume_authorization_rev6_decision_only.json`、`resume_authorization_checks.json`、`rev5_evidence.json`、`BLOCKED_F3.archived` |
| F1 证书的继承绑定 | `decide()` 不再把 rev5 证书与 rev6 文件硬比：`ready_binding_rev6` 验证**原 ready → 归档 rev5 授权 SHA + 证据 SHA**，再验证 **rev6 → 同一证据 + 本授权**；结果写入 `decision.json.rev6_decision_closeout`（继承 / 重绑定，非重跑） | `decision.json` |
| 正式门禁 | `consistency_check.py --diff 2ed18f0` → **PASS** `20261226T051735Z_85c3e3d` sha `828ae784facc23e7f44b792d989d503bc27056c9b2d39ccde7311e9021e8cac5`（8 文件 / 4 领域 / 62 测试 0/0/0）；`--require-record` ✓；**故意不绑定 GPU 证据** → `launch_guarded --gpu` 在 rev6 下拒绝（`--for-gpu-run` FAIL 为预期）；`final` / train / F1 相位 / close 入口均 fail-closed（实测 PermissionError） | `consistency_gate_rev6.log`、`completion_checks_at_decision.json` |
| 裁决执行 | `launch_guarded.py --id research_v2_r1b_fix_rev6_decide -- python scripts/research_v2_r1b_fix_score.py decide`（CUDA 隐藏、无 `--gpu`，tmux + 外层 timeout，13:18:29 → 13:18:55，EXIT=0）；输入 SHA 记入账本 `F3-decide-start` | `logs/f3_decide.log` |

## 2. 裁决依据（原协议 §5.1，同分母 Σcosφ·n_lon·n_cycles，池化后开方）

### 2.1 综合分 J（越低越好）与相对收益

| 臂 | J (2021, 1,460 周期) | gain vs NC = 100·(J_NC − J_arm)/J_NC |
|---|---:|---:|
| BG（AIFS +6h） | 1.004816 | −8.98%（即 NC vs BG +8.98%） |
| NC（冻结 A0 s42） | 0.914629 | — |
| META（旧 s42 EMA best，只读复用） | 0.913096 | +0.1676% |
| **REAL_fix（新训 s42 EMA best = final, step 43,840）** | **0.911182** | **+0.3769%** |

REAL vs META **+0.2096%**（RAW +0.2094%）；REAL_fix vs 旧 buggy REAL +0.2141%（仅作废对照，不计入裁决）。

### 2.2 主检验：7 日循环块 paired bootstrap（5,000 @ RNG 20261223）

| 比较 | 点估计 | 均值 | 95% CI | Bonferroni 97.5% CI | frac ≤ 0 | Holm p | 3 日 CI | 14 日 CI |
|---|---:|---:|---|---|---:|---:|---|---|
| **REAL vs META** | +0.2096% | +0.2096% | **[0.2030, 0.2164]** | [0.2022, 0.2174] | 0/5000 | 0 | [0.2039, 0.2155] | [0.2020, 0.2176] |
| **REAL vs NC** | +0.3769% | +0.3769% | **[0.3688, 0.3852]** | [0.3677, 0.3865] | 0/5000 | 0 | [0.3696, 0.3845] | [0.3684, 0.3856] |
| META vs NC（参考） | +0.1676% | +0.1677% | [0.1619, 0.1733] | — | 0/5000 | — | — | — |

门槛：REAL vs META ≥ 0.01% 且 CI 下界 > 0 ✓；REAL vs NC > 0 且 CI 下界 > 0 ✓；无「明确反向」✓。

### 2.3 留出真站 METAR（冻结 gid；1,084 站，T2M 1,083；report-equal 与 station-equal 同记录集）

| 变量 / 口径 | n | NC | META | **REAL_fix** | REAL vs NC（% / 95% CI） | REAL vs META（% / 95% CI） |
|---|---:|---:|---:|---:|---|---|
| T2M report-equal (K) | 1,323,833 | 2.27844 | 2.28032 | **2.25501** | **+1.028 [0.981, 1.077]** | **+1.110 [1.063, 1.157]** |
| T2M station-equal (K) | 1,083 站 | 2.30537 | 2.30738 | **2.28339** | +0.953 | +1.039 |
| MSLP report-equal (Pa) | 506,834 | 153.269 | 153.204 | **153.131** | +0.095 [0.053, 0.149] | +0.049 [0.034, 0.068] |
| U10 report-equal (m/s) | 1,155,777 | 2.0163 | 2.0161 | 2.0162 | +0.002 [−0.006, 0.011] | −0.005 [−0.008, −0.002] |
| V10 report-equal (m/s) | 1,155,777 | 2.2743 | 2.2739 | 2.2741 | +0.012 [0.009, 0.015] | −0.008 [−0.009, −0.007] |

T2M 双口径不劣于 NC ✓、无反向证据 ✓（CI 下界 > 0）；vs META 亦无反向 ✓。注意 META 在留出 T2M 上略逊于 NC（−0.08% [−0.094, −0.070]），REAL 优于二者。旧「5,150 站」与旧 buggy REAL 不作对照。

### 2.4 保护项（REAL vs NC；阈值原样）

- 地表退化（上限 0.5%）：T2M **−3.20%**、U10 −0.15%、V10 −0.07%、MSLP **−0.20%** → ✓（全部为改善）。
- 海洋 06/18Z U10 / V10（上限 1.0%）：+0.10% / −0.05% → ✓。
- 10 组（4 地表 + 6 层变量）退化 > 1% 复核：**无**；相邻 3 层 > 1%：**无**；82 通道最差 +0.02%（q_50），最好 T2M −3.20%、z_250 −0.68%。
- `hard_ok` ✓；`review_flags` 空。

### 2.5 稳定性

best = final（step 43,840）；last vs best **0.000%**（阈值 0.3%）；末轮改善 0.003%（< 0.1%，不再改善）；RAW vs EMA +0.0015%；`stability_ok` ✓；11 次验证单调改善。训练 loss 0.8298 → 0.8243（旧 META 0.8298 → 0.8282：修正后的物理新息使训练 loss 自第 1 epoch 起更低——诊断，不作结论）。

### 2.6 分层与机制（诊断，不改裁决）

| 分层 | 周期 | REAL vs META | REAL vs NC |
|---|---:|---:|---:|
| 陆地 | — | **+0.629%** | +0.861% |
| 海洋 | — | −0.015% | +0.117% |
| 高 / 低地形 | — | +0.215% / +0.209% | +0.369% / +0.377% |
| DJF / JJA / MAM / SON | 360 / 368 / 368 / 364 | +0.215 / +0.200 / +0.227 / +0.197% | +0.37 / +0.37 / +0.40 / +0.37% |
| 00 / 06 / 12 / 18Z | 365 ×4 | +0.125 / +0.220 / +0.199 / +0.387% | +0.34 / +0.31 / +0.42 / +0.44% |
| METAR 覆盖四分位 q1–q4 | 225 / 192 / 477 / 566 | +0.23 / +0.21 / +0.20 / +0.21% | ≈ +0.37–0.38% |
| ACARS ok / 缺档 / 部分 | 1424 / 28 / 8 | +0.21 / +0.19 / +0.11% | +0.38 / +0.36 / +0.32% |

邻域（T2M RMSE，NC → REAL）：有 METAR 邻居的格点 0.4404 → **0.4246**（META 0.4368），无邻居 0.2176 → 0.2166；有飞机 0.4228 → 0.4059（META 0.4194）；有漂流浮标 0.3089 → 0.2990——收益集中在有观测的格点，且大于 META。机制：REAL 与 META 增量的 cos 相似度中位 0.933；REAL 的 T2M 增量 RMS ≈ 2.08 × META（0.0930 vs 0.0446 K），MSLP ≈ 0.98 ×。

## 3. 偏离与说明

| # | 内容 | 处置 |
|---|---|---|
| 1 | resume_03 遗留 `BLOCKED_F3`（L272）→ 归档 `resume_06/BLOCKED_F3.archived`；rev5 授权与原 F1 证书只读副本 | rev6 授权 |
| 2 | 首次 `code_diff_proof` 的显示截断 / 末段跨度误判（在授权前自检发现，未影响任何数据）→ 修正后重新提交并重跑门禁（第一条 PASS `…035825c…` 作废，保留日志） | 记录 |
| 3 | fail-closed 自检：`final` / `run` / `close` 在 rev6 下各触发一次 PermissionError 并记 `F1-close 0.0` 等 0 GPU·s 账本事件 | 预期 |
| 4 | `result.json.gpu_hours_total` 为 Trainer 内部双重计数（resume_03 已述）；账本为权威 | 不改 |

## 4. 资源与边界

GPU·s（账本）：**本轮新增 0**；累计 F0 1,061.3 ｜ F1 1,842.5 ｜ F2 12,074.4 ｜ F3 222.5 ｜ **15,200.7 s = 4.2224 h ≤ 6 h**；各 cap 内。rev6 为纯 CPU 后处理（CUDA 隐藏；无模型前向、无原始天气 / 观测数值加载）；2008–2017 / 2022 / 2023 读取 0；2023 封存链完好（SEALED → successor，无 OPEN）；A0 / 旧 META / 旧 R1b 根 / NC 统计不变；权重与评分原件 SHA 不变（`best.pt 37be17c8…`、`final_s42.jsonl 3e748c28…`）。状态 `R1BFIX_PASS_S42`，无 block；无 tmux；GPU 2/3 空闲。

## 5. 交付与 STOP

产出：`f3/{decision.json, bootstrap_summary.json, strata.csv, metrics_by_channel.csv, neighbourhood.csv, heldout_metrics.csv, quickcheck_manifest.json}`（HDD 原件；小表 `research_v2_r1b_fix_tables/rev6/` 含副本与 `MANIFEST.json`）。`quickcheck_manifest.json`：单种子开发快验权重（REAL_s42_fix best `37be17c8…` @ 43,840；配对 META 复用 `d10edc7b…`；base A0 `8bfdb03a…`），**不是双种子候选，不冻结后继**。

**交研究端**：是否补 seed 43 由研究端决定（原判据：仅单种子开发快验）。执行端 **STOP**：不启动 seed 43 / R2 / 预报 / 解封，不再修正、不续跑。

**解释限制**：单种子、开发年（2021）验证；gain 量级小（0.2–0.4%）但区间紧且对 3 / 7 / 14 日块与 Bonferroni 稳健；留出风速近中性；海洋分层 REAL ≈ META。本裁决只说明「单位修正后的 REAL 新息在 2021 开发验证上稳定优于其 META 对照与 NC」，不构成业务可用性或独立确认的声明。
