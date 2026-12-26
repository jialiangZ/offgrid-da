# research_v2_r1b_fix · 运行记录（rev6：零 GPU 的最终统计裁决收尾）

| 项 | 值 |
|---|---|
| 实验 ID | `research_v2_r1b_fix`（`resume_06`；运行 ID `20261225T072101Z`；原 R1b 根只读） |
| 授权 | 用户 **2026-12-26 09:21 HKT** 批准 rev6：[REV6 计划](../RESEARCH_V2_R1BFix_REV6_DECISION_CLOSEOUT_PLAN.md) @ `d7b072f6d966c0b2980d91c2e83e290616a2ba6d`（内容 sha `cfb37ed4…`；索引 `4a58306`）；仅完成最终统计裁决；前序科学 / 数据 / 预算 / 终止条件不变 |
| 基线 / 同步 | 唯一恢复基线 `main@2ed18f09`（resume_03 停止：`F2_REAL_S42_FIX_DONE + BLOCKED_F3`）；同步 `2ed18f0 → 4a58306`（快进 2 提交）；执行代码 **`85c3e3dc8e183db823152a47449aac61599628f7`**（= origin/main） |
| 记录日期 / 运行区间 | **2026-12-26 13:1x → 13:19 CST**（门禁 13:15–13:17；授权 13:17:52；裁决 13:18:29 → 13:18:55） |
| 状态 | **`R1BFIX_PASS_S42`**（预注册 `decide` 产出；见 [最终裁决报告](2026-12-26_research_v2_r1b_fix_rev6_最终裁决报告.md)） |
| 预算 | **新增 GPU 0 s**；累计 15,200.7 s（4.2224 h ≤ 6 h）；cap / accounting_since / 账本前缀 / 已花秒逐字继承，不重置 |

## 1. 修复（工程修正 #5，提交 `035825c` → `85c3e3d`）

`scripts/research_v2_r1b_fix_score.py::decide()` L272：`np.asarray(fin["strata_sse"][sk][k])[MT.IDX["2t"]]`（`MT.IDX["2t"] == 2` 已断言）替代 `[:, 2].sum()`；`float(np.sqrt(... / fin["strata_den"][sk]))` 原样。验证（纯 CPU 统计逻辑，非预检阶段）：对已保存 `final_s42.json` 4 分层 × 6 臂核验形状 (82,) 与正分母；从 `final_s42.jsonl` 逐周期同组第 2 通道 SSE 池化独立复算 → 与累计值**完全一致**（`max_abs_sse_diff 0.0`，`max_rel_rmse_diff 0.0`）。契约测试 `test_strata_t2m_rmse_pools_channel_2_and_the_two_d_index_is_a_counter_example`（`[:, 2]` 反例、篡改累加、(cycles, 82) 形状、非正分母）。

## 2. rev6 授权接线（仅裁决；`common.py` RESUME6 / `resume6_checks` / `ready_binding_rev6` / `refuse_decision_scope`；`resume.py authorize --resume-06`）

- 恢复条件：状态 `F2_REAL_S42_FIX_DONE`、唯一 block `BLOCKED_F3` 且文本含 `line 272` 与 `IndexError`；rev5 formal（rev 5）在位。
- 事实核验（只读既有制品的元数据 / 聚合，不开原始数值、不重哈希 ERA5）：F1 ready ok（18/18）；F2 43,840 步 + 终检 + pair ✓；F3 final 1,460 周期、非 stand-in / smoke / limit、选模逐位复现、META best SHA == 计划 ✓；留出真站 1,084 / 1,137（T2M 1,083）、无时间错配 / 交集 / 角色错 ✓；日历 1,460 唯一 ID == 旧 META 选模 ID == F2 选模 ID；逐周期分母 == DEN_UNIT、总分母 == 1,460 × DEN_UNIT ✓；MANIFEST 锚（`best.pt 37be17c8…`、`final_s42.jsonl 3e748c28…`）✓；封存链（SEALED → successor，无 OPEN）、A0、旧 META、旧 R1b 根 ✓；rev5 绑定的全部历史证据未变 ✓。
- 代码差分证明（`code_diff_proof`）：自 rev5 执行提交 `1fe549a`，obs / base / data / binding / fixref / model / train / metrics / stats / research_v2 common / operator / metar_view / launch_guarded / consistency_check / guard **字节一致**；`score.py` 的全部 hunk 位于 `decide()` / `f3_precheck()` / `main()` 内，且恰删 1 行错索引、增 1 行修索引；`train.py` / `audit.py` 仅增 decision-only 拒绝行。
- 归档（只读，SHA 绑定）：`resume_06/{authorization_resume_03_rev5_formal.json, ready_rev5_original.json, BLOCKED_F3.archived, rev5_evidence.json}`；rev6 `historical_evidence.files` = rev5 全部 + F1 ready + F2 全部记录 + F3 全部输出 + resume_03 记录 + 日志；`ledger_n_events` 前缀增长到含 resume_03 停止与 rev6 事件（从不收缩）。
- 账本：`spent_seconds_at_rev6 = {F1 991.7, F2 12074.4, F3 222.5, total 15200.7}`，`gpu_seconds_added_by_rev6 = 0`，`resume6_no_gpu_seconds_added` 在每次入口重验（账本总量必须仍等于该值）。
- 正式门禁：`consistency_check.py --diff 2ed18f0` → PASS `20261226T051735Z_85c3e3d`（sha `828ae784facc23e7f44b792d989d503bc27056c9b2d39ccde7311e9021e8cac5`；8 文件 / 4 领域 / 62 测试 0/0/0）；`gpu_code_touched` 为真（接线文件在 GPU 执行 glob 内）而**故意不绑定 GPU 证据** → `launch_guarded --gpu` 拒绝、`--require-record --for-gpu-run` FAIL（预期）；`--require-record`（CPU）PASS。
- fail-closed 实测：`score.py final` / `train.py run` / `audit.py close` 在 rev6 下各 `PermissionError`（账本记 0 GPU·s 事件）；`decide` 为正式 CPU 入口（授权 formal + `enforce_formal_launch` + 账本 `F3-decide-start` 记录输入 SHA）。
- 首次 `code_diff_proof` 自检发现显示截断与末段跨度误判（授权前），修正后重新提交 `85c3e3d` 并重跑门禁（首条 PASS `…035825c…` 作废，日志保留 `consistency_gate_rev6_attempt1_superseded_035825c.log`）。

## 3. 裁决执行

`tmux r1bfix_r6_decide`：`launch_guarded.py --id research_v2_r1b_fix_rev6_decide -- .venv/bin/python scripts/research_v2_r1b_fix_score.py decide`（`CUDA_VISIBLE_DEVICES=""`，无 `--gpu`，外层 timeout 3600 s）；13:18:29 → 13:18:55，EXIT=0；输入 SHA（final_s42.json / .jsonl、heldout 三件、F2 result / validation / epochs、F1 ready）记入账本。产出 `f3/{decision.json (sha a4384097…), bootstrap_summary.json, strata.csv, metrics_by_channel.csv, neighbourhood.csv, heldout_metrics.csv, quickcheck_manifest.json}`；状态 → `R1BFIX_PASS_S42`；无 block。

## 4. 资源与边界

GPU·s：新增 **0**；累计 **15,200.7 s = 4.2224 h**（F0 1,061.3 ｜ F1 1,842.5 ｜ F2 12,074.4 ｜ F3 222.5）；无 GPU 占用；无 tmux 遗留。rev6 全程 CPU 后处理（无模型前向、无原始天气 / 观测数值）；2008–2017 / 2022 / 2023 读取 0；2024+ 不访问；seed 43 / R2 / AIFS / 解封未启动。权重 / 评分原件 / 封存链 / A0 / 旧 META / 旧根不变（`completion_checks_at_decision.json`）。

## 5. 交接

`research_v2_r1b_fix` ｜ **`R1BFIX_PASS_S42`**（单种子开发快验裁决）｜ 服务器 agent → **研究端**（决定是否补 seed 43）｜ branch `main`，code `85c3e3dc`（一致性记录 `828ae784…`），交付见本记录所属提交 ｜ 证据：HDD `…/20261225T072101Z/{f3, resume_06, logs/resume_06, ledger}`；小表 [`research_v2_r1b_fix_tables/rev6/`](research_v2_r1b_fix_tables/rev6/) ｜ 已核实：§1–§4 ｜ 执行端 **STOP**。
