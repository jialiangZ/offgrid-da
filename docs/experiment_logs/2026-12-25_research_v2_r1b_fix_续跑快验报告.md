# research_v2_r1b_fix ｜ 续跑快验报告（resume_01：F1 门禁补齐 → REAL s42 → 2021 裁决）
> **最终续跑指向（2026-12-25 23:54 → 12-26 00:33，resume_02）**：最后一次授权续跑——META 全量复用与留出身份审计在 1,460 周期上通过、统计逐位、CUDA 挂起解决；资源基准因验收脚本缺陷未完成（第 4 次修正未授权）→ `F1_BLOCKED (BLOCKED_F1)`，REAL s42 仍未重训。见 [最终续跑快验报告](2026-12-26_research_v2_r1b_fix_最终续跑快验报告_resume_02.md)。本报告正文不改。


> 实验 ID `research_v2_r1b_fix` ｜ 报告日期 **2026-12-25**（续跑 21:46 → 22:11 CST）｜ 续跑协议 [`docs/RESEARCH_V2_R1BFix_RESUME_PLAN.md`](../RESEARCH_V2_R1BFix_RESUME_PLAN.md) @ `a752e968…`（交付 `e9c710e1…`）；原计划 @ `d91a6e2…` ｜ 运行 ID `20261225T072101Z` ｜ 续跑运行记录 [`2026-12-25_research_v2_r1b_fix_续跑运行记录.md`](2026-12-25_research_v2_r1b_fix_续跑运行记录.md)；原停止记录 [快验报告](2026-12-25_research_v2_r1b_fix_新息修复快验报告.md) / [运行记录](2026-12-25_research_v2_r1b_fix_运行记录.md) 保留 ｜ 小表 `research_v2_r1b_fix_tables/resume_01/`

## 0. 裁决

**`R1BFIX_BLOCKED`（续跑；`BLOCKED_RESOURCE`，F1）**。按续跑协议完成 M0（核验、接线、CPU 验收、一致性门禁 PASS、受权状态迁移 `F1_BLOCKED → F1_RESUMED`）后，M1 的 GPU 冒烟三次尝试用去新增 F1 额度 378.3 s（剩 341.7 s < 所需 ≈500 s），正式门前纯工程修正额度（2 次）用尽，第三次尝试的 CUDA 挂起未诊断 → 22:11 按协议停止。**F1 剩余三项（META 全量 1,460 重放复用、留出身份全量审计、资源基准）仍未完成；F2 REAL s42 修复版未重训、F3 未启动；H1 修复版归因问题仍开放。** 原 R1b `R1B_INCONCLUSIVE` 与原停止记录保留。

## 1. 本轮确立的证据（工程 / 等价性，非科学归因）

| 项 | 结果 | 证据 |
|---|---|---|
| **F1「独立统计」残差的根因** | 16:00 / 16:06 两次 drifter/MSLP 新息均值 1.0e-5 Pa 残差**不是 CUDA FMA**，而是 `_hxc_phys` 的 `.float()` 输出转换（模型自身 float32 数值）对 h_phys 的舍入（1e5 Pa 上 ≤0.004 Pa，系统性足以移动 288 周期均值）；去掉转换后 torch `Points` 算子与 V1 numpy `state_equiv` **逐位相同**（索引 / 权重 / 有效位 / 值，三源逐变量，含 ACARS log-p 与 1050 hPa 钳制） | 预检 `stats_cpu_paths`（逐位）；CPU 冒烟 stats ×3（B1 == 算子逐位）；GPU 冒烟尝试 1 stats ×3 逐位 |
| META 复用（GPU，冒烟 3 周期） | 钉住原版 vs 修复版：前向 / h_norm 特征 / 梯度 / 3 步 AdamW 轨迹**逐位**；旧 META s42 EMA best 经修复代码的**逐周期 SSE / NC / strata 与旧选模记录逐位相同**（差 0.0）；旧 best.pt / last.pt sha 与旧记录一致 | `resume_01/smoke_attempt1/meta_reuse_smoke.json` |
| F3 评分路径（GPU，冒烟 3 周期，REAL 替身 = 旧 buggy REAL s42 仅诊断） | 四臂 + 留出 + 邻域通跑；META 逐周期逐位复现 | `smoke_attempt1/f3_final_s42_stand_in.json` |
| 留出身份（冒烟周期） | 真站名 + 冻结 gid：3 周期 956 留出名 / 4,114 context 名，均 ⊆ 冻结名册；无时间错配 / 交集 / 角色错 / 别名；gid −1 无；按局部索引累计仅作历史错误复现 | `smoke_attempt1/heldout_identity_audit_smoke.json`；身份累加器反例测试 |
| 授权 / 预算 fail-closed | 独立临时根：正例 + 10 反例全部拒绝；F3 额度不可挪用；边界固定于首次授权（修正 #2） | `resume_01/preflight.json` |
| 科学一致性门禁 | **PASS**（干净工作树 `af8d6fc`，`--diff e9c710e`）：静态 262 等式，43 测试 0/0/0；记录 `outputs/consistency/20261225T140138Z_af8d6fc.json` sha256 `e0192bb9c81e87ee0f631dbedee396b9c9dfc72d34c7a6af5af4e3c8752ad751`，绑定于 `resume_authorization.json` rev 3；**研究端门禁 v3 下复跑**（`8f58ae5`，`--diff e9c710e`，49 变更文件含研究端门禁本身，4 区域，68 测试各执行一次 0/0/0，rc 0）：`outputs/consistency/20261225T142252Z_8f58ae5_PASS.json` sha256 `0db832820df2711ac8bd572a73b0f71ccd4b77917a527543560702e12eeb0fe4`（代码指纹 `074b7c57c11b`；本报告与小表为文档，不改指纹）；数据流追踪 [`consistency_trace.md`](research_v2_r1b_fix_tables/resume_01/consistency_trace.md) | 两份记录均复制于小表 `resume_01/` |

## 2. 失败与偏离（全部列出、逐条计账）

| # | 内容 | GPU·s | 处置 |
|---|---|---:|---|
| 1 | GPU 冒烟尝试 1：bench 8 步 `np.quantile` 空列表（training.jsonl 每 20 步记录）——科学部分均已通过 | 49.3 | 工程修正 #1（计时行回退） |
| 2 | 授权 rev 2 把 49.3 s 重分类为「历史」、新增 F1 重置为 720 s（协议禁止的低估；在任何运行使用 rev 2 之前发现） | 0 | 工程修正 #2（边界固定于首次授权；rev 3） |
| 3 | 冒烟尝试 2（干净工作树）：缺 gitignored 数据符号链接 → `PathError` | 15.0 | 环境补齐，无代码改动 |
| 4 | 冒烟尝试 3：replay 部分在循环前挂起（GPU 0 %；partial 目录未建）；同一代码在同工作树 CPU 完成 replay、在主克隆 GPU 完成（尝试 1）→ CUDA 特有、**未诊断** | 314.0 | 需第 3 次工程修正 / 诊断 → **未授权，停止** |
| — | 研究端在共享克隆中的门禁编辑未提交；原门禁把 GPU 回归测试的跳过判为未验证 | 0 | 以其原样提交（署名研究端）；门禁 tool v2（研究端待复核） |

## 3. 资源

新增 **378.3 GPU·s**（累计 2,290.4 s = 0.636 h ≤ 6 h；F2 17,100 / F3 1,800 s 额度未动）；仅 GPU 3；GPU 0/1 未触碰；GPU 2/3 已释放；无遗留 tmux；2008–2017 / 2022 / 2023 数值读取 0；HDD 新增 < 0.3 GiB；NVMe 0；外部下载 0。

## 4. 交接（下一责任端：研究端）

experiment ID `research_v2_r1b_fix` ｜ phase/status `resume_01 / F1_BLOCKED (BLOCKED_RESOURCE)` ｜ branch `main`，code `af8d6fc`（= origin/main），一致性记录 `e0192bb9…` ｜ 计划 / 记录 / 小表路径见题注 ｜ 已核实：§1 ｜ 未核实：META 全量重放、留出全量审计、资源基准、`obs_stats_replay.json`、F2/F3 全部 ｜ 需裁定：(a) 授权第 3 次纯工程修正（建议：replay loader 改 `spawn`，与统计 / F3 / Trainer loader 一致；加 `faulthandler` 超时转储；先单独运行 replay 的 bitwise 部分定位挂起）或给出诊断；(b) 新增 F1 额度 ≥200 s（剩余 341.7 s 不足以完成 ≈500 s）；(c) 提交共享克隆中的门禁编辑，并把 `research_v2_r1b_fix_{resume,preflight}.py`、`_launch_f2.sh` 映射到 `non_compute`，复核门禁 tool v2；(d) 正式 F2/F3 经 `launch_guarded.py` 启动。**止于 F1；REAL s42 修复版未重训；不进 R2；不解封；等待研究端复核。**

**解释限制**：本轮所有「通过」均为工程 / 等价性证据；原 R1b 的 REAL 结果因单位错配已作废，修复版 REAL 的归因效应待 F2/F3 在另行授权下测定。即使将来 seed42 PASS，也仅为开发集单种子证据。
