# research_v2_r1b_fix ｜ 最终续跑快验报告（resume_02：最后一次续跑——F1 门禁补齐 → REAL s42 → 2021 裁决）

> 实验 ID `research_v2_r1b_fix` ｜ 报告日期 **2026-12-26**（续跑 2026-12-25 23:54 → 12-26 00:33 CST）｜ 最终续跑计划 [`docs/RESEARCH_V2_R1BFix_FINAL_RESUME_PLAN.md`](../RESEARCH_V2_R1BFix_FINAL_RESUME_PLAN.md) @ `d84f505a…`（用户 22:57 HKT 批准）｜ 运行 ID `20261225T072101Z` ｜ 运行记录 [`2026-12-26_research_v2_r1b_fix_续跑运行记录_resume_02.md`](2026-12-26_research_v2_r1b_fix_续跑运行记录_resume_02.md)；历史 [resume_01](2026-12-25_research_v2_r1b_fix_续跑快验报告.md) / [原停止](2026-12-25_research_v2_r1b_fix_新息修复快验报告.md) 保留 ｜ 小表 `research_v2_r1b_fix_tables/resume_02/`

## 0. 裁决

**`R1BFIX_BLOCKED`（resume_02；`BLOCKED_F1`）**。最后一次授权续跑完成了 F1 剩余验收中的四项并全部通过——**META 全量 1,460 周期重放逐位复用验证（`META_REUSE_VERIFIED`）、留出真实站名身份审计、288 周期独立统计逐位复核、xc 导出**——CUDA 挂起在改用 spawn 后未再出现（短检查与全量重放均稳定）。第五项「128 步资源基准」在预测阶段因验收脚本缺陷失败：独立 bench 相位没有 F3 每周期成本的输入（只有 smoke 组合内部传入），修复它是**第 4 次工程修正**，最终计划与用户指令均未授权 → 按协议停止。**REAL s42 修复版未重训；F2 / F3 未启动；H1 修复版归因问题仍开放。** 原 R1b `R1B_INCONCLUSIVE`、两次 `F1_BLOCKED` 记录均保留。

## 1. 本轮确立的证据

| 项 | 结果 | 证据 |
|---|---|---|
| CUDA 挂起（工程修正 #3） | 重放 / 统计 loader 改 **spawn**、各相位独立进程、HangGuard（60 s 无进展 / 整相位截止 + faulthandler 栈 + 账本 + 进程组终止）：短检查与全量 1,460 重放均无挂起；根因（fork 后 CUDA 上下文 / HDF5）仍为嫌疑 | `logs/f1_short_check.log`、`logs/f1_replay*.log`；`engineering_fix_3.json` |
| **META 全量复用（F1 核心门）** | 旧 META s42 EMA best 经修复代码重放 2021 全 1,460 周期：score **0.9130958890252976 == 旧记录**；逐周期 SSE / NC / BG / strata 与旧选模记录**逐位**（最大相对差 0.0）；旧 best.pt / last.pt sha 与旧记录一致；钉住原版 vs 修复版前向 / h_norm 特征 / 梯度 / 3 步 AdamW 轨迹**逐位**（16 冒烟 id） | `meta_reuse.json` |
| **留出真实站名身份审计** | 真实留出站 **1,084 / 1,137**（T2M 1,083、U10 / V10 1,082、MSLP 388）；context 名 4,549 / 4,748；均 ⊆ 冻结名册；无时间错配 / 交集 / 角色错 / 别名 / 未知 gid；报告等权分母与旧记录**完全一致**（T2M 1,323,833 / U10、V10 1,155,777 / MSLP 506,834）；旧 report-weighted RMSE 复现（T2M nc 2.278442 / META 2.280316）；历史「5,150 站」= 局部索引数复现；**T2M 站等权（gid）RMSE：nc 2.305372、META 2.307375**（旧局部索引口径 2.249157 / 2.250833 仅为历史错误复现） | `heldout_identity_audit_compact.json`（全文件 sha 在内） |
| **独立统计复核（288 周期）** | B1 numpy 路径逐位再现锁定内容 sha `f17ca2d6…`；**独立 float64 物理算子路径对锁定统计逐位相同**（10 个源×变量 n / mean / std，最大绝对差 0.0）；已定位的 `_hxc_phys` float32 输出转换仅作诊断（drifter/MSLP 超 1e-6） | `obs_stats_replay.json`、`xc_dump.json` |
| 授权 / 门禁 | resume_02 rev 4：19/19 核验；F1 计数器不重置（上限 = resume_01 已用 378.3 + 900）；v3 一致性门禁 PASS（`20261225T155029Z_a882701_PASS.json` sha256 `63101330c2faa156bfef06d6cfa905cbe7765406ad2a5d3c5b1fcc71711c5454`）；CPU 预检 9/9（含 8 个 resume_02 fail-closed 反例）；正式相位经 `launch_guarded.py` | `resume_authorization_rev4.json`、`preflight.json`、`consistency_record_a882701_PASS.json` |

## 2. 失败与偏离（全部列出、逐条计账）

| # | 内容 | GPU·s | 处置 |
|---|---|---:|---|
| 1 | 短检查首次启动漏设 `CUDA_VISIBLE_DEVICES` → 设备守卫拒绝（未占卡） | 1.6 | 重启 |
| 2 | 重放运行 1：新鲜周期路径把留出报文累计两次（内联 + npz 重建），n 恰为旧记录 2 倍，RMSE 比值不受影响——resume_01 重构引入的验收脚本缺陷 | 236.0 | 不改代码：从完整 partial 续跑 = 单次累计（运行 4）→ 分母与旧记录一致 |
| 3 | 重放运行 2 被短路复用（`meta_reuse.json` 已 ok） | 3.1 | 移开运行 1 产物（保留于 `f1/run1_replay_double_count/`）后重跑 |
| 4 | 重放运行 3：HangGuard 在跳过已完成周期阶段无心跳而触发（守护逻辑对续跑路径的盲点） | 72.2 | `--gap-timeout 400` 重跑（CLI 选项，无代码改动） |
| 5 | **bench 预测缺 F3 每周期成本输入** → `resource_bench.json` 未产出（128 步 + 续跑往返 + 初值恢复已完成；≈0.2 s/步） | 51.8 | 需第 4 次工程修正 → **未授权，停止** |

## 3. 资源

resume_02 新增 **530.1 GPU·s**（≤900）；累计账本 **2,820.5 s（0.7835 h ≤ 6 h）**：F0 1,061.3、F1 1,759.2（历史 850.8 + resume_01 378.3 + resume_02 530.1）、F2 0、F3 0；仅 GPU 3；GPU 0/1 未触碰；GPU 2/3 已释放；无遗留 tmux；2008–2017 / 2022 / 2023 数值读取 0；HDD 运行根 3.4 GiB（≤ 5 GiB）；NVMe 0；外部下载 0。

## 4. 交接（下一责任端：研究端；执行端不再自行续跑）

experiment ID `research_v2_r1b_fix` ｜ phase/status `resume_02 / F1_BLOCKED (BLOCKED_F1)` ｜ branch `main` @ `a882701`（= origin/main），一致性记录 `63101330…` ｜ 路径见题注与小表 ｜ 已核实：§1 ｜ 未核实：资源基准（`resource_bench.json`）、ready 证书、F2 / F3 全部 ｜ 若再授权，最小路径：bench 相位接受 F3 每周期成本（如读取 resume_01 尝试 1 的 F3 替身记录或新增 `--f3-seconds-per-cycle`，约 3 行）→ `bench`（≈90 s）→ `close` → F2（≤16,200 s，`launch_guarded`）→ F3（≤1,800 s）。**止于 F1；REAL s42 修复版未重训；不进 R2；不解封。**

**解释限制**：本轮所有「通过」均为工程 / 等价性证据（修复正确、META 可逐位复用、留出身份正确、统计逐位），不构成对修复版 REAL 归因效应的任何结论；原 R1b 的 REAL 结果因单位错配已作废。
