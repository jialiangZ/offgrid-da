# research_v2_r1b_fix · 续跑运行记录（resume_02：最后一次续跑——F1 门禁补齐 → REAL s42 → 2021 裁决）

| 项 | 值 |
|---|---|
| 实验 ID | `research_v2_r1b_fix`（续跑标识 `resume_02`；沿用运行 ID `20261225T072101Z`；原 R1b 根 `…/research_v2_r1b/20261225T182136Z` 只读） |
| 授权 | 用户 2026-12-25 22:57 HKT 批准**最后一次**续跑：[最终续跑计划](../RESEARCH_V2_R1BFix_FINAL_RESUME_PLAN.md) @ `d84f505a…`（内容 sha `f3cc4eac…`，索引 `4e859f7`）；继承[原计划](../RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md) @ `d91a6e2` 与[首次续跑协议](../RESEARCH_V2_R1BFix_RESUME_PLAN.md) @ `a752e96` 的全部科学 / 数据 / 复用 / 评分 / 终止条件 |
| 记录日期 / 运行区间 | **2026-12-25 23:0x → 2026-12-26 00:33 CST**；历史记录 [resume_01 运行记录](2026-12-25_research_v2_r1b_fix_续跑运行记录.md) / [resume_01 快验报告](2026-12-25_research_v2_r1b_fix_续跑快验报告.md) / [原运行记录](2026-12-25_research_v2_r1b_fix_运行记录.md) 保留不改 |
| 同步 | `d4e4092 → 4e859f7`（快进 2 提交；AGENTS.md 无变化；共享克隆干净） |
| 状态 | **`F1_BLOCKED`（`BLOCKED_F1`，resume_02）**：F1 五项中四项完成并通过（短 GPU 检查、288 周期 xc 导出、独立统计**逐位**、META 全量 1,460 重放 **META_REUSE_VERIFIED**、留出身份审计 **ok**）；第五项「128 步资源基准」在预测阶段因验收脚本缺陷失败（独立 bench 相位缺少 F3 每周期成本输入），修复属第 4 次工程修正——未授权 → **停止**。**F2 / F3 未启动，REAL s42 修复版未重训。** |
| 预算 | 从本次授权起 F1 剩余 ≤900 s（含此前余额；累计上限 = resume_01 精确已用 378.3 + 900 = 1278.3 s，不重置）；F2 ≤16,200 s；F3 ≤1,800 s；累计 ≤21,600 s。**本次 F1 用 530.1 s（剩 369.9 s）**；总账本 **2,820.5 s（0.7835 h）**；仅 GPU 3 |

## 1. 接线与门禁（提交 `14708f9` → `a882701`）

- **唯一授权的工程修正 #3（CUDA 挂起）**：`research_v2_r1b_fix_audit.py` 所有 DataLoader 改为 **spawn**（重放 loader fork→spawn；统计 loader fork→spawn——Trainer / F3 / 原统计 loader 本就用 spawn；collate 为模块级函数；worker 不触 CUDA）；各相位独立进程（GPU xc-dump / CPU stats-cpu / GPU replay / GPU bench / CPU close）；**HangGuard**（无进展 60 s 窗口 / 整相位截止 xc-dump 420 s、replay 1500 s、bench 720 s、`--limit` 120 s：faulthandler 栈转储 + 账本 HANG 事件 + 进程组终止；bitwise 部分后与每批次心跳；每 100 周期进度打印；tmux 启动器外层 `timeout` 兜底）；超时是**诊断结果**而非科学失败。挂起根因仍为**嫌疑**（父进程建立 CUDA 上下文 / 打开 HDF5 后 fork），非既定结论。
- **resume_02 授权接线**：`common.py` RESUME2 常量；各相位的上限改从授权读取（F1 = resume_01 精确已用 + 900，不重置；F2 16,200 / F3 1,800 / 总 21,600）；`resume_authorization()` 新增 resume_02 核验（最终计划、计数连续性：已用 ≥ resume_01 已用且上限 = 已用 + 900、各上限、resume_01 阻断与证据已归档、修正 #3 记录 sha、v3 一致性记录）；`authorize --resume-02`（仅允许从 resume_01 资源停止态恢复、F2/F3 未启动、已提交并推送、v3 记录对当前树有效 `require_pass_record`；归档 resume_01 的授权 / 阻断 / 证据并记录 sha；边界与历史秒不变）；正式相位调用 `enforce_formal_launch`；F2 启动器经 `launch_guarded.py` + 外层 timeout。
- **v3 一致性门禁**（`--diff d4e4092`）：最终 **PASS** `outputs/consistency/20261225T155029Z_a882701_PASS.json` sha256 `63101330c2faa156bfef06d6cfa905cbe7765406ad2a5d3c5b1fcc71711c5454`（58 测试各执行一次 0/0/0；代码指纹 `4ccad5b4…`）；期间因预检脚本迭代重跑 4 次，记录均保留于小表 `logs/`。
- **CPU 预检 9/9**（57 s，0 GPU·s）：语法 / 导入；fork+spawn loader、worker 无 CUDA、collate、heldout 解包；身份累加器反例；CPU 统计路径 float64 算子 == B1 numpy 逐位；META 钉住 vs 修复在真实周期上逐位（CPU）；resume_01 rev-1 恢复用例按历史记录跳过（21:3x PASS，sha 绑定）；watchdog 用例同；**resume_02 授权：临时根正例（上限 / 连续性 / 归档）+ 8 个 fail-closed 反例**（重复 resume_02、错误状态、其他阻断、F2 已存在、缺修正 #3 记录、重置上限被检出、低报 resume_01 用量不能抬高剩余额度、状态计数器不重置）。
- M0.1 核验复用（`resume_01/m0_verification.json` @ `14708f9`：148/148、16 分片 stat-bound、原件 / 原根不变、复用证明）；未重跑整套 F0 / M0 GPU 回归。

## 2. 授权与状态迁移（23:54:42）

`resume_authorization.json` **rev 4 / resume_02**，19/19 核验 ✓；`accounting_since` 保持首次授权 21:46:13；历史秒 1912.1 冻结；resume_01 已用 **378.3 s** 固定；上限 F1 1278.3 / F2 16200 / F3 1800 / 总 21600；账本前缀 67 事件 sha 绑定；37 个历史证据文件 sha 绑定（含 resume_01 冒烟尝试 1 的 GPU 证据）；修正 #3 记录 sha `d818c107…`；resume_01 的阻断归档为 `resume_02/BLOCKED_RESOURCE.archived`，rev 1–3 授权与证据归档于 `resume_02/`；状态 `F1_BLOCKED → F1_RESUMED (resume_02)`。

## 3. M1 ｜ F1 剩余验收（GPU 3；每相位独立进程；正式相位经 `launch_guarded.py`）

| 相位 | 结果 | GPU·s |
|---|---|---:|
| 短 GPU 检查 `replay --limit 3`（spawn，HangGuard 60 s） | 3 周期：逐周期 SSE / NC / strata 与旧记录**逐位**（差 0.0）、钉住 vs 修复逐位；**无挂起**（worker 关闭时的 terminate 信息为限制循环的已知无害伪影） | 17.3（+1.6 首次启动缺 `CUDA_VISIBLE_DEVICES` 被设备守卫拒绝，未占卡） |
| `xc-dump`（288 固定统计周期） | 288，float32 无损，sha `b942db1c…` | 29.4 |
| `stats-cpu`（CPU，CUDA 隐藏） | **ok**：B1 numpy 路径逐位再现锁定内容 sha `f17ca2d6…`；**独立 float64 算子路径对锁定统计逐位相同**（10 个源×变量 n / mean / std 最大绝对差 **0.0**）；`_hxc_phys` float32 诊断路径仅 drifter/MSLP 超 1e-6（已定位的 float32 舍入，不作门） | 0（630.6 s CPU） |
| `replay`（1,460 周期）运行 1 | **META_REUSE_VERIFIED**：score 0.9130958890252976 == 旧记录；逐周期 SSE / strata 逐位；NC / BG 锚；旧 best.pt / last.pt sha 与旧记录一致；钉住 vs 修复 ×16 逐位。但留出审计 `counts_match` 失败：n 恰为旧记录 **2 倍**（RMSE 比值与旧记录完全一致）→ 新鲜周期路径把留出报文**累计两次**（内联 + 从 npz 重建），为 resume_01 重构引入的验收脚本缺陷（比值不受影响） | 236.0 |
| `replay` 运行 2 | 因 `meta_reuse.json` 已 ok 被短路复用（3.1 s） | 3.1 |
| `replay` 运行 3（从完整 partial 续跑） | HangGuard 在跳过已完成周期阶段 60 s 无心跳触发（本人守护逻辑对续跑路径的盲点，非真挂起） | 72.2 |
| `replay` 运行 4（`--gap-timeout 400`，从完整 partial 续跑 = 单次累计） | **META_REUSE_VERIFIED**（resumed 1460；score 相等；逐周期 / strata 逐位）**且留出身份审计 ok**：真实留出站 **1,084 / 1,137**（T2M 1,083 / U10、V10 1,082 / MSLP 388），context 名 4,549 / 4,748，均 ⊆ 冻结名册；无时间错配 / 交集 / 角色错 / 别名 / gid −1；报告等权分母与旧记录**完全一致**（T2M 1,323,833 / U10、V10 1,155,777 / MSLP 506,834）；旧 report-weighted RMSE 复现；历史「5,150 站」= 局部索引数（真实 1,084 站）复现；T2M 站等权 RMSE nc 2.305372 / META 2.307375（历史局部索引口径 2.249157 / 2.250833 仅作错误复现） | 118.7 |
| `bench`（128 步） | Trainer 构造、step-0 验证（恒等）、128 步、精确续跑往返（130 步）、初值恢复原 SHA 均完成；**预测阶段失败**：独立 bench 相位无 F3 每周期成本输入（仅 smoke 组合内部传入）→ `PermissionError`，`resource_bench.json` 未产出（51.8 s 内 ≈130 步，约 0.2 s/步；非正式推算 F2 ≈ 3.3 h，在 16,200 s 内，**不作为基准结论**） | 51.8 |

partial 完整性复核（CPU）：1,460 条逐周期记录、1,459 个 npz（唯一缺失 = 无留出报文的那个周期，与旧记录 `n_cycles_without_heldout=1` 一致）、数组长度 / gid 一致；单次计数 = 旧分母。

## 4. 停止

`bench` 预测缺输入的修复是**第 4 次工程修正**：最终计划 §1 仅授权第 3 次（CUDA 挂起 + 必要接线），用户指令「不再自动追加工程修正」→ 00:32:50 标记 **`BLOCKED_F1`，状态 `F1_BLOCKED`**。resume_02 F1 用 530.1 / 900 s（剩 369.9 s）。**未完成**：`resource_bench.json`、`close` / `ready.json`；**F2 / F3 未启动**。

## 5. 资源与收尾

GPU·s：历史 1,061.3 + 850.8；resume_01 378.3；resume_02 **530.1**；合计 **2,820.5 s（0.7835 h ≤ 6 h）**；仅 GPU 3；GPU 0/1 未触碰；GPU 2/3 已释放；无遗留 tmux。数值读取：2018–2020（统计 288 周期、train 冒烟）；2021（1,460 全量重放 + 短检查）；2008–2017 / 2022 / 2023 数值读取 0（门禁 148/148、opener 0）；2024+ 不访问。HDD：运行根合计 3.4 GiB（`xc32_stats288.npy` 2.7 GB、重放 partial 0.3 GB、其余 < 0.1 GB）≤ 5 GiB 新增峰上限；NVMe 0；外部下载 0。

## 6. 交接

`research_v2_r1b_fix` ｜ `resume_02 / F1_BLOCKED (BLOCKED_F1)` ｜ 服务器 agent → **研究端**（本次为最后一次授权续跑，执行端不再自行续跑）｜ branch `main`，code `a882701`（= origin/main；一致性记录 `63101330…`）｜ 证据：HDD `outputs/research_v2_r1b_fix/20261225T072101Z/{resume_02,f1,logs/resume_02,ledger}`；小表 [`research_v2_r1b_fix_tables/resume_02/`](research_v2_r1b_fix_tables/resume_02/) ｜ 已核实：§3 全部 ✓ 项 ｜ 未核实：资源基准、ready、F2/F3 全部 ｜ 停止条件已触发（需第 4 次修正）。如研究端再授权：最小修正 = bench 相位接受 F3 每周期成本（例如读取 resume_01 尝试 1 的 F3 替身记录或新增 `--f3-seconds-per-cycle`），然后 `bench`（≈90 s）→ `close` → F2（经 `launch_guarded`，≤16,200 s）→ F3。
