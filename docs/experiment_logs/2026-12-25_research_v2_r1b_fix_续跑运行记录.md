# research_v2_r1b_fix · 续跑运行记录（resume_01：F1 门禁补齐 → REAL s42 → 2021 裁决）
> **最终续跑指向（resume_02）**：运行记录见 [`2026-12-26_research_v2_r1b_fix_续跑运行记录_resume_02.md`](2026-12-26_research_v2_r1b_fix_续跑运行记录_resume_02.md)。本记录正文不改。


| 项 | 值 |
|---|---|
| 实验 ID | `research_v2_r1b_fix`（续跑标识 `resume_01`；沿用运行 ID `20261225T072101Z`；原 R1b 根 `…/research_v2_r1b/20261225T182136Z` 只读） |
| 授权 | 用户 2026-12-25 批准一次按 [续跑补充协议](../RESEARCH_V2_R1BFix_RESUME_PLAN.md) 的续跑（研究端裁定 19:00 HKT；协议 @ `a752e968…`，内容 sha `5b146936…`；交付 `e9c710e1…`）；原计划 [`RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md`](../RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md) @ `d91a6e2…` 科学合同全部保留 |
| 记录日期 / 运行区间 | **2026-12-25**（CST 20:58 同步 → 21:46 授权 → 22:10 停止）；原停止记录 [2026-12-25 运行记录](2026-12-25_research_v2_r1b_fix_运行记录.md) / [快验报告](2026-12-25_research_v2_r1b_fix_新息修复快验报告.md) 保留不改 |
| 同步 | `3870194 → 852d984`（首次）→ 本次 `26361ed → e9c710e`（快进 2 提交：续跑协议 + 索引） |
| 状态 | **`F1_BLOCKED`（`BLOCKED_RESOURCE`，续跑）**：F1 剩余验收仍未完成——新增 F1 额度 720 s 已用 378.3 s（剩 341.7 s < 所需 ≈500 s）且正式门前纯工程修正额度（2 次）用尽；**F2（REAL s42 重训）/ F3 未启动**；见 §5 |
| 预算（续跑） | 新增 F1 ≤720 s / F2 ≤17,100 s / F3 ≤1,800 s，累计 ≤21,600 s（6 GPU·h）；历史 1,912.1 s；本次用 **378.3 s**；总账本 **2,290.4 s（0.636 h）**；仅 GPU 3（冒烟） |

## 1. M0.1 ｜ 核验（CPU，21:0x–21:3x）

`scripts/research_v2_r1b_fix_resume.py verify` → `resume_01/m0_verification.json`：R0.0 版本审计（D5.3b / 2023 seal successor / CURRENT / NC_READY）✓；真实根 opener 守卫门禁 **148/148（opener 0）** ✓；钉住原件（A0 s42 best `8bfdb03a…`、旧 META s42 best `d10edc7b…`、旧 REAL s42 best 仅诊断、s42 观测统计内容 sha `f17ca2d6…`、stations.csv `74ae9963…`、NC 十年统计）✓；初值 SHA `2a5e65ce…` 四方一致 ✓；原 R1b 根 b4/b3 工件 sha 不变 ✓；**新根 stat-bound ERA5 分片账本覆盖续跑触及的全部 16 个分片**（`stat_unchanged_since_verified`，GPU 不会为重哈希等待）✓；账本精确秒 F0 1061.303 / F1 850.8 / 合计 1912.103（49 事件前缀 sha 绑定）；**复用证明**：F1 等价 / 敏感度证据产生于 `6b5f774`，此后 obs/base/data/binding/fixref 逐字节不变，model.py 仅 `PreparedSource.__init__` 的默认保持 `knn` 关键字，train.py 仅 Trainer 类，common.py 仅 STATES 行 + 追加的 RESUME 段 ✓。

## 2. M0.3 ｜ 接线（提交 `2f50e77` → `af8d6fc`）

run-scoped、fail-closed（旧默认与历史计划 SHA 保留）：`common.py` RESUME 常量 / 精确秒账 / `resume_authorization()`（run id、两份计划、执行代码 sha + 已提交、历史证据 sha、账本前缀、已归档阻断、状态、冻结引用、一致性记录）/ `resume_budget()`（阶段剩余 = min(上限−已用, 6 h−已用−后续保留)，**F3 额度不可挪用**）/ `check_resume_budget` / `resume_guard`；`train.py` Trainer(`ledger_phase` 默认 B3、watchdog 每 500 步 + 每次验证前、精确分段账)；`audit.py` 分相 `xc-dump`(GPU) → `stats-cpu`(CPU) → `replay`（逐周期 partial 可续）→ `bench` → `smoke` → `close`（ready.json 绑定授权 + 证据 sha）；`score.py` F3 入口核验 + 精确秒；F2 脚本所有入口（run / --resume / --final-only）核验授权 + ready + 预算，预算停止不自动续跑；`resume.py` verify/authorize/status；`preflight.py` CPU 验收。数据流追踪见 [`consistency_trace.md`](research_v2_r1b_fix_tables/resume_01/consistency_trace.md)。

## 3. 科学一致性门禁（AGENTS.md「Scientific Consistency Check」，研究端 2026-12-25 新增）

研究端在共享克隆中新增的项目 skill / 账本 / 门禁脚本当时**未提交**，按规则以其原样提交（`3fb7a20`，署名研究端）；门禁对含 GPU 回归测试的变更测试文件误判「跳过 = 未验证」→ 工具修正（`a62017a`，tool v2：按节点选择 CPU 测试，GPU 回归单列）；F2 启动脚本映射到 `training.checkpoint_and_signature`。最终 **PASS** 记录（干净工作树 `af8d6fc`，`--diff e9c710e`）：`outputs/consistency/20261225T140138Z_af8d6fc.json` sha256 `e0192bb9c81e87ee0f631dbedee396b9c9dfc72d34c7a6af5af4e3c8752ad751`（静态 262 等式；43 测试 0 失败 / 0 跳过 / 0 错误），绑定于 `resume_authorization.json` rev 3 并在每次入口重验。研究端随后提交门禁 **tool v3**（`8f58ae5`：未映射脚本 = FAIL、每个收集到的测试须恰执行一次、代码指纹 / 环境 / 冻结清单绑定、`--require-record`、`launch_guarded.py`）；在 v3 下对整个续跑变更集复跑（`--diff e9c710e`，49 文件，4 区域）**PASS**：`outputs/consistency/20261225T142252Z_8f58ae5_PASS.json` sha256 `0db832820df2711ac8bd572a73b0f71ccd4b77917a527543560702e12eeb0fe4`（68 测试 0/0/0，rc 0）。

## 4. M0.4 ｜ CPU 验收与状态迁移

- **CPU 预检 8/8**（71 s，0 GPU·s）：语法/导入；fork + spawn worker 实启实退、worker 不初始化 CUDA、collate 可序列化、heldout 字典解包、`collate_r1b` 拒绝 heldout；身份累加器反例（同局部索引跨周期不同站 / 同站不同索引 → 按 gid 3 站、按局部索引 2）；**CPU 统计路径：float64 `Points` 算子与 B1 numpy 逐位相同**；META 钉住原版 vs 修复版在一个真实周期上逐位（13 s）；独立临时根上授权正例 + 10 个 fail-closed 反例（错误状态 / 其他阻断 / F2 已存在 / 验证失败 / 重复授权 / 无记录 rev2 / 阻断文本不符 / 账本前缀篡改 / 证据篡改 / 归档删除）+ 预算 fail-closed + F3 不可挪用；watchdog。
- **CPU 冒烟 6/6**（273 s）：xc-dump ×3 / stats ×3（B1 == 算子逐位）/ replay ×3（钉住 vs 修复逐位；heldout 结构干净）/ F3 final ×3 替身 / 等价行数一致。
- **定位**（本次最重要的科学发现）：16:00 / 16:06 两次「独立统计路径」的 drifter/MSLP 1.0e-5 Pa 残差**不是 CUDA FMA**——`_hxc_phys` 的 `.float()` 输出转换（模型自身 float32 数值）对 h_phys 的舍入（1e5 Pa 上 ≤0.004 Pa）；去掉该转换后 torch 算子与 V1 numpy **逐位相同**。统计复核据此改为门控 float64 算子路径 + `_hxc_phys` float32 诊断路径（不作门）。
- **授权与迁移**（21:46:13，rev 1，13/13 核验）：历史证据快照（sha 清单）、`BLOCKED_RESOURCE` 归档为 `resume_01/BLOCKED_RESOURCE.archived`（不删除）、状态 `F1_BLOCKED → F1_RESUMED`（历史保留）、账本不清空、剩余 F1 720 / F2 17,100 / F3 1,800 s。

## 5. M1 ｜ GPU 冒烟（GPU 3，计入新增 F1）与停止

| 尝试 | 环境 | 结果 | GPU 账 |
|---|---|---:|
| 1（21:46:28–21:47:15） | 主克隆 | xc-dump ×3 逐位无损 ✓；stats ×3 B1 == 算子逐位 ✓；**replay ×3：钉住 vs 修复逐位（前向 / h_norm 特征 / 梯度 / 3 步 AdamW）；逐周期 SSE / NC / strata 与旧选模记录逐位相同（差 0.0）**；heldout 结构干净（3 周期 956 留出名 / 4,114 context 名，无时间错配 / 交集 / 角色错 / 别名，均 ⊆ 冻结名册）；**F3 final ×3 替身：META 逐周期逐位** ✓；bench 8 步崩溃（`np.quantile` 空列表：training.jsonl 每 20 步记录） | 49.3 s |
| 2（22:02:10–22:02:23） | 干净工作树 | `PathError`：工作树缺 `experiments/…/data` 等 gitignored 数据符号链接（环境，无代码改动） | 15.0 s |
| 3（22:05:34–22:10:48） | 干净工作树（补符号链接） | xc-dump ×3 ✓、stats ×3 ✓，**replay 部分在循环前挂起**（partial 目录未建；GPU 0 %、2.6 GiB；主线程 nanosleep、一子进程 pipe_read）→ 手动终止 | 314.0 s |

工程修正：**#1** bench 计时行回退（49.3 s 的失败）；**#2** 分阶段计账边界固定于首次授权（rev 2 曾把 49.3 s 重分类为历史、把新增 F1 重置为 720 s——协议禁止的低估；0 GPU·s）。额度 2/2 用尽。尝试 3 的挂起**未诊断**：同一代码在同一工作树 CPU 上完成 replay（钉住 vs 修复逐位）、在主克隆 GPU 上完成（尝试 1）→ CUDA 特有；修复（建议 replay loader 改 spawn / 加 faulthandler 超时 / 单独运行 bitwise 部分）属第 3 次工程修正，**未获授权**。新增 F1 剩余 341.7 s < 所需 ≈500 s（冒烟 100 + xc-dump 60 + replay 250 + bench 90）→ 22:11 标记 **`BLOCKED_RESOURCE`，状态 `F1_BLOCKED`**。

## 6. 资源与收尾

| 项 | 值 |
|---|---|
| GPU·s | 历史 1,912.1 + 续跑 378.3 = **2,290.4 s（0.636 h ≤ 6 h）**；仅 GPU 3（冒烟）；GPU 0/1 未触碰；GPU 2/3 已释放；无遗留 tmux |
| 数值读取 | 2018–2020（统计 2 周期预检、train 冒烟 2–4 周期）、2021（eval 冒烟 3–5 周期 ×多次 CPU/GPU）；2008–2017 / 2022 / 2023 数值读取 0（门禁 148/148、opener 0）；2024+ 不访问 |
| HDD / NVMe | 新增 < 0.3 GiB（xc32 冒烟、partial、快照）；NVMe 0；外部下载 0 |
| CPU | 预检 / 冒烟 / 门禁 / 验证均 CPU-only，CUDA 隐藏，≤4 线程 |
| 执行环境 | 主克隆含研究端未提交的门禁编辑 → 正式路径改在干净工作树 `/tmp/opencode/r1bfix_wt`（HEAD `af8d6fc` = origin/main = 一致性记录所绑代码）执行；工作树中补齐克隆的 gitignored 数据符号链接 |

## 7. 交接

`research_v2_r1b_fix` ｜ `resume_01 / F1_BLOCKED (BLOCKED_RESOURCE)` ｜ 服务器 agent → **研究端** ｜ branch `main`，code `af8d6fc`（origin/main 同步）｜ 授权 rev 3（`resume_authorization.json`，绑定一致性记录 `e0192bb9…`）｜ 证据：HDD `outputs/research_v2_r1b_fix/20261225T072101Z/{resume_01,f1,logs,ledger}`；小表 [`research_v2_r1b_fix_tables/resume_01/`](research_v2_r1b_fix_tables/resume_01/) ｜ 已核实：§1–§5 ✓ 项 ｜ 未核实：F1 的 META 全量 1,460 重放、留出身份全量审计、资源基准、`obs_stats_replay.json`；F2/F3 全部 ｜ 下一步与停止条件：等待研究端裁定 (a) 第 3 次工程修正（replay loader start method / 挂起诊断）；(b) 新增 F1 额度（≥200 s）；(c) 研究端提交共享克隆中的门禁编辑并把 `research_v2_r1b_fix_{resume,preflight}.py` / `_launch_f2.sh` 映射到 `non_compute`；(d) 正式 F2/F3 经 `launch_guarded.py`。**止于 F1；未重训 REAL s42；不进 R2；不解封。**
