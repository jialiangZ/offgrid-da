# research_v2_r1b_fix · 运行记录（resume_03：GPU-only 最小收尾 → REAL s42 完整训练 → F3 单种子科学裁决）

| 项 | 值 |
|---|---|
| 实验 ID | `research_v2_r1b_fix`（续跑标识 `resume_03`；沿用运行 ID `20261225T072101Z`；原 R1b 根 `…/research_v2_r1b/20261225T182136Z` 只读） |
| 授权 | 用户 **2026-12-26 02:04 HKT** 重新授权：[GPU 最终执行计划](../RESEARCH_V2_R1BFix_GPU_FINAL_EXECUTION_PLAN.md) @ `be5b53a03bacbdde2870e9bfa5c95a7e560cb6b1`（内容 sha `bae48de5…`；索引 `fbf4fb0`）；继承[原计划](../RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md) @ `d91a6e2`、[续跑协议](../RESEARCH_V2_R1BFix_RESUME_PLAN.md) @ `a752e96`、[resume_02](../RESEARCH_V2_R1BFix_FINAL_RESUME_PLAN.md) @ `d84f505` 的全部科学 / 数据 / 复用 / 评分 / 终止条件；实验停止基线 `d08d147`（resume_02 `F1_BLOCKED / BLOCKED_F1`）；规则基线 `c01b80c`（GPU-only 调试 + GPU evidence 门禁） |
| 记录日期 / 运行区间 | **2026-12-26 02:2x → （F2/F3 进行中，见 §4 更新）CST**；历史记录 [resume_02](2026-12-26_research_v2_r1b_fix_续跑运行记录_resume_02.md) / [resume_01](2026-12-25_research_v2_r1b_fix_续跑运行记录.md) / [原运行记录](2026-12-25_research_v2_r1b_fix_运行记录.md) 保留不改 |
| 同步 | `c01b80c → fbf4fb0`（快进 2 提交，仅计划 + 索引；AGENTS.md 已含 GPU-only 规则）；执行代码提交 **`1fe549abe516ae0b6a1bf4f581bbfc8058def298`**（= origin/main） |
| 状态 | **F1 完成：`F1_READY_FOR_S42`（rev5 formal，18/18 检查 ✓，2026-12-26 02:31:55 CST）**；F2 / F3 见 §4 |
| 预算 | **不新增任何额度**：F1 沿用 rev4 累计 cap（resume_01 精确已用 378.3 + 900 = 1278.3 s；本次可用余额 369.9 s，**实际用 83.3 s**，剩 286.6 s）；F2 ≤16,200 s；F3 ≤1,800 s；累计 ≤21,600 s；仅空闲 GPU 3 |

## 1. 同步与授权接线（提交 `1fe549a`）

- **唯一工程修正 #4**（计划 §2.2）：独立 `bench` 相位在**创建 Trainer / 占卡前**解析并验证两项实测成本——
  - 验证成本 = **完整新鲜 1,460 周期重放**的整程每周期墙钟（`f1/run1_replay_double_count/meta_reuse.json`：resumed 0、220.2 s、**0.1508 s/周期**；其 GPU 纯计算 0.0775 s/周期；该进程账本整程 236.0 s 仅作参考）。resume_02 终版记录从 partial 续跑 1,460 周期，其墙钟只覆盖残余累加（÷1,460 = 0.0702）→ **明确不用**（低估）；3 周期 smoke / 失败裁决 / 非有限值一律拒绝（单元测试反例）。
  - F3 成本：resume_01 的 3 周期 stand-in 记录（3.47 s/周期，含启动）**不可比** → 在真实四臂评分入口 `research_v2_r1b_fix_score.py::final` 上对固定 eval 样本做**两点稳态探针**（24 / 48 周期：14.1 s / 16.8 s → 稳态 **0.1125 s/周期**，启动 ≈ 11.4 s；stand-in REAL = 旧 buggy REAL 仅作成本探针，不计 F3 账、结果丢弃）。
  - 未实测 / 非正 / 非有限成本一律 `PermissionError`（smoke 默认 0.5/1.0、历史 3.29 h 锚、猜测值不进入投影）；128 步基准、Trainer / 数据顺序、两步精确续跑、A0 / 初值 SHA、p90 step/wait、验证次数、安全余量与**原投影公式 / 门槛不变**；原始计时记录（training.jsonl / validation.jsonl / config + `bench_timing_raw.json`）先落盘到 `resume_03/bench_evidence/`，**失败也保留**，之后才清理试验权重（resume_02 的 L686 先删后算的缺陷）。
- **授权接线**（`common.py` RESUME3 + `resume3_checks` + `require_formal_authorization`；`resume.py authorize --resume-03 [--complete]`；`audit.py` main / close；`train.py` / `score.py` 入口）：rev5 **同一授权两态**——
  - **diagnostic**（02:27:38，21/21 ✓）：只允许从 `F1_BLOCKED / BLOCKED_F1`（resume_02 bench 停止，文本标记核验）恢复，F2 / F3 / `resource_bench.json` 不存在；归档 resume_02 的 `BLOCKED_F1` → `resume_03/BLOCKED_F1.archived`、rev4 授权与 resume_02 全部 F1 证据（SHA 绑定于 `resume_02_evidence.json` 与授权 `historical_evidence.files`，含 83 MB 留出审计原件与 run-1 记录）；**cap 逐字继承 rev4**（F1 1278.3 / F2 16200 / F3 1800 / 总 21600），`accounting_since` 保持首次授权 21:46:13，历史秒 1912.1 冻结，**计数器不重置**（已用 ≥ resume_02 停止时 908.4 s；cap = resume_01 已用 + 900）；修正 #4 记录 SHA 绑定（`6b3df8cd…`）；数值路径（obs/base/data/binding/fixref）自 `6b5f774` 字节一致的复用证明**仅用 git 重核**；M0.1 核验（148/148 真实根访问门、分片账本、钉住原件）复用 resume_01 记录（SHA 绑定）；**不运行历史 CPU preflight、不要求新 preflight.json、不设 CPU 冒烟 / dry-run**。诊断态**不携带一致性 PASS 声明**，只允许 `bench` 相位（标注 UNCHECKED）。
  - **formal**（02:31:5x，22/22 ✓）：`--complete` 要求 128 步 `resource_bench.json` ok 且成本溯源完整，绑定正式门禁 PASS（含钉住 GPU 证据，`require_gpu_evidence=True` 核验）；账本前缀增长到含 bench 事件（从不收缩）；`close` / F2 / F3 要求 formal（诊断态下 `PermissionError`）。
- **不修改**：模型 / 算子 / 数据 / 损失 / 评分 / 门禁工具 / Skill / A0 / META 复用 / 阈值 / 任何计数器或 cap。F2 启动器日志 / 会话 / id 改为 resume_03。
- 单元测试（设备无关，进入账本）：`test_bench_cost_inputs_must_be_measured_and_representative`（残余墙钟低估、smoke、失败裁决、非有限、启动主导的 stand-in 均被拒；两点稳态推导）、`test_resume_03_authorisation_two_states_and_inherited_counter`（抬高 cap、低报 resume_02 用量、未知模式、诊断态携带 PASS 声明均被拒；诊断态不得授权 F2）。

## 2. GPU 调试 = 实际入口（无 CPU 预检 / 冒烟 / 复放）

| 相位 | 结果 | GPU·s |
|---|---|---:|
| `bench`（**诊断态 rev5**，GPU 3，spawn，HangGuard 整相位 340 s，外层 timeout 400 s） | 重放成本 0.1508 s/周期（在占卡前解析）→ F3 两点探针 24 / 48 周期 ok（`code_path_ok` True；loader 在 `limit` 中断时的 worker terminate 信息为已知无害伪影，与 resume_02 短检查相同）→ step-0 验证恒等（1.0480614289798436 == NC）→ **128 步**（step 中位 0.194 s、p90 0.289 s、max 0.290 s；data_wait p90 0.0007 s；峰值 6,784 MiB）→ 两步精确续跑 ✓（130）→ 初值恢复 ✓（`2a5e65cee1a8e85b…`）→ **投影 ok**：F2 估计 15,631 s（4.342 h）+ 300 s 安全余量 ≤ 16,200 ✓；F3 估计 369 s ✓；总量 ✓；`cost_provenance.ok` True | **83.3** |
| 正式一致性门禁（`consistency_check.py --diff d08d147 --gpu-evidence …/resume_03/bench_evidence/resource_bench.json:r1b_fix_bench --gpu-evidence …/bench_timing_raw.json:r1b_fix_bench`） | **PASS** `outputs/consistency/20261225T183132Z_1fe549a_PASS.json` sha256 `4e6f1d68f67a1a77b77ae418bf11e2cf8d5199e4e8356726fdd093b42f7e19d2`：27 个变更文件、4 个领域（core / identity / training signature / evaluation denominators）、静态检查全过、**72 测试各执行一次 0/0/0**（GPU 回归测试按规则报告不运行）、`gpu_code_touched=True` 且 2 份钉住 GPU 证据绑定；`--require-record … --for-gpu-run` → PASS | 0 |
| `close`（CPU，formal） | **18/18 ✓ → `F1_READY_FOR_S42`**（授权有效、正式记录可启动、F0 回归、统计 / 两尺度物理等价 / 敏感度、复用证明、resume_01 GPU 证据 SHA 绑定、resume_02 短检查逐位、META_REUSE_VERIFIED、留出身份、资源、F1 内 cap、累计 6 h 内、F2/F3 可容纳、**授权 formal 模式**、**资源基准成本溯源完整**）；状态文件中残留的 `authorization_mode=diagnostic` 标签已更正为 formal（仅标签，历史保留） | 0 |

## 3. 资源（截至 F1 完成）

F1 自首次授权累计 **991.7 s**（resume_01 378.3 + resume_02 530.1 + **resume_03 83.3**）≤ 1278.3；总账本 **2,903.8 s（0.8066 h ≤ 6 h）**：F0 1,061.3、F1 1,842.5（历史 850.8 + 991.7）、F2 0、F3 0；仅 GPU 3；GPU 0/1 未触碰；无遗留 tmux；数值读取：2018–2020（bench 32 训练周期、stand-in 探针 48 个 eval 周期）；2008–2017 / 2022 / 2023 读取 0；2024+ 不访问。HDD 新增 < 10 MB（探针输出）；NVMe 0；外部下载 0。

## 4. F2 ｜ REAL seed 42 正式训练（≤16,200 GPU·s）— 进行中

（启动命令、日志、账本、每轮验证、结果与停止条件在完成后补记。）

## 5. F3 ｜ 2021 全量评分与单种子裁决（≤1,800 GPU·s）— 未开始

## 6. 交接

`research_v2_r1b_fix` ｜ `resume_03 / F1_READY_FOR_S42` ｜ 服务器 agent（执行）→ 连续进入 F2 / F3（计划 §2.3：F1 通过后不再另等批准）｜ branch `main`，code `1fe549a`（= origin/main），一致性记录 `4e6f1d68…`（含 GPU 证据 `18308b02…` / `a0ea018f…`）｜ 证据：HDD `…/20261225T072101Z/{resume_03,f1,logs/resume_03,ledger}`；小表 [`research_v2_r1b_fix_tables/resume_03/`](research_v2_r1b_fix_tables/resume_03/) ｜ 已核实：§2 全部 ✓ ｜ 未核实：F2 / F3 ｜ 停止条件：计划 §5。
