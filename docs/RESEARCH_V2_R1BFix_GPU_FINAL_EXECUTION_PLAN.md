# R1b-fix 最小收尾与正式单种子实验｜resume_03（GPU-only）

- 实验 ID：`research_v2_r1b_fix`；沿用 run ID `20261225T072101Z`。
- **2026-12-26 02:04 HKT 用户明确重新授权**：按最小收尾 → REAL s42 完整训练 → F3 科学验证执行。该授权仅覆盖本文件范围，替代前轮「不再续跑」对本轮的限制，不追溯撤销任何历史停止或偏离。
- 实验停止基线：`d08d147fda108326844bad3a8856027d8a687d2c`（resume_02，`F1_BLOCKED / BLOCKED_F1`，F2/F3 未启动）。制定时规则基线：`c01b80cf584ece7746a1731e8b222b79db63c306`（含 `a524ac2` 的 GPU-only 调试与 GPU evidence 门禁）。
- 继承 [原科学协议](RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md) @ `d91a6e2`、[补充协议](RESEARCH_V2_R1BFix_RESUME_PLAN.md) @ `a752e968`、[resume_02](RESEARCH_V2_R1BFix_FINAL_RESUME_PLAN.md) @ `d84f505`。本文件只更新恢复授权、剩余工程工作及 GPU-only 调试方式；所有科学定义、阈值、数据和资源硬限制保持不变。
- 历史证据：[resume_02 报告](experiment_logs/2026-12-26_research_v2_r1b_fix_最终续跑快验报告_resume_02.md)、[运行记录](experiment_logs/2026-12-26_research_v2_r1b_fix_续跑运行记录_resume_02.md)、`experiment_logs/research_v2_r1b_fix_tables/resume_02/`。

## 1. 唯一目标与预算

**现在缺的不是重新验证单位修复，而是一次真正的修复版 REAL 训练及其归因结果。**

F1 四项证据已通过：META 1,460 周期逐位复用（J=0.9130958890252976），真实留出站 1,084/1,137 及分母核对，288 周期独立 float64 统计逐位一致（最大差 0），288 xc 无损导出；CUDA 挂起经 spawn/独立进程/HangGuard 修正后未复现。唯一未完成的是资源预测和 ready。128 步 benchmark 的训练、恢复往返和初值恢复已运行，因调用缺参未写出 `resource_bench.json`。

| 项目 | GPU·s | GPU·h |
|---|---:|---:|
| 历史累计（截至 resume_02，账本约） | 2820.5 | 0.7835 |
| **F1 剩余全部工作（含本次诊断、可能重测及失败时间）** | **369.9** | 0.10275 |
| F2 完整 REAL s42（含每轮验证） | **16200** | 4.5 |
| F3 完整评分 | **1800** | 0.5 |
| 预算合计上界（约） | 21190.4 | 5.8862 |
| 总硬上限 | **21600** | **6** |

以实际精确秒账本为准。**不增加任何 GPU 额度**：F1 仍采用 rev4 原累计 cap（resume_01 精确已用 + 900 s），本次只能使用其未耗尽的余额；不得把 369.9 s 再加到 cap 上，不改变首次 accounting_since、不重分类历史、不挪用 F2/F3，不把约 409.6 s 总余量当额外 F1 额度。每阶段保留原安全退出余量，账本含全部占卡/启动/失败/挂起/等待。仅用空闲物理 GPU 2 或 3，单卡、固定 CUDA_VISIBLE_DEVICES；两卡忙则等待，绝不使用 GPU0/1。保留原 HDD/NVMe/外部传输限制。

## 2. F1：一次最小收尾（不重复已有验收）

### 2.1 恢复授权与证据复用

- 按现行 AGENTS.md 和项目 Skill，检查当前 HEAD/origin、运行任务、共享工作区、数据符号链接/冻结件；仅快进安全同步。单一执行会话提交自己的文件。固定基线到执行版本的实际差异、计划 SHA、run ID、用户授权和精确账本前缀。先读原证据与 hashes，不重新全量加载 ERA5 或重复全部 1,460/288 周期。
- 只允许从本次已知 `F1_BLOCKED / BLOCKED_F1`（resume_02，F2/F3 未启动）恢复。按既有 fail-closed 机制最小接线，新增 `resume_03` 授权 rev5；继承 rev4 的 cap、旧 plan、历史证据、F0/M0/F1 已通过证明及其依赖身份，归档原 BLOCKED_F1 和 rev4（原件保留）。所有历史状态、授权、异常、偏离、账本均保留；任何后来 STOP、额外阻断或未授权状态不可恢复。
- 检查 `common.py` / `research_v2_r1b_fix_resume.py` 当前确实写死 resume_02 和 BLOCKED_RESOURCE；只为本次已授权状态增加窄接线，保留老授权验证。**不要运行历史 CPU preflight，不要要求新的 preflight.json；不要把旧 CPU 冒烟当新 GPU 证据。** 已有 148/148 真实根访问门、冻结权重/统计及原始分片校验可在依赖、实际清单与 SHA 一致时复用，不改变 2022/2023 封存状态。
- 旧正式记录因代码/Skill 指纹变化不能直接用于本轮正式启动。按 §2.2 使用本轮仅限 F1 bench 的诊断授权（不允许 F2/F3、不能签 ready），允许先在 GPU 执行实际 benchmark，随后正式门禁绑定该证据再完成 rev5 与 F1 close。可采用同一授权的诊断→正式两态；诊断态只验证计划/根/代码身份/历史/访问/资源，不能做正式 PASS 或绕开正式入口。旧记录仅用于历史取证，不伪造新 PASS；不要为了满足旧 preflight 或旧授权检查在 CPU 执行 GPU 路径。

### 2.2 修复唯一残留 Bug，直接 GPU 调试实际入口

基线 [audit.py L666–711](https://github.com/jialiangZ/offgrid-da/blob/d08d147fda108326844bad3a8856027d8a687d2c/scripts/research_v2_r1b_fix_audit.py#L666-L711) 的 `bench(ctx, steps=128, smoke=False, replay_doc=None, f3_per_cycle=None)` 要求两项已测成本；[L893–895](https://github.com/jialiangZ/offgrid-da/blob/d08d147fda108326844bad3a8856027d8a687d2c/scripts/research_v2_r1b_fix_audit.py#L893-L895) 却只传 `bench(ctx, steps=a.steps)`。两个默认 None，故完整128步之后 L692 抛 PermissionError；并且 L686 先删除临时训练目录，使证据恢复困难。

**工程修正 #4（本轮授权仅限本问题及必要恢复接线）：**

1. 独立 bench 入口在创建 Trainer/占卡前获取并验证两项真实成本：`f1/meta_reuse.json` 完整重放的证据及可代表完整 1460 周期的耗时；resume_01 已保存的 `f1/smoke_attempt1_bench_quantile_crash/f3/final_s42.json`（或其中精确的已归档同路径 F3 stand-in 数据）的 `seconds_per_cycle`。传入两个显式参数，保存来源路径、SHA、样本数、卡、时钟与测量语义。**注意**：resume_02 最终 replay 含 partial 续跑/累积，不能把只处理残余数据的墙钟除以 1,460 从而低估成本。使用现存完整新鲜重放的实测时间（报告约236 s，仅作为定位锚点，必须从真实记录核验）；必要时采取较保守的有效完整测量。若原 F3 stand-in 缺少有效且可比的 GPU 成本，只在剩余额度内对原固定 eval 样本用真实四臂 GPU 评分入口短测成本，旧 buggy REAL 仅作成本探针，绝不进入科学评分。拒绝缺失/非有限/非正或不符合来源的成本；不能用 smoke 默认 0.5/1.0、历史 3.29h 锚或猜测值代替。
2. 保留 128 步原 benchmark、同 Trainer/数据顺序、两步精确恢复、A0/初值 SHA、p90 step/wait、完整验证次数、安全余量及原投影公式/门槛。若此前完整计时、往返及初值证据仍存在并可独立复算，复用；否则在空闲 GPU 2/3 直接运行一次修正后的独立 bench（默认约90 s，仅预估）。正式资源投影日志和计时原始记录先落盘（独立 resume_03 证据目录），再清理临时试验权重；失败也留日志。不得因预计超预算改步数、减验证、放宽投影、删数据或直接训练。
3. **不设置 CPU 预检、CPU 冒烟、CPU dry-run 或 CPU 复放阶段。** 依现行 GPU-only rule，直接在 GPU 上运行与真实执行一致的独立入口、DataLoader/spawn、进程和设备。可在同一次 bench 过程中快速定位，使用已有 HangGuard + 外部限时，按剩余 369.9 s 自动收紧整相位 deadline，计入全部实际占用；不反复换环境/worker，也不重新跑组合 smoke。诊断按规范标注、仅限 F1，不能被当作正式训练结果；短运行不能冒充128步证据。把这次实际 GPU 成功或失败证据及 SHA 固化。
4. 只修上述缺参、成本溯源/持久化及本次授权接线，不做通用重构。不修改模型、算子、数据、损失、评分、门禁工具和 Skill。不因资源脚本错误把已完成的物理/统计/身份验证重新视为待跑。

### 2.3 放行后直接进 F2

在 bench 完整通过后，以当前最终执行版本运行项目正式科学一致性门禁（这是**正式实验准入，不是 CPU 调试预检**），使用确切改动前祖先（建议 `--diff d08d147fda108326844bad3a8856027d8a687d2c` 覆盖本次及后继规则实际变更），并以 `--gpu-evidence <本轮GPU bench证据路径>:r1b_fix_bench` 绑定当前代码对应实测证据；按现行工具实际语法，`--require-record <PATH> --for-gpu-run` 验证。旧有效 GPU 证据可补充，不能替代本轮变更路径。不得缩窄 diff、使用 STATIC_PASS/NO_CHANGES 或改 gate 取得 PASS。只做需要的设备无关回归，**不增设 CPU 调试阶段**。

签发完整正式授权，核对原始 scientific F1 checks（统计、两尺度物理等价、敏感度、META_REUSE_VERIFIED、heldout identity、xc、资源等全部），当前证据 SHA、账本和实际代码/正式 PASS 绑定；第三次阻断证据仍保留。完成 `close`（证书/账本处理，本身非 GPU 模型调试）→ `R1BFIX_READY_FOR_S42` / `F1_READY_FOR_S42`。账本/证书和代码提交推送后，**立即进入 F2，不再另等一轮研究端批准**。任何旧代码硬编码须最小适配；不能通过手改 ready 状态、删除 block、跳过证据或通用放宽授权来启动。若剩余额度耗尽、有效证据不齐或投影不通过，停止并报告，禁止自行新增资源/修改研究合同。

## 3. F2｜REAL seed42 正式训练（≤16200 GPU·s）

沿用原协议 §4（非新增配方）。A0 s42 EMA best 冻结，385,204 参数 ObsIncrement；METAR H6/K80、ACARS K48、Drifter K24，保留原 KNN/模型/掩码/排序。真正使用修正的物理新息 `d_norm=(y_phys-H(xc_phys)-mu_d)/sigma_d`；`h_norm=H(xc_norm)` 只作为背景条件特征。Td 不增加数值功能。

- **唯一新训练臂 REAL_s42_fix**：从锁定旧 s42 初始 U SHA `2a5e65ce…` 重新开始，不能续用 buggy REAL 或 bench 权重。2018–2020 4,384 周期 ×10 epochs = 43,840 次更新，batch=1，AdamW lr3e-4/wd.01、原 warmup500/cosine floor .05、EMA .999、FP32/原种子和原损失。保持所有样本、原 20200918T18Z 位置过滤等不变；每个 epoch 完整2021 1,460验证，按原 EMA composite 最优（平局取早）选模，保留 raw/EMA best/last 与精确恢复状态。
- NC=原冻结 A0；META=已经证明完全等价的旧 seed42 EMA best 只读复用；不再重训 META、Arches 或 Small NC。不做 seed43、参数扫描、损失调整或架构改动。
- 遵循当前正式入口 `scripts/launch_guarded.py --id <id> --gpu 2|3 --record <PASS> -- <原完整训练命令>`，使用 tmux、pipefail、独立 watchdog，内部仍需验证 run-scoped rev5/ready/预算。执行命令以当前脚本 CLI 为准；记录实际命令、日志、全量账本以及 LR/loss/gradient/增量、每轮验证、A0 SHA、best/last 稳定性。原科学保护不变。不得用试验模式/缩短步数/错误旧权重冒充正式运行。
- 完成即进入 F3；失败/超预算走原停止规则，保存实际进度。不得将训练 loss 下降视作观测贡献。

## 4. F3｜单种子科学裁决（≤1800 GPU·s）

使用同一 2021 全部 1460 周期、四相位、82通道、面积权重，四臂 BG/NC/META/REAL_fix 同分母、同单位评分（共享 A0 计算）。使用 `launch_guarded.py` 当前有效 PASS 与本实验授权。按原 §5 产出：

- 全局 J 及 REAL vs META、REAL vs NC、META vs NC 的相对收益，7日循环块 paired bootstrap 5000次（固定原 RNG，3/14日敏感性）；原选模/NC/META 逐周期对账。
- 82通道、T2M/U10/V10/MSLP、层、陆海、相位、季节和覆盖分层；原保护阈值及稳定性门。按冻结真站 gid 进行留出 METAR report-equal 与 station-equal 共同分母评分、T2M 及其他三变量，1,084/1,137 为本轮既有身份锚。旧 5,150 不是站数，旧 station-equal 不作有效对照。保留全量聚合和必要逐周期证据。
- REAL/META 增量 cosine、RMS、邻域改善、观测数值敏感度和学习曲线；不能以诊断指标替代主检验。

| 裁决 | 原判据与下一步 |
|---|---|
| `R1BFIX_PASS_S42` | 工程/数据/预算全过；REAL vs META 改善≥0.01%且95% CI下界>0；REAL vs NC 正改善且 CI 下界>0；留出 T2M 双口径点估计不劣于 NC、无明确反向证据；原保护/稳定性及组层风险全过。仅单种子开发快验；交研究端决定补 seed43，不能自动启动 |
| `R1BFIX_INCONCLUSIVE` | CI跨零、改善太小或其他原非确定条件；结束当前架构反复重训，交研决定是否诊断分层 Query、垂直广播/观测融合或监督机制 |
| `R1BFIX_FAIL` / `R1BFIX_BLOCKED` | 依原 §5.1 严格区分科学负结果/保护失败和未完成/工程阻断；保留证据，停止；不能将 BLOCKED 解释为 DA 无效 |

**从始至终仅允许 2018–2020 DA 训练/原统计以及 2021 开发验证。2008–2017、2022、2023 数值读取为0，2024+不访问；保留原冻结 A0、统计、D5.3b 封存链和老 R1b 产物。** 不启动 R2/AIFS 预报、FVL、DIO、seed43 或数据解封。

## 5. 交接与停止

每阶段提交并推送本实验相关代码、授权及最小证据；在 `docs/experiment_logs/` 新增 resume_03 运行记录/科学裁决报告与 `research_v2_r1b_fix_tables/resume_03/` 小表，更新日志索引和注册表事实状态。HDD 大产物仅路径/SHA。记录历史累计及本次 GPU 秒、所有异常、冻结链/访问门、命令/版本，明确 PASS 是否已经通过及 F2/F3 是否真的运行和完成。独立复核仍由研究端负责。

**本轮不再添加新预检层，也不自动批准接续工程循环。** 最小修正及 F1 通过后自动连续完成 F2/F3；若新科学缺陷、无法在原额度内修复/完成、或任何硬门失败，保存证据并 STOP；完成 F3 后也 STOP，交回科学结果。无论结果如何，都不自行开始下一实验。
