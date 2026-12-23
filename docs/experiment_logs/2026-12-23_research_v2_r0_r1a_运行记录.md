# research_v2_r0_r1a ｜ 运行记录（R0 预检 → R1a Arches-only 十年 NC）

| 项 | 值 |
|---|---|
| 实验 ID | `research_v2_r0_r1a`（D6 前半段；继承 Phase 1A.2 调查） |
| 执行计划 | [`docs/RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md`](../RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md) @ `de7163bf8865b443a5cee74e4651160450e72835`（内容 sha `349b75db…`；索引提交 `4603c90`）；研究端指定基线 `main@9c3b772` |
| 记录日期 / 运行区间 | **2026-12-23** 起（CST）；UTC 运行 ID `20261223T144428Z`；同步 `origin/main` 自 `9c3b772` → `4603c90`（仅 fast-forward；用户本地 `AGENTS.md` 修改保留未提交） |
| 运行根 | HDD `/home/user/hdd/jialiang/offgrid-da/data/research_v2_r0_r1a/20261223T144428Z/`（逻辑 `outputs/research_v2_r0_r1a/20261223T144428Z/`，设备 `st_dev 2048 /home/user/hdd`，权限 775；独立研究根，不在旧数据根 `dataset_v2_plan_e/` 下；NVMe 新增 0） |
| 数据 | NC train 2008–2017 **14,612**（每相位 3,653；D5 运行 `20261221b` 终态 NC_READY）；2021 validation **1,460**（每相位 365）；R0.2 固定 8 个 2020 周期；2022/2023 仅元数据（2023 SEALED） |
| 设备 / 并行 | 仅物理 GPU 2 或 3，单卡串行，`CUDA_VISIBLE_DEVICES` 钉索引或 UUID、进程内 `cuda:0`；GPU 0/1 禁用；≤4 CPU worker；MemoryHigh ≤48 GiB；HDD 峰值 ≤20 GiB；预算 36 GPU·h（R0 ≤2 / R1a ≤34） |
| 状态机 | `PREREGISTERED → R0_PASS/READY_FOR_R1A → R1a.0_PASS → A0_s42 → [optional_A1_s42] → A*_s43 → R1A_CANDIDATE_PASS | MANUAL_REVIEW | INCONCLUSIVE | BLOCKED` |
| 当前状态 | **R0_PASS / READY_FOR_R1A（2026-12-24 01:40）**；见 §9 进度表 |

## 0. 阅读指引

本记录按门禁顺序追加：每个门禁一节，给出命令、证据路径、结果与裁决；小表同步到 [`research_v2_r0_r1a_tables/`](research_v2_r0_r1a_tables/)（`INDEX.json` 记录 HDD 来源路径与 sha256），大文件、checkpoint 与完整日志留 HDD。本记录只写"做了什么、看到什么"；科学叙述与最终裁决见同目录的 Arches 泛化与冻结报告（R1a 完成后撰写）。

## 1. R0.0 ｜ 封存、输入合同与预注册（2026-12-23 22:49–22:51 CST）

**命令**：`.venv/bin/python scripts/research_v2_r0_prereg.py`（元数据读取；`numpy.load` / `xarray.open_dataset` / 数值后缀 `Path.read_bytes` 全部替换为守卫，触发即失败）。

**version_audit.json**（`R0.0.1`）：
- READY_FOR_D5 第 20 次签名 `1b6ffde3be94e34f…` = `release/release.json` 字段 = `require_ready()` 复核；流水线代码 sha 当前 `772b4ae07e0051b1…` = 放行记录绑定值（D5 代码未改）。
- 终态 NC_READY：`freeze/NC_status.json` status `NC_READY`、`reload_ok true`、无 pending、`NC_READY.json` 与之逐字段相同、`nc_terminal` 为真；冻结绑定放行签名 `c46743745f7461a1…`；14,612 样本 / 每相位 3,653 / ID 唯一 / 跨月帧连续；**120 份月清单文件 sha 全部与冻结记录一致**，清单 ID 集合与可信日历 nc_train 精确相等（ID sha `e895bfdb…`）。
- 统计文件 sha：`state_stats.json` `f5c5902a…`、`loss_weights.json` `78468c70…`（与计划及冻结记录一致）；fit 年份 2008–2017、14,612 周期、82 通道、10 组权重。
- 2023 封存链：原 `SEALED.json` `bbdf609c…`；作废前序 `SEALED_superseded_1_…` `bde3d1f4…`；后继 `seal_successor_v1.json` `c6e501d6…`；`closeout/CURRENT.json` 指向后继且前序 sha = 原封存；`OPEN` 不存在；`prep_permit` = sealed / closed；2023 数值读取 **0**。
- 旧 supervisor：`systemctl --user list-units plan_e*` 为空，无 D5 进程；D5 账本 GPU 累计 14.65 h（只读记录）。

**calendar_audit.json**（`R0.0.2`）：可信日历签名 `ab543db6…` 复算一致（26,300 周期）；活动视图签名 `45eba715…`（23,376；nc_train 14,612 / da_train 4,384 / validation 1,460 / historical 1,460 / primary_test 1,460）；2008–2017 与 2021 每日四相位完整（3,653 / 365 天）；**2021 的 1,460 ID 与 V1.0.1 冻结 val 逐条相等**，V1 sha 按 `freeze.py` 公式复算 = `bc7d361f…`；2018–2020 assembled 清单（sha `a9ba025a…`，与 D4.2b 记录一致）精确包含 4,384 个日历 ID；2022/2023 数值访问 0。

**两张八行表**：`calendar_a_time_availability.csv`（表 A，时间可用性元数据）、`calendar_b_writeback.csv`（表 B，写回样本）。表 A 审计结论（依据 ECMWF ERA5 文档与 Hersbach et al. 2020 §2.2：ERA5 4D-Var 为 12 小时窗 09–21Z 与 21–09Z）：目标场 t 的同化窗在 t 后 **+9 h（00/12Z）或 +3 h（06/18Z）** 关闭；背景的 t−6h 输入帧其同化窗相对 t 的关闭时刻为 **−3 h（00/12Z 周期）或 +3 h（06/18Z 周期）**——即计划要求特别审计的"06/18Z 的 ERA5 t−6 同化窗晚于 t"**成立**（4/4 个 06/18Z 行）。ERA5 实际可用时间 = UNKNOWN（最终 ERA5 滞后数月、ERA5T 约 5 天），整条链明确 **retrospective**，不冒称实时。观测窗 (t−6h, t] 与到报截止 t+30 min 仅引用日历规则，不读报文。

**aifs_lock.json**（`R0.0.3`）：checkpoint `6acedcd2…`（993,937,386 B）= 计划 = 合同；合同 `aifs_single_1_1_6h_contract.json` sha 记录；AIFS venv 现版本 torch 2.8.0+cu128 / anemoi-inference 0.6.3 / anemoi-models 0.5.0 / earthkit-regrid 0.4.0 / numpy 2.5.4 / TF32 matmul false · cudnn true，与 D4.2b 前向记录逐项相同；重网格权重矩阵（D4.2b 8 周期记录唯一，且 = E-v1 2019 校准记录）：`in_0p25_to_n320_linear 7b6bbe37…`、`out_n320_to_0p25_linear fd804ec5…`；90 输入通道顺序 = `run_aifs_background.input_channel_names()`；forcing 常量 `constants_0p25.npy.zst` sha 记录；R0.2 所需 16 个 2020 帧全部在位（HDD `data/aifs/aifs_inputs/2020/`，各约 205 MB；D4.2b 前向记录已载其 sha，R0.2 前向时复核）。

**protocol.json**（sha `a29e3e19ea377cfb…`）与 **preregistration.json**：计划路径/提交/内容 sha、基线、git HEAD、D5 运行根与全部数据/门禁签名、两表、种子（A0 42 / A1 42 / A* 43）、结构与配方、阈值、bootstrap、预算、验收门、状态机、作业与恢复策略、AI 辅助披露方式。数值打开守卫触发 **0** 次。首次运行因 AIFS 锁定项读取了不存在的校准记录路径而 `ok=false`（`weight_matrices` 为空），修正为 D4.2b 前向记录后通过——账本保留了三次记录（append-only），数值证据未受影响。

裁决：**R0.0 预注册完成**（`PREREGISTERED`）。预注册在新增校验 / 数值运行 / 训练之前提交。

## 2. R0.1 ｜ 研究读取门禁与统计适配（2026-12-23 23:00 → 12-24 00:47 CST）

**实现**（提交 `a5f9680`，在新增数值运行之前）：`src/offgrid_da/research_v2/{binding,loader,stats,metrics}.py`。`ResearchBinding` 是本轮唯一新增的受控数值读取入口，复用 D5 可信日历 / 规范路径 / 已发布清单 / 终态 NC 加载器，D5 代码、`PURPOSES`、签名均未改动。用途：`research_nc_fit`（仅 2008–2017 背景 + ERA5，经终态 `nc_fit` 绑定；目标分片按 D5 `era5/sha.json` 签名核验）、`research_nc_val`（仅 2021，V1.0.1 冻结组装清单 ↔ 可信日历逐条联查，每文件 sha 核验；eval-only）、`research_r0_native`（§4 八个 2020 周期的 t−12h/t−6h 输入帧——sha 与 D4.2b 前向记录逐帧核对、checkpoint、常量 forcing、V1 组装背景作诊断）、`research_metadata`（仅签名日历与已发布 JSON/CSV/日志）、`research_da`（本轮无数值权限，仅清单审计）。**2022/2023/2024+ 的拒绝来自 ID 字符串本身（`SealedYearError`），先于任何日历查找、路径解析与 I/O**；伪造 Bound 按其自身 ID、purpose、role 与规范路径复核；验证样本进入训练批次在任何 optimizer step 之前被拒（`EvalOnlyError`）；数据集接口只接受索引。统计边界：十年 `state_stats`/`loss_weights`（文件 sha = 计划冻结值；10 组各 0.1 的不变量按训练背景归一化 MSE 复算；D5 流水线代码签名 = 放行记录）是新流程**唯一**的归一化与权重；旧 2018–2020 规范与 da_09 统计标记为 reference-only 且被配置扫描拒绝；静态 8 字段沿用冻结张量（npz sha `42db6378…`、Phase 1A 逐字段规范化 sha 复现）。ERA5 分片签名核验：每个分片按研究运行全量哈希一次（限速 ≤45 MiB/s）并绑定 (bytes, mtime_ns)，之后仅 stat 比对；2021 分片无 D5 记录，按 §3 对准许的非封存文件计算一次并登记。

**测试**（`tests/test_research_v2.py`，`r0/pytest_r01_summary.json`）：19/19 通过——未知用途/非法 kind、伪造与不一致 ID、篡改日历角色的签名拒绝、跨角色（验证混入训练在 optimizer 前拒绝）、错 sha/坏内容/错 valid、未发布/路径逃逸/规范路径符号链接、假 Bound/清单变更后的陈旧 Bound、非终态或被编辑的 NC_READY 与统计、旧统计引用扫描、静态张量与评分恒等式、R0 原生绑定使用 D4.2b 帧 sha 与白名单、写回链（零增量逐位不变含 −0.0、常数守恒、单变量单层）、训练器组件（EMA、DropPath、样本顺序、fit-192、汇总评分、门禁与 bootstrap）。所有合成根写入显式传入根，并断言真实旧根无写入。

**真实根访问矩阵**（`r0/access_scope.json`，入口预检、opener 守卫）：**184/184 通过，opener 0 次**——99 `SealedYearError`（五个新用途 × 合法 kind × 2022/2023/2024–2026 ID）、2 `SealedError`（旧 `prep2023` 入口对 2023）、66 `RoleError`（跨角色/非法 kind/观测类 kind/2018–2020 与 2021 对 fit、2020 非白名单周期对 R0）、7 `PathError`（旧 D5 用途对 2024+：不在活动日历）、10 项正例解析（2008 经 fit、2021 经 val、8 个 2020 周期帧经 R0）。各用途可达周期：fit 14,612 / val 1,460 / R0 1,464（白名单进一步限 8）/ metadata 23,376 / da 4,384（无数值）。

**96 样本物理对账**（`r0/reconciliation_96.json`，提交 `a5f9680` 后运行）：ID 先锁定（`reconciliation_96_selection.json`，每 split 每相位 12 个、按 (相位×季节) 分层 × 3、确定性哈希序，训练 split 每层三个不同年份；选择 sha 记录后才首次读取）；48 训练 + 48 验证；训练年份 2008–2017 全覆盖；四季各 24。直接路径（训练：`plan_e.compare.load_state` + `plan_e.era5.target`；验证：`dataset_v1.io.read_background/read_target` 即 Phase 1A/V1.0.1 路径）与适配器：**背景 96/96、目标 96/96、归一化数组 96/96 逐位相等**；通道布局（surface 4 + 变量主序 78）逐位一致；分母 = cos-lat 18,333.60/周期；物理量程合理（z_500 47,042–58,315 m²/s²、t_500 224–273 K、q_850 1.1e-6–1.5e-2、w_500 ±1.4 Pa/s、msl 95.3–103.6 kPa、t2m 227–311 K）；归一化往返在归一化域 ≤ 1 float32 ULP（最差通道 u_150，物理最大偏差 2.4e-4）；35 个 ERA5 分片完成签名核验（31 训练分片全量哈希 = D5 记录；4 个 2021 分片首次计算并登记）。

**事故与修正**（append-only 账本保留全部记录）：(a) 首次运行在往返检查处停止——对 z_1000 等均值 736、σ 1080 而物理值接近 0（±20 m²/s²）的通道，float32 归一化表示的物理分辨率为 ULP(xn)·σ ≈ 6e-5 m²/s²（≈6 mm 位势），1e-6 绝对容差不可能满足；这是 float32 归一化的表示精度属性而非数据缺陷（D5 自身检查在 float64 中进行故通过）。判据改为归一化域 ≤ 1 ULP 并在证据中同时报告物理最大偏差。(b) 分片账本写入者的丢失更新缺陷（验证绑定实例覆盖训练实例记录）→ 改为写前合并；31 个训练分片再次限速哈希一次（两轮合计约 78 min CPU/HDD，无 GPU）。(c) 量程合理性检查的通道索引笔误（z_600 误作 z_500）→ 改为按通道名查找。以上均不改变科学协议。

**裁决：R0.1 通过。**


## 3. R0.2 ｜ 固定八周期 AIFS 原生写回冒烟（2026-12-24 00:45 → 01:15 CST）

**实现**（提交 `35023b6`）：`src/offgrid_da/research_v2/writeback.py`（准备 / 调用 / 分析）与 `scripts/research_v2_r0_writeback_aifs.py`（AIFS venv 工作进程）。每周期：输入帧 [t−12h, t−6h] 经 `research_r0_native`（sha 与 D4.2b 逐帧核对后解码）→ 0.25°→N320 线性（生产权重矩阵 `7b6bbe37…`/`fd804ec5…`）→ AIFS-single-1.1 +6h（bf16 autocast 生产补丁、chunk 32）→ **native xb(t)：全部 90 个预报变量（N320）**→ 生产下采样到 1.5°。续推态 = {90 变量: [真实 ARCO t−6h（N320）, xb(t) native]} + 常量，**init = t**，+6h → 有效 t+6h；六条：F0、Frep（同进程）、Frestart（序列化状态、新进程、sha 核对）、Fzero（走正式增量映射链：1.5° 增量 → 经度周期/纬度边缘钳位双线性到 0.25° → 同一 0.25°→N320 矩阵 → 仅加到当前帧；精确为零的增量不触碰数组，−0.0 逐位保留）、Fsurf（t2m 全 1.5° 网格 +0.5 K）、Fupper（t@500 +0.5 K）。不读 t 或 t+6h 的 ERA5，不读观测，不做 >6h 预报。旧 `writeback_check.py` 未运行，仅逐字复用其双线性步骤。

**结果**（`r0/writeback/writeback_summary.json`，`writeback_cycles.csv`、`writeback_identity.csv`、`replay_noise.csv`，逐周期 `analysis/`）：**8/8 PASS**（GPU 3，UUID 钉卡；R0 累计 0.153 GPU·h 含首次尝试）。
- **身份**：xb(t) 1.5° 对 V1 组装背景（2020 生产归档）与 D4.2b A0（同输入同 venv）均身份项全部精确、**E-v2 主判据 0 超限、0 报警**；2t：bias ≤ 7e-5 K、RMSE ≈ 0.0019 K、|Δ|P99 ≈ 0.007 K、abs_max ≤ 0.032 K。
- **零路径续推噪声**（E-v2 主判据范围内，非 INCONCLUSIVE）：F0–Frep / F0–Frestart / F0–Fzero 三对 8 周期全部 0 主判据超限、0 报警；2t RMSE 0.00182–0.00195 K、abs_max ≤ 0.056 K。
- **写回不变量**：Fzero 写前写后 native 当前帧全部数组、t−6h 帧、常量、日期**逐位相同**；Fsurf 仅 `2t` 当前帧改变、Fupper 仅 `t_500` 当前帧改变，其他数组逐位不变；常数增量写前误差 0.0（双线性常数精确守恒）、写后最大误差 1.53e-5 = **0.5 × (2 × 本地 float32 ULP)**，542,080 点全部改变；重启状态 sha 相同；所有输出有限 82 通道、形状 121×240、有效时刻 t+6h、经度接缝无越界跳变、极区行有限。
- **响应**：Fsurf 的 2t +6h 响应 RMSE 0.138–0.187 K，对应该周期零路径最大 RMSE 0.00175–0.00195 K，比值 **73–98×**；Fupper 的 t_500 响应 0.319–0.326 K，噪声 ≤ 0.00169 K，**190–205×**；全 82 通道响应已记录。
- 耗时：xb 构造前向 4.8 s（含模型加载），续推 0.70–0.77 s/条，新进程重启 4.8–4.9 s。

**事故**：(1)–(3) 三个驱动侧代码崩溃（双线性插值输入秩、账本键名、sed 括号），均发生在任何周期完成分析之前；(4) **首次尝试续推态 init 日期误写为 t−6h**（输出有效时刻为 t 而非 t+6h）——被有效性检查（有效时刻 == t+6h）捕获，其全部产物保留于 `attempt1_init_date_bug/`；复用 sha 核对过的 native xb(t) 以 init=t 重跑续推（**工程复测 #1**，协议不变）。判定：R0.2 PASS 8/8，未以平均掩盖任何周期。

**裁决：R0.2 通过。**


## 4. R0.3 ｜ 预检与 R0_PASS（2026-12-24 01:16 → 01:40 CST）

**真实数据预检**（`scripts/research_v2_r0_preflight.py`，GPU 3，4 s，`r0/preflight.json`）：零输出头恒等（analysis == xb 精确、增量全零）；形状 [1,82,121,240]，参数 4,209,880 = 冻结值；经度周期：按两个窗口尺度的公倍数（fine 8 patch、coarse 10 patch → 40 patch = 80 列，Phase 1A 约定）平移后增量逐点相同（最大差 0.0）；极区行有限且裁剪正确；归一化往返（真实 2008-01-15 对）背景与目标 ≤ 0.998 ULP；误差汇总：两对真实样本的汇总 SSE 与逐周期之和相对差 2.9e-16，评分恒等 0；一步训练：损失 1.1711 有限、梯度范数 3.18、全部参数梯度有限且无缺失，非头部参数首步仅按 AdamW 解耦权重衰减变化、EMA 为 float32 公式，第二步反向后静态（地面嵌入）路径梯度非零；EMA 精确重载；DropPath 36 个残差分支中 32 个速率 >0（0→0.10 线性），强制丢弃一个分支使训练态输出变化 0.045，eval 态恒等；验证样本在训练批次被拒；签名加载器通过。预检判据的四处设计修正（均记录于日志）：平移量 16→80 列、首步上游梯度必为零（零头）→ 改在第二步检查、AdamW 首步非头部变化 = 权重衰减、DropPath 检查改为确定性强制丢弃。

**离线完整回归**（`scripts/research_v2_regression.py --label pytest_r0`，`-m 'not slow and not requires_gcs'`，GPU 3 钉卡，tmux，644 s）：**456 通过 / 0 失败 / 1 跳过 / 43 取消选择**；跳过项 `test_device_guard_accepts_single_allowed_card`（钉定的卡被回归自身占用，不计为通过）；43 项 slow/requires_gcs 未运行；其中 research_v2 19、D5.3b 专项 17、plan_e 77（含 D5.3b 修复回归）；模型级检查（窗口往返、极区隔离、注意力与稠密参考一致、经度平移等变、激活检查点数值恒等、中断恢复一致）均在 plan_e/phase1a 测试中通过。

**汇总**（`r0/r0_rollup.json`）：preregistration ✓ / access_scope 184/184 opener 0 ✓ / R0.1 测试 19/19 ✓ / 96 样本对账 ✓ / 写回 8/8 ✓ / 预检 ✓ / 回归 ✓ / **2023 原 SEALED `bbdf609c…`、后继 `c6e501d6…`、`state_stats`/`loss_weights` 文件 sha 与预注册一致** ✓ / R0 GPU 0.338 GPU·h ≤ 2 ✓；HDD 研究根 1.9 GiB ≤ 20（剪除 400 MB 续推状态文件与首次尝试大数组后；保留 8×195 MB native xb(t)、1.5° 输出与小表）✓；NVMe 0。

**裁决：R0_PASS / READY_FOR_R1A**（状态已置；不修改旧 READY_FOR_D5，非 READY_FOR_D6）。


## 5. R1a.0 ｜ 试运行、资源门与旧 A 参照

（待填）

## 6. R1a.1–R1a.2 ｜ 正式训练矩阵

（待填）

## 7. R1a.3 ｜ 评价、门禁与候选冻结

（待填）

## 8. 资源账本与现场作业

| 项 | 值 |
|---|---|
| GPU·h（R0 / R1a / 合计） | 0.338 / 0 / 0.338（截至 R0.3；预算 R0 ≤ 2、总计 ≤ 36） |
| HDD 新增 | 研究根 1.9 GiB（峰值曾达 15 GiB，剪除后；上限 20） |
| NVMe 新增 | 0 |
| 2022 / 2023 数值读取 | 0 / 0（SEALED、superseded、后继证书、CURRENT 字节与 sha 未动） |
| DA / 预报技巧评分 | 0 / 0 |
| tmux 会话 | `r2_r01_access`（CPU/HDD）、`r2_r02_wb`（GPU 3）、`r2_r03`/`r2_r03b`（GPU 3）均已结束并清理 |

## 9. 进度表

| 门禁 | 状态 | 时间 (CST) | 证据 |
|---|---|---|---|
| R0.0 预注册 | ✅ 完成（`PREREGISTERED`） | 2026-12-23 22:51 | `prereg/`（HDD）；小表 `research_v2_r0_r1a_tables/prereg/` |
| R0.1 门禁与对账 | ✅ 通过（矩阵 184/184、opener 0；测试 19/19；96/96 逐位相等；35 分片签名） | 2026-12-24 00:47 | `r0/access_scope.json`、`pytest_r01_summary.json`、`reconciliation_96*.json/csv`；小表 `r0/` |
| R0.2 写回冒烟 | ✅ 8/8 PASS（身份 0 超限；零路径 0 超限；不变量；响应 73–205×） | 2026-12-24 01:15 | `r0/writeback/`；小表 `r0/writeback/` |
| R0.3 预检 + 回归 | ✅ R0_PASS / READY_FOR_R1A（预检全过；回归 456/0/1；封存与统计 sha 不变） | 2026-12-24 01:40 | `r0/preflight.json`、`logs/pytest_r0_summary.json`、`r0/r0_rollup.json` |
