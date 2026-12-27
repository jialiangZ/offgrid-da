# research_v2_r1b_fix · 运行记录（S43_CONFIRMATION：seed 43 配对复验 + 双种子完整七指标评价）

| 项 | 值 |
|---|---|
| 实验 ID / 子阶段 | `research_v2_r1b_fix` / `S43_CONFIRMATION`（运行 ID **`20261227T021518Z`**；独立 HDD 根 `…/data/research_v2_r1b_fix/20261227T021518Z/`） |
| 授权 | 用户 2026-12-26 交办：严格按 [`docs/RESEARCH_V2_R1BFix_S43_CONFIRMATION_PLAN.md`](../RESEARCH_V2_R1BFix_S43_CONFIRMATION_PLAN.md)（`78b92db` / 索引 `f3e0277`；内容 sha `8240a84e…`）执行 P0→P1→P2→P3；仅验证复用 META_s43 并完整训练 REAL_s43_fix，对 s42/s43 全量评分、补齐真实 WS10、七类物理 RMSE、留出站与联合配对 CI；新增总预算 ≤ 6 GPU·h；禁止 R2/AIFS 预报、重训 NC、解封 2023 |
| 基线 / 同步 | 同步 `dd92fa6 → f3e0277`（快进 2 提交）；P0 首个代码提交 `b2500c2`；正式训练与两次评分执行树 **`50b2ad1`**（门禁 PASS `20261227T025236Z_50b2ad1`，sha `fe221d0e…`）；后评分仅 CPU `decide`/报告修正重绑至 **`70f04c3`**（最终门禁 PASS `20261227T065919Z_70f04c3`，sha `42dc6699…`） |
| 记录日期 / 运行区间 | **2026-12-27**（P0 10:15 CST → P1 10:19–10:45 → P2 10:54:21–14:39:41 → P3 评分 14:39:50–14:44:02 → 裁决 15:02:22） |
| 状态 | **`R1BFIX_DUAL_DEV_PASS`**（`s43/p3/decision.json` sha `a5a3c280…`；`s43/p3/candidate_manifest.json` sha `c5085ad3…`） |
| 预算 | 新增 **15,838.0 GPU·s = 4.399 h ≤ 21,600 s（6 h）**；历史 15,200.7 s 单列；跨轮累计 **31,038.7 s ≤ 36,800.7 s**；HDD 3.68 GiB ≤ 5 GiB；GPU 仅 3 与 2（各一钉卡进程） |

## 1. P0｜预注册与接线（CPU）

- 新运行根 `20261227T021518Z`（`OFFGRID_DA_R1B_RUN_ID`，与 rev6 的 `20261225T072101Z`、旧 R1b 的 `20261225T182136Z` 完全分离）；`s43/prereg.json` sha `28fc7f8d…`；state 历史记录所有重注册（见 §5）。
- 拒绝旧入口：在**新 run** 上调用 `common.resume_authorization()` / `research_v2_r1b_fix_train.precheck()` / `research_v2_r1b_fix_score.f3_precheck()` 均 `PermissionError`（无 `resume_authorization.json`；**不扩展 rev6 decision-only 授权**；旧 run 的 state/授权/账本只读不改）。`test_research_v2_r1b_fix_s43.py` 固定计划 SHA 与预算常数；旧 rev6 功能未改。
- 锚点（完整 SHA256，`s43/prereg.json.anchors`，全部 `true`）：s42 A0 `8bfdb03a…`、META `d10edc7b…`、REAL_fix `37be17c8…`/`a555fe75…`/选中记录 `01cc529a…`、`f3/final_s42*`/`decision a4384097…`/`heldout 7c1d90ae…`、WB2 补表 3 件、`obs_stats_s42` 内容 `f17ca2d6…`/ids `b2cb39d8…`；s43 A0 `5aa38cd5…`、旧 META EMA best `d0ee72ad…`/RAW last `0721c73b…`/选中记录 `42564a6e…`/result `3fe558f4…`/epochs `1b7c24ed…`、旧 `b4/final_s43.jsonl 90edd3d5…`（**旧 buggy REAL 行 `INVALIDATED_BY_UNIT_BUG` 仅忽略，不作参照**）、旧 `heldout_s43 94c3510b…`、`obs_stats_s43` 文件字节复制到新 run `b1/`、内容 `6e33609d…`/ids `b2cb39d8…`；冻结 `stations.csv 74ae9963…`。s43 初值 `0dcc6b9dc975af36f7479e15b21e0d824b3220665c9797c20e61432a63cba01b`；NC 计划记录 0.9144394647229878（实算逐位）。
- 接线：新库 `src/offgrid_da/research_v2/r1b/s43.py` + 入口 `scripts/research_v2_r1b_fix_s43.py`（共享已验证的 `Trainer/System/evaluate/ObsIncrement/Binding` 与 `wb2.py`；语义不变，只加 seed 参数化、WS10 统计、双种子评价与联合裁决）；契约测试 `tests/test_research_v2_r1b_fix_s43.py`（7 项：计划/预算/锚点、seed 绑定反例、WS10 用逐格速度 SSE 非分量、联合收益=两种子收益均值非拼接、双种子对齐拒绝、`decide_core` 解析全链路覆盖 5 种双裁决分支 + §5.1 分支、缺 WS10 拒绝与方向固定）；`wb2.py` 增 1-D speed-SSE 收益路径与 `headline_gains(extra_sse=…)`。账本 area 新增 `substage.s43_confirmation`。

## 2. P1｜真实 GPU 路径验证与 META_s43 复用

| 步骤 | 结果 | 证据（新 run `s43/p1/` 与小表副本） |
|---|---|---|
| `stats-xc`（GPU 3，51.8 s） | s43 A0 对 288 固定统计周期的 xc dump 无损 float32；`a0_sha256 == 5aa38cd5…` | `xc_dump_s43.json`、`xc_s43_stats288.npy`（HDD 2.74 GB） |
| `stats-cpu`（CPU） | (a) B1 numpy 路径对锁定 `obs_stats_s43` **逐位**（内容 sha `6e33609d…` 复现）；(b) 独立 float64 算子路径 10 个源×变量均值/方差 **max_abs_diff 全 0.0**（rtol/atol 1e-6 全过） | `obs_stats_replay_s43.json` |
| `sens`（GPU 3，609.6 s，含冷 HDD 读） | 8 个 train smoke id：REAL 对有效观测响应、META 逐位不变且梯度逐位不变、3 步后 ∂L/∂y 全非零且编码器梯度非零、A0 未改；seed 绑定：init = s43 初值、s42 统计/检查点被拒 | `sensitivity_s43.json` |
| `replay`（GPU 3，848.7+118.9+117.8 s） | 旧 META_s43 best `d0ee72ad…` + s43 A0/统计：pinned-vs-fixed 16 smoke id 的 forward/h_norm/grads/3 步优化轨迹**逐位**、init 相等；**完整 2021 1,460 周期重放**：逐周期 SSE max_rel **0.0**、NC max_rel **0.0**、分层逐位、score `0.9131270535797387` == 旧记录、NC `0.9144394647229878` == 计划、BG 一致；旧配置 recipe 字段全部匹配；留出计数/报告等权 RMSE 与旧 `b4/heldout_s43.json` 一致（真 gid 1,084 站/T2M 1,083、4,549 context ⊆ 4,748、0 重叠/角色异常/别名、无 −1 gid，5,460,621 条留出记录，1 周期无留出）；**`META_REUSE_VERIFIED`** | `meta_reuse_s43.json`（sha `347cce63…`）、`meta_reuse_s43_heldout.json`、`replay_partial_s43/` |
| `smoke`（GPU 3，66.0 s + 失败尝试估计 75 s） | 训练路径：8 步 + 精确恢复至 12 步 = 不中断 12 步的 u/EMA 参数 **逐位**；best/last 存在；评分路径：3 周期全 6 臂 + 留出 gid + 分层 + **真实 WS10** + 两路径 headline 消费（`WS10 → COMPUTED`）；试验权重，明确非正式结果 | `smoke/smoke.json` |
| `close-p1`（CPU） | 全部 11 项检查 true → **`S43_READY_FOR_TRAINING`**；投影：训练 13,885.6 s（s42 实测×1.15）+ 评分 820.8 s，符合余额 | `ready.json` |
| 门禁 | `consistency_check.py --diff f3e0277` + 4 份 pinned-GPU 证据 → **PASS** `20261227T025236Z_50b2ad1`（sha `fe221d0e…`，46 测试 0/0/0，3 领域）；`--require-record --for-gpu-run` PASS；写入新授权 `s43/authorization.json` | `logs/consistency_gate*.log` |

## 3. P2｜正式训练 REAL_s43_fix（GPU 3，`launch_guarded.py --gpu 3`）

- 命令：`launch_guarded.py --id s43_train_20261227T021518Z --gpu 3 -- .venv/bin/python scripts/research_v2_r1b_fix_s43.py train --workers 4`（tmux `s43_train`，日志 `outputs/research_v2_r1b_fix_s43_logs/train.log`）。
- 合同核验：A0 s43 `5aa38cd5…`、obs_stats_s43 `6e33609d…`、初值 `0dcc6b9d…`（= 旧 META_s43/REAL_s43 u_init）、`innovation_contract=unit_correct_v1`、签名一致；10 个 epoch 的 `order_sha256` 与旧 s43 META **逐位相同**（共同 shuffle/order）；batch 1、43,840 更新、AdamW 3e-4 / wd .01 / betas (.9,.999) / eps 1e-8 / clip 1.0、warmup 500 → cosine floor 0.05、EMA .999、FP32/TF32 off/deterministic、只更新 U（385,204 参数）、冻结 A0 不变（持有者断言）。
- 耗时（账本）：startup 299.7 s（含新 run 根首次 ERA5 分片内容哈希记账 2018–2020，13.9 GB HDD 读，一次性）+ train-segment 11,808.7 s（train 10,506.6 s + data_wait 2,277.9 s——epoch 0 冷读 HDD，1–9 epoch 页缓存命中）+ 10 次 epoch 验证 1,225.9 s + final checks 122.3 s = **13,456.6 s**；peak GPU 7,311 MiB；wall 10:54:21 → 14:39:41。
- 2021 验证曲线（EMA，完整 1,460 周期）：step0 0.9144394647（= NC）→ 4384 **0.9135717758** → 8768 **0.9119233785** → 13152 **0.9115694057** → 17536 **0.9113888062** → 21920 **0.9112181716** → 26304 **0.9110934085** → 30688 **0.9109982859** → 35072 **0.9109428885** → 39456 **0.9108980630** → 43840 **0.9108717804**（**best = final**，单调改善 11 点）；训练 loss 0.82945 → 0.82400。旧 META_s43 0.9131270536 / s42 REAL 0.9111819306。
- 终检：`selected_matches_recorded_best` ✓（重评 0.9108717804039126）、best 重载有限、空观测 NC 恒等（逐位）、A0 不变、`ok=true`；输出 `best.pt` sha **`36100b80ec94cdaf1563c68931e9c16c29e544634a8b308cf424a862ab4d1006`**、`last.pt` sha **`75214adb714bfe6b2b51ee143b33153feae250ee5a5fe6d6dba3abd44cf7685c`**、`per_cycle_val_selected.jsonl` sha `dd666a92…`；`result.json` sha `17eab3e2…`；训练代码签名 `research_code_sha256 534b1c01…`（树 `50b2ad1`）。状态 `S43_TRAINED`。

## 4. P3｜双种子全量评分、真实 WS10、联合裁决

### 4.1 评分（两次正式 `launch_guarded.py --gpu 2|3`，并行；244.4 s / 249.2 s）
- 同一入口 6 臂（BG、NC、META_ema、META_raw、REAL_ema、REAL_raw）× 1,460 周期 × 82 通道 + **逐格点 WS10**（`sse_extra.ws10` / `physical_rmse_extra.ws10`，由物理 U/V 场先求模长再平方误差）+ 分层 + 邻域 + 机制 + 留出站（真 gid）。
- s42（`s43/p3/s42`）：锚点全过——`six_channel_rmse_matches_old_f3`、`J_matches_old_f3`、**6 臂逐周期 SSE 逐位**（max_rel 0.0）、抽样分层逐位、WB2 六指标与 WV850 与已存表一致（1e-12）、留出计数/RMSE 与旧一致；`repro META_ema/REAL_ema/nc` 全 bitwise；**WS10 首次补算**：NC 0.31980、META 0.31923、REAL 0.31926 m/s。
- s43（`s43/p3/s43`）：锚点全过——NC/META_ema/META_raw/BG 逐周期 SSE 与旧 `b4/final_s43.jsonl` **逐位**（max_rel 0.0）、NC 与旧选中记录 `sse_nc` 逐位、J nc/meta/bg 与旧一致、留出计数/RMSE 与旧（非 REAL 行）一致；`repro` 全 bitwise（新 REAL_ema/RAW 对 `f2/REAL_s43_fix/per_cycle_val_selected.jsonl`）；WS10：NC 0.31977、META 0.31921、REAL 0.31914 m/s。
- 两路径一致性（摘要累计 SSE vs 逐周期重池化，含 WS10）：7 指标 × 6 臂最大相对差 ≤ 3.7e-15。

### 4.2 裁决（`decide`，CPU，formal；15:02:22）
- s42 锚点复现：J 与 7d/3d/14d/Bonferroni 共 14 个区间对旧 `bootstrap_summary.json` 最大绝对差 **0.0**（`ok=true`）。
- 主评价 J（越低越好）：见最终报告 §2。**s43 单种子 §5.1 门：`R1BFIX_PASS`**（REAL vs META +0.2470% [0.2410, 0.2531] ≥ 0.01% 且 CI 下界 > 0；REAL vs NC +0.3902% [0.3822, 0.3982]；保护、留出、稳定性、无复核标记全部通过）；s42 重算 = `R1BFIX_PASS`（与历史一致）。
- 联合 H1（两 seed 在各自主池 SSE 上重算收益、共享同一日期块后取算术平均）：REAL vs META **+0.2283% [0.2222, 0.2346]**（Bonferroni 97.5% [0.2213, 0.2355]，Holm p = 0，frac ≤ 0 = 0）；REAL vs NC **+0.3836% [0.3756, 0.3916]**（Bonferroni [0.3744, 0.3928]）；3 日 / 14 日块一致。
- 保护（REAL vs 本 seed NC）：两 seed 地表全部改善（T2M −3.20% / −3.20%，U10 −0.15% / −0.16%，V10 −0.07% / −0.08%，MSLP −0.20% / −0.26% ≤ 0.5%）；海洋 06/18Z U/V10 +0.10% / +0.12% / −0.05% / −0.07% ≤ 1%；10 组与相邻层均无 > 1% 复核标记；82 通道最差 q_50 +0.02% / +0.02%，最好 2t −3.20%；w_1000 +0.014% / +0.019%；无通道 > 1%。
- 稳定性：两 seed best = final（step 43,840），last-vs-best 0.0%，末两间隔改善 0.0031% / 0.0029% < 0.1%，无风险标记。
- 留出真站（报告等权 1,323,833 条 T2M / 1,083 站；站等权）：s42 T2M 2.25501 vs NC 2.27844 / META 2.28032（+1.03% / +1.11%，7 日 CI 均 > 0）；s43 T2M 2.25362 vs NC 2.27946 / META 2.28066（+1.13% / +1.19%）；站等权同向；MSLP 两 seed 均改善；U10 报告等权近中性（vs META −0.005% / −0.012%），V10 近中性；方向/支持/无明确反向全部满足。
- **双种子裁决：`R1BFIX_DUAL_DEV_PASS`**；写 `candidate_manifest.json`（sha `c5085ad3…`）：两个冻结 REAL（s42 `37be17c8…`、s43 `36100b80…`）与配对 frozen A0/NC、META；仅研究候选，不自动 R2。状态 `S43_DECIDED`。

## 5. 偏离、失败与工程修正（全部留痕，不改科学语义/门槛/预算/旧原件）

| # | 事件 | 处理 |
|---|---|---|
| 1 | pinned WB2 MANIFEST sha 手抄错一位导致 `prereg` 锚点失败（首跑在打印诊断时又抛 TypeError） | 修正锚点为真实 sha `f14f53f6…cc9038f…`；诊断输出 JSON 安全；记录于 commit `af737e6` |
| 2 | `write_authorization` 把 `verify_anchors` 的布尔 `ok` 当条目下标 → TypeError | commit `9d7b0af` |
| 3 | `require_authorization` 的 diagnostic 分支拒绝正式 phase 的预门禁调用 | commit `7d5128d`（diagnostic 调用明确不声明 PASS；正式仍 fail-closed） |
| 4 | `stats-cpu` 中 `h_s` 取值索引笔误（`h_s[:,0]`）；旧 META_s43 配置早于 `innovation_contract` 字段被误纳入检查 | commit `613f2aa`（算子路径与 F1 一致；旧配置改为锁 recipe 字段 + pinned-vs-fixed 逐位等价） |
| 5 | `replay` ok 判定把说明性字符串当布尔；`smoke` 第二个 Trainer 的 `device_guard` 计入本进程自身显存；重放从 partial 恢复时 `seconds_per_cycle` 记成重建耗时 | commits `8216f13`、`8984476`、`9900849`（`guard=False` 同进程复用；恢复 pass 记 null；close-p1 用 0.15 s/cycle 保守回退） |
| 6 | `close-p1` 首跑因 #5 投影失真写 `BLOCKED_P1`（未开始任何正式 phase） | 归档 `BLOCKED_P1` → `s43/history/`；`prereg` 可在 pre-formal 状态重写授权（commit `10c46cb`、`50b2ad1`）；state 历史保留 `S43_BLOCKED` |
| 7 | 首个 `smoke` 尝试（#5）在 tr1 8 步后崩溃，其 wall 未入账本 | 之后在账本追加 `S43-smoke-attempt1-estimate` **75.0 s**（按启动窗口估计，标注估算），预算按此计入 |
| 8 | 评分后 `decide` 汇总表达式两处 KeyError（joint headline 嵌套结构）与 heldout per-day 键笔误（`k_` 常量; 正确的逐日文件 `heldout_per_day_s*.json` 另存）及合并 CSV 缺 `seed` 列 | commits `a579601`、`101cf6c`、`65e6832`、`70f04c3`；`decide` 改为从权威逐日文件重建；每次修正均重跑 full gate 并 `authorize --rebind-code`（授权 `history` 记 3 次重绑，含原因与旧记录；scope/预算/锚点/检查点/评分输出未变） |
| 9 | 训练 epoch 0 遇冷页缓存，data_wait 2,277.9 s（总训练 13,456.6 s） | 不改数据/不缩训练；预算内完成；余 5,762 s |

## 6. 资源、边界与清理

- 账本（`s43/ledger/events.jsonl`，sha256 `405822ff…`）：P1 stats-xc 51.8 + sens 609.6 + replay 1,085.4（848.7 失败判定 + 118.9 失败 + 117.8 ok）+ smoke 66.0 + 未入账尝试估算 75.0 = 1,888.0 s；P2 训练 13,456.6 s；P3 评分 244.4 + 249.2 = 493.6 s；**合计 15,838.0 s（4.399 h）≤ 21,600 s**；`decide`/`stats-cpu`/`prereg` 为 CPU（0 GPU·s）。跨轮累计 15,200.7 + 15,838.0 = **31,038.7 s ≤ 36,800.7 s**。
- 设备：仅 GPU 3（P1 诊断、训练）与 GPU 2/3（两次评分各一）；0/1 从未占用；CPU workers ≤ 8 总计（训练 4 + 评分 4 并行）；HDD 新 run 根 3.68 GiB ≤ 5 GiB；无外部/NVMe 科学下载；无 tmux 遗留；GPU 2/3 现空闲。
- 数据边界：2018–2020 da_train 4,384 周期（训练）；2021 验证/评分 1,460；2008–2017 / 2022 / 2023 新数值读取 **0**；2023 封存链 / SEALED / successor / D5 发布件 / V1.0.1 未触碰；十年统计与冻结静态未重拟合。

## 7. 交接

`research_v2_r1b_fix` ｜ `S43_CONFIRMATION` **`R1BFIX_DUAL_DEV_PASS`**（双种子开发年配对复验；研究候选清单已写，不自动 R2）｜ 服务器 agent → **研究端**（独立复核；是否另批 R2）｜ branch `main`，训练/评分代码 `50b2ad1`，最终门禁树 `70f04c3`（一致性 `outputs/consistency/20261227T065919Z_70f04c3_PASS.json` sha `42dc6699…`），交付见本记录所属提交 ｜ 证据：HDD `…/20261227T021518Z/{s43/{p1,f2,p3,smoke},ledger,logs}`；小表 [`research_v2_r1b_fix_tables/s43_confirmation/`](research_v2_r1b_fix_tables/s43_confirmation/)（含 `MANIFEST.json`）｜ 已核实：§1–§4 ｜ 未核实：非独立年/跨种子总体 CI（2021 为两种子共同开发年，bootstrap 仅天气时间不确定性）、7 指标非预注册裁决项（描述性区间）。**STOP**：不启动 R2 / AIFS 预报 / 循环同化 / 源消融 / 重训 NC / 解封 2023。
