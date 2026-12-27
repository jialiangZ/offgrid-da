# research_v2_r2_forecast_value ｜ 运行记录（R2.0→R2.3：锁输入/预注册 → 真实 GPU 路径诊断 → 48 周期 AIFS +6h 预报价值先导 → 裁决）

| 项 | 值 |
|---|---|
| 实验 ID / 子阶段 | `research_v2_r2_forecast_value`（Research V2 R2）；运行 ID **`20261227T075200Z`**（独立 HDD 根 `/home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_forecast_value/20261227T075200Z/`；逻辑 `outputs/research_v2_r2_forecast_value/20261227T075200Z/`） |
| 授权 / 计划 | 用户 2026-12-27 交办：严格按 [`docs/RESEARCH_V2_R2_FORECAST_VALUE_PILOT_PLAN.md`](../RESEARCH_V2_R2_FORECAST_VALUE_PILOT_PLAN.md)（`d9dbce3`，索引 `a2a72a1`，内容 sha `0a3b4458…`；基准 `b495a19`）执行 R2.0→R2.3，固定 48 个 2021 周期、冻结双种子候选与 AIFS-single-1.1、原生写回、七指标+J、共享日期簇 bootstrap、η/η*、保护诊断与预注册裁决；**新增 ≤4 GPU·h（14,400 GPU·s）**，仅 GPU2/3；不重训 / FVL / DIO / 长时效 / 循环 / 2022–2023 解封 |
| 日期 / 运行区间 | 记录日期 **2026-12-27**（本地 CST；run id 编码 UTC）；R2.0 预注册 15:53:51 → 首次诊断/重跑 15:55–16:22 → 正式尝试 1 16:24–16:44（aborted）→ seam 修正后再诊断 16:45–16:51 → 正式 48 周期 **16:52–17:24** → 分析/裁决 17:25–17:26 |
| 状态 | **`R2_PILOT_POSITIVE`**（`PREREGISTERED_CRITERIA_MET`；`decision.json` sha `09c960a5…`；`final_state.json` sha `09af2c7a…`） |
| 预算 | 本 run 总 GPU **6,676.09 s = 1.85447 GPU·h ≤ 14,400 s**（余 7,723.91 s）；HDD 当前 12.27 GiB / 峰 ≤20 GiB；仅 GPU 2、3 |
| 执行代码版本 | R2.0 预注册 `a2a72a1`/`53be2dc`；R2.1 工程修正 `30fae50`→`821330a`；正式预测执行树 `821330a`（代码指纹 `993019142b92…`；门禁 `20261227T085155Z_f93fd82_PASS.json` sha `1710bbcf…`）；分析/报告树 `821330a`（仅分析脚本 DA 路径修补；最终门禁 `20261227T092710Z_821330a_PASS.json` sha `a17a06e8…`，67 测试 0/0/0） |

## 1. R2.0 预注册与输入/权限锁（CPU + 流式 SHA）

- 预注册文件：`prereg/protocol.json` sha `63aebd4a9ceb2f86327dfad5c078ee9f98e9f6f406bcbe47d1b9e0b2b545f131`；`prereg/input_lock.json` sha `8dfbf54eaf3e163e0a4604db83e4f563db06802a73acba68f829ee7a70dbf143`；`prereg/table48.csv` sha `b3ff306cdcf38406ec98a9ed01f78cb7417c9da069d142ba79e9a5d1aea21531`；`prereg/preregistration.json` sha `233b7bdd…`；候选清单 `research_v2_r1b_fix_tables/s43_confirmation/p3/candidate_manifest.json` sha `c5085ad38712734e08ad984d1769057c5d2190da3af8a44cc6b4991803fca8fc`。
- 锁定：60 个唯一 2021 AIFS 输入帧（11.57 GiB；无逐帧历史 SHA，注明 provenance 限制，以重建 `D(B)` 对归档 xb 的 E-v2 身份核验代替历史逐位输入声索）；48 个 V1 背景、144 个 context 观测视图、常量、AIFS checkpoint、双种子候选 A0/META/REAL、obs_stats、冻结静态/十年统计、4 个 ERA5 分片（只读继承 R1b-fix stat-bound SHA 账本，sha `e639adb5…`）；本轮 R2.0 数值解码调用 **0**、target/obs 数值解码 **0**。
- 首试 run `20261227T074855Z` 因阈值文件 SHA 与内容 SHA 混淆在预注册前 `BLOCKED_PREREG`；未打开任何数值/目标；保留为失败历史；修正后以本 run 重新预注册。小表副本 `research_v2_r2_forecast_value_tables/prereg/`。

## 2. R2.1 真实 GPU 路径诊断（4 周期，GPU 3）

- 固定诊断子集：`20210105T00Z`、`20210405T00Z`、`20210705T00Z`、`20211005T00Z`；run `diag/` 完成 DA（两 seed）、AIFS 主/重启（7 臂 × 2 rep + BG + BG_zero/BG_restart + 合成 +0.5 K probes）、score、自检。
- 诊断门禁（最终 `diag/diagnostic_summary.json` sha `0a871937…`，见 `r2_1/MANIFEST.json`）：`all_4_diag_cycles`、`identities_ok`、`writeback_and_zero_ok`、`restart_ok`、`score_ok`、`anchor_s43_ok`、`control_gate_ok`、`ws10_two_paths_ok`、`probe_response_ok`、`selfcheck_ok`、`budget_used_within_cap`、`projected_formal_within_remaining_with_reserve` **全 true**。`selfcheck` 92/92 通过；探针响应 `probe_response.json` 全 OK；anchor S43 lead0 逐周期 SSE/WS10 逐位等于冻结 S43 记录（NC/META/REAL 两 seed + BG seed42，WS10 max_abs_diff 0.0）；WS10 两路径交叉差 `1.82e-12`。
- 诊断重跑：初次诊断系列 1,100.06 GPU·s；seam 输出检查误报修正后按计划重做完整 4 周期诊断 319.37 GPU·s，均入账本；工程修复明细 `research_v2_r2_forecast_value_tables/engineering_fixes_r21.json`（16 项，均纯工程/数值合同对齐，未改模型、权重、候选、阈值、cohort 或统计裁决规则）。关键项：`binding._v1_manifest` 属性遮蔽、DA context view NpzFile 传递、q 少量负值记录为 anomaly 不裁剪、AIFS result lead 字段/90 输入变量读取、写回 float32 2-ULP 容差、ERA5 naive UTC、score CUDA latw→host、目标采用冻结 S43 normalized float32→torch float32 反归一化口径（raw target 最大差 0.0078125）、AIFS 启动时设备 guard 快照、selfcheck 非 cohort 例、seam 输出检查（初版 1.5×→修正为 finite poles + gross wrap >4× reference，参考排除紧邻 seam 的最后一对列；对应 9 项契约测试）。
- 门禁与 ready：`consistency_check.py --diff b495a19` 附诊断 GPU 证据 PASS `20261227T082410Z_30fae50_PASS.json` sha `4c005a75…`（66 测试），后 seam 修正后 PASS `20261227T085155Z_f93fd82_PASS.json` sha `1710bbcf…`（67 测试）；`research_v2_r2_run.py ready --record 20261227T085155Z_f93fd82_PASS.json` → `R2_READY_FOR_FORECAST`（`diag/ready.json` 与小表 `r2_1/ready.json`）。

## 3. 正式 R2.2：48 周期 DA + 原生写回 + AIFS +6h + 评分（GPU 2/3；约 32 min）

- 启动：`launch_guarded.py --id r2_formal_20261227T075200Z --gpu 3 -- .venv/bin/python -u scripts/research_v2_r2_run.py formal --record outputs/consistency/20261227T085155Z_f93fd82_PASS.json`（tmux `r2_formal`，日志 `/tmp/opencode/r2_formal.log` 与 `logs/`；重定向日志非仓库原件）。
- 首次正式尝试（16:24–16:44 CST）：完成两 seed DA；23 个周期 AIFS 主/重启完成；在周期 `20210805T18Z` BG replicate1 被旧 seam 1.5× 启发式检查拒绝（`v_850` seam 略高于全局 interior max；冻结 edge-padded downsample 自然接缝，rc=1），另一 GPU 队列进行中的 `20210505T00Z` main 随后被停止（rc=-2）；大字段移至 `formal_attempt1_aborted_seamcheck/` 并删除其中的 `.npz` 以守住 HDD 峰值 ≤20 GiB，保留运行日志/小记录与 `PRUNED_LARGE_FIELDS.json`；该尝试 GPU 1,665.51 s（25 个 main + 23 个 restart + 2 个 DA 事件）已入账本，未复用于正式结果。
- 最终正式运行（16:52:10–17:24:20 CST / 08:52–09:24 UTC）：GPU 2、3 各一单卡队列；固定日期簇→GPU：cluster 0–5→GPU2、6–11→GPU3；DA 两 seed 各 48 周期（`formal/da/s42/manifest_s42.json` / `s43`，wall 各约 20 s，候选与状态检查通过；状态/观测 144 个源视图 per seed 全 `ok`，46/48 周期记录到非裁剪 mild negative-q anomaly，最大负值约 `−6.5e−5 kg/kg`，无 gross anomaly）。
- AIFS：48 周期 ×（7 臂 × 2 rep + BG_zero + BG_restart）全部完成；每周期文档写回仅当前帧 82 投影通道、非投影 8 变量/常量/`t−6` 帧逐位不变；零路径与常数守恒逐位；每臂 `lead0_native` 为 `D(state_cur_arm)` 重建，`+6h` forward 均有效 `t+6`；`seam_pole_checks` 全部通过。日志显示全部周期 `rc=0`。
- 评分：`R2-formal-score`（GPU3，244.03 s，1,440 条 records；`records.jsonl` sha `0362cc50c881c69baa944f7da81f9ad8a8604cb0d62b01944e5948ccfc41494c`）；`score_summary.json` sha `11fffa9e…`：`ok=true`、`n_records=1440`、`anchor_s43_ok=true`（48/48 逐位，max_abs_diff 0）、`control_gate_ok=true`（144 个控制检查主阈值 0 超限；restart 4 个仅 max 报警）、`ws10_crosscheck_ok=true`（max_abs_diff `1.8189894035458565e-12`）、`target_roundtrip_max_abs=0.0078125`；`DEN_UNIT=18,333.602234672653`；`strata_den` land/ocean/high/low 见 summary。评分后删除交换用 delta npz（hash 保留于 `pruned_delta_files.json`）。
- `formal/forecast_complete.json`、`formal/run_manifest.json` sha `e7610d57…` 写入；预算 3,591.15 s（成功正式段），账本累计 6,676.09 s；state → `R2_FORECAST_COMPLETE`。

## 4. R2.3 分析、统计与裁决（CPU only）

- 命令：`OFFGRID_DA_R2_RUN_ID=20261227T075200Z .venv/bin/python -u scripts/research_v2_r2_analyze.py --scope formal --figures --out <run>/formal/analysis`（CPU；无新 GPU）。
- 分析代码发现 `da` manifest 路径兼容问题（formal 实际 `da/s{seed}/manifest_s{seed}.json`，旧分析只在 `da/manifest_s{seed}.json` 找，首次分析误报 `R2_BLOCKED GATE:engineering_ok,data_ok`，未改任何统计）；修复路径/完整度检查后重跑，`da_complete=true`，verdict **`R2_PILOT_POSITIVE`**。该修补记入 engineering fix #16；最终门禁重跑 PASS `20261227T092710Z_821330a_PASS.json`。
- 结果摘要：
  - 主项 T2M +6h：REAL vs META **+0.44586% [0.38530, 0.50269]**，η*=0.002249 pp；REAL vs NC **+0.22958% [0.17681, 0.27609]**，η*=0.001257 pp；两 seed/两 rep 全正；留一日期簇 min +0.4052% / +0.1912%，无翻转；`protection_flags` REAL=false、META=false；Holm `frac≤0` p=0。
  - 七指标/J、lead0 归档/原生、分 seed/rep、η/η*、保护、保真、机制与 bootstrap 完整表见 `formal/analysis/` 与 `r2_3/`。
- `research_v2_r2_run.py finalize --decision <run>/formal/analysis/decision.json`：state → **`R2_PILOT_POSITIVE`**；`final_state.json` sha `09af2c7a…`；账本终态事件 `R2.3-final`。

## 5. 资源、边界、事故与留痕

| 项 | 数值 / 证据 |
|---|---|
| 诊断 GPU | 初次系列 1,100.06 s + seam 重诊断 319.37 s = **1,419.43 s**（全部诊断尝试/重跑均入账） |
| 正式尝试 1（aborted seam） | **1,665.51 s**（DA 67.65 + AIFS main 1,381.25 + restart 216.61；无 score；归档 `formal_attempt1_aborted_seamcheck/`） |
| 成功正式段 | **3,591.15 s**（DA 43.88 + AIFS main 2,849.00 + restart 453.24 + score 244.03；48/48 周期） |
| **总计** | **6,676.09 s = 1.85447 h ≤ 4 h**；余 7,723.91 s；HDD 当前 12.27 GiB / 峰 20 GiB；GPU 仅 2/3 单卡各一队列，0/1 未占用；tmux 已清理 |
| 权限/封存边界 | 2018–2020 数值读取 0（仅既有冻结权重 SHA）；2008–2017 读取 0；2022/2023 读取 0；2023 封存件/SEALED/后继链未改；旧 R1b 候选与 `R1BFIX_DUAL_DEV_PASS` 未改；不重训、不 FVL/DIO、不长时效、不 cycling |
| 工程事故 | ① R2.0 首试 `074855Z` 阈值文件/内容 SHA 混淆阻断（未读数值）；② 16 项 R2.1 工程修正（见 `engineering_fixes_r21.json`）；③ 正式尝试 1 seam 启发式误报（`v_850` 自然接缝）停止并归档，加宽至 gross-wrap 判据 + 9 项 seam 测试后重诊断/重门禁/重跑；④ 分析 DA 路径定位 bug（#16）修复后重跑；⑤ 观测 q 少量负值按预设记录不裁剪（46/48 周期，每 seed，少量单元；最大约 −6.5e−5 kg/kg）。所有失败尝试 GPU 秒数均入账，未改阈值/候选/数据/裁决规则 |

## 6. 交付与交接

- 实验 ID `research_v2_r2_forecast_value` ｜ 阶段 `R2.3` ｜ 状态 **`R2_PILOT_POSITIVE`** ｜ 负责人/下一接收方：research side 完成本轮交付；**STOP**，不启动后续阶段。
- 代码/门禁：`main`；正式执行提交 `821330a`（执行指纹 `993019142b92…`；正式记录 `outputs/consistency/20261227T085155Z_f93fd82_PASS.json` sha `1710bbcf…`）；最终树最终门禁 `outputs/consistency/20261227T092710Z_821330a_PASS.json` sha `a17a06e8…`（67 测试 0/0/0）；最终报告提交见本记录所属提交与 `docs/experiment_logs/README.md` 索引行。
- 证据路径：HDD `…/data/research_v2_r2_forecast_value/20261227T075200Z/{prereg,diag,formal,ledger,logs,formal_attempt1_aborted_seamcheck}`；`formal/analysis/{decision.json,final_state.json,MANIFEST.json,headline_rmse_by_arm.csv,headline_gains.csv,bootstrap_summary.json,noise_envelope.csv,protections.json,...}`；小表副本 `docs/experiment_logs/research_v2_r2_forecast_value_tables/{prereg,r2_1,r2_3}/`（`MANIFEST.json`）；报告 `docs/experiment_logs/2026-12-27_research_v2_r2_forecast_value_48周期预报价值报告.md`。
- 已核实：预注册/输入锁/候选 SHA、诊断门、写回/零路径/重启、48 周期全部记录数、锚点逐位、WS10 两路径、控制 E2、score-noise、保护、bootstrap/裁决、预算与封存边界。未核实/限制：无 2022/2023 或独立年确认；无 >6h 时效；48 周期固定 2021 开发年共享样本，bootstrap 仅天气时间不确定性；七指标非七重同时显著结论。
- **STOP**：不启动 R3/FVL、R4/DIO、长时效、循环同化、重训、调写回系数或解封 2022/2023；不自动扩大样本。
