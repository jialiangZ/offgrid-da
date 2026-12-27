# research_v2_r2_ext ｜ 运行记录（E0→E3：48 周期 0–72h 原生自回归衰减探针）

| 项 | 值 |
|---|---|
| 实验 ID / 子阶段 | `research_v2_r2_ext`（Research V2 R2 后继诊断，不是 R3）；run ID **`20261227T145320Z`**；独立 HDD 根 `/home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_ext/20261227T145320Z/`（逻辑 `outputs/research_v2_r2_ext/20261227T145320Z/`） |
| 授权 / 计划 | 用户 2026-12-27 交办：同步 `origin/main@f36c1e3` 或兼容后续提交，严格按 [`docs/RESEARCH_V2_R2_EXT_72H_DECAY_PLAN.md`](../RESEARCH_V2_R2_EXT_72H_DECAY_PLAN.md)（`9cc26ae`，索引 `f36c1e3`，内容 sha `c7adf9a2…`；基准 `75eb392`）执行 E0→E3；新增 GPU ≤6h（21,600s）；保留未提交 `.opencode/skills/scientific-consistency-check/SKILL.md`；完成或阻断后提交推送并 STOP |
| 同步 / 工作区 | `git fetch origin` → `origin/main` 仅 2 个文档提交；用 stash 保护用户未提交 skill 修改后 `git pull --ff-only origin main` 到 `f36c1e3`，stash pop 恢复（全程未修改/暂存/提交该 skill 改动） |
| 日期 / 运行跨度 | 记录日期 **2026-12-28**；pre-registration 2026-12-27T22:57:40 CST（run id 编码 UTC 20261227T145320Z）→ E1 诊断 → 正式 attempt 1（停于 00:39）→ 锚点 v3 修正 → 正式 attempt 2（00:43–01:59 CST）→ E3/最终门禁/裁决 02:00 CST |
| 状态 | **`R2EXT_COMPLETE`**（工程/评分/诊断完成，不是长期技能通过/失败裁决）；`decision.json` sha `20757184…`，`final_state.json` sha `5100f6e9…` |
| 预算 | 新增 GPU **16,840.54 s = 4.6779 h ≤ 21,600 s（6h）**；余 4,759.5 s；HDD 当前 8.69 GiB、峰 ≤20 GiB；仅 GPU2/3（0/1 未占用）；无外部下载；tmux 已清理 |

## 1. E0 预注册与锁定（CPU，独立 run 根）

- 首次预注册尝试 run `20261227T143443Z`（同实验独立根）在目标分片路径匹配阶段因对 ERA5 符号链接路径做了 `.resolve()`（与继承 lock 的规范路径键不一致）被 `BLOCKED_PREREG` 阻断；未运行模型、未读取目标数值；保留为失败历史，未用于本 run。修正为使用与 R1b-fix 继承 ledger 一致的规范非解析路径后，以新 run `20261227T145320Z` 重跑。
- 本 run 预注册：`prereg/protocol.json`（最终含 v1/v2/v3 三次 amendment）sha `acd67907…`；`prereg/input_lock.json` sha `0a26177b…`；`targets_624.csv` sha `425e1ff0…`（48 周期 ×13 个目标时刻 lead=0…72h，最晚 `2021-12-08T18:00:00Z`，192 个唯一目标时刻）；`table48.csv` sha `6ccd7366…`；`r2_anchor_refs.json` sha `c0b887a4…`；`preregistration.json` sha `0f91d9a1…`。全部目标时间在锁文件写入后仅做 4 个 ERA5 分片元数据坐标核对（`era5_metadata_open=4`、`target_values_decoded=0`），`target_coverage.json.ok=true`。
- 输入核验：60 个 2021 AIFS 帧流式 SHA-256 与 R2 lock 逐项一致（11.57GiB，约 247s）；48 V1 背景、144 V1.0.1 context 视图、AIFS checkpoint sha `6acedcd2…`、候选（A0/META/REAL s42/s43）、obs_stats、静态/十年统计、S43 记录、旧 R2 score records/summary/run_manifest/decision 逐项实际 SHA 校验；4 个 2021 ERA5 分片 stat-bound 继承 R1b-fix ledger；首个模型前无目标数值解码。
- 数据流 trace：`prereg/DATA_FLOW_TRACE.md` / `data_flow_trace.json`（量/单位或域/shape/身份/掩码与分母/角色边界）。未修改历史 R2 / R1b / D5 / V1.0.1 / 2023 封存件。
- 冻结环境/矩阵：AIFS-single-1.1，N320，BF16 autocast，chunks=32；权重矩阵 `in_0p25_to_n320_linear 7b6bbe37…` / `out_n320_to_0p25_linear fd804ec5…`；GPU2/3 预检空闲。状态 → `R2EXT_PREREGISTERED`。

## 2. E1 实现、真实 GPU 调试与固定 4 周期诊断

- 新增独立实现（未覆盖 R2 行为）：`src/offgrid_da/research_v2/r2_ext/{common,binding,anchor,mechanism}.py`；独立入口 `scripts/research_v2_r2_ext_{prereg,da,aifs,score,selfcheck,run,analyze}.py`；测试 `tests/test_research_v2_r2_ext.py`（6 项：计划/预算/cohort/target 日历、绑定用途/lead/封存前拒绝、时间语义、机制恒等式+反例、锚点 Cauchy 界+反例、共享簇 bootstrap/池化；另有 R2 写回测试同区）；账本新增 area `substage.r2_ext_72h_decay_probe`。
- 物理路径：重建原生 B(t) 并做 E-v2 D(B) 对归档 xb 身份/主阈值门；复用 R2 显式周期经度 U 仅写原生当前帧；每臂 1 次 `runner.run(..., lead_time="72h")` 产出 12 个 yield（valid t+6…t+72），逐 yield 检查 90 输入变量 shape/有限性、1.5° 物理域、q 负值记录不裁剪（gross fail-closed）、seam/pole；BG 零写回逐位不变；诊断 scope 另做 7 臂×2 同状态重复 + BG 零写回完整 12 步 + 新进程 BG 完整 12 步 restart + 24h vs 72h 前 4 yield 对账（日期一致，逐通道 RMSE 差 ≤2% 通道空间 std，实测最大 1.19%；AIFS BF16 非逐位确定，故 E2 次数/max_abs 记录不强制零）。
- 真实 GPU 调试全部在空闲 GPU3/2 通过实际入口子进程运行并入账本：调试/失败尝试包括 delta 清单 note 字符串误触发禁词、轨迹等价检查过严（先 bitwise、再 1% 阈值）、轨迹记录 `n_yields` 取值 KeyError、锚点契约 v1/v2、E2 诊断控制跨 lead 误用 +6h 阈值；所有失败 GPU wall 均入账（调试 scope 合计 88.1s；另 E1 完整 4 周期诊断含重跑/失败合计 3,518.9s）。
- 诊断（4 周期 `20210105T00Z/20210405T00Z/20210705T00Z/20211005T00Z`，双 GPU 并行按 R2 日期簇分派）：4 周期轨迹 12 步全部完成（每周期 185 forwards 主进程 + 新进程 restart 12 forwards）；每周期 16 条轨迹（7 臂×2 + zero + restart）、768 条诊断记录 + 56 条 lead0 记录；+6h 冻结 E2 场控制主阈值超限 0（全 4 周期），+12/18 为 1/12 项，>24h 随 BF16 场噪声增长（+72 2,249 项），按计划仅记录为实测诊断场噪声、不作为 E2 失败门；4 周诊断重复项评分最大绝对相对偏差 0.1008%；selfcheck 诊断 20+ 项全过；4 周期 native lead0/+6 对旧 R2 归档/SSE/WS10 锚点通过；资源投影 12,873.56s（1.15 裕度）≤ 当时余额。`diag/diagnostic_summary.json.ok=true`。
- 锚点合同 amendments（均记录于 `prereg/amendments/`，未改模型/数据/cohort/预算/冻结 E2 阈值，未查看长时效科学收益）：
  - v1：1e-4 相对 SSE、0 E2 main；v2：E2 main 上限 8、0.5% 相对 SSE/WS10（依据 R2 同状态 per-channel SSE max 0.124% 与额外初始 forward 噪声）；v3（formal attempt 1 失败后）：发现 v2 失败仅来自近零误差通道 `q_100`（旧 RMSE 1.16e-7 kg/kg、SSE 2.4e-10、场差 8.0e-10 kg/kg、E2 main 0、相对 SSE 0.86%），将相对 SSE 判据替换为**确定性 Cauchy 场差→SSE 界** `|ΔSSE| ≤ 2√(SSE_old·||δfield||_w²)+||δfield||_w²`（同周期/臂/通道，`||δfield||_w²=CMP_rmse²·DEN_UNIT`，WS10 用配对 10u/10v 场差模长界；float64 舍入余量 1e-9×max(1,old,new)）并保留 E2 main 上限 8；归档 lead0 保持逐位。
- 门禁（诊断后）：`consistency_check.py --diff f36c1e3` 附 21 份诊断 GPU 证据 PASS `outputs/consistency/20261227T155726Z_f36c1e3_PASS.json` sha `3dbd0aa8…`（73 tests 0/0/0）；`ready` → `R2EXT_READY_FOR_FORECAST`。

## 3. E2 正式执行与两次尝试

- **正式 attempt 1（2026-12-27 23:57–2026-12-28 00:39，GPU2/3）**：`launch_guarded.py --gpu 3 -- run formal --record 20261227T155726Z...PASS`；DA 两 seed 48 周期（44.0s）完成后，双队列完成 23 个周期并评分第 24 个周期 `20210905T12Z` 时锚点 v2 因 `q_100` 近零通道相对 SSE 0.86% > 0.5% 返回 rc=1；按“锚点差异超合同先阻断”立即停止另一队列并保留证据（ledger 记录 attempt 1 GPU 4,466.1s）。未读取/未用于任何长时效科学收益；大数组从 `formal_attempt1_anchorfail/` 剔除（保留 hash/小记录、锚点失败 JSON 与该问题周期 91 个场文件），记录 `ANCHOR_FAILURE_NOTE.json`。
- **锚点 v3 修订与再门禁**：按上述 v3 仅 precision/scale 修正；对失败周期 `20210905T12Z` 用现有保存场在新评分入口 GPU3 重评 rc=0（11.9s，锚点通过；计入 debug scope）；门禁 PASS `outputs/consistency/20261227T164316Z_f36c1e3_PASS.json` sha `4fca99aa…`（`--diff f36c1e3`，73 tests，23 份 GPU 证据）；`ready` → 更新 `R2EXT_READY_FOR_FORECAST`。预注册 v3 修改记录 `prereg/amendments/E1_anchor_cauchy_bound/amendment.json`。
- **正式 attempt 2（00:43–01:59 CST，唯一正式科学结果）**：`launch_guarded.py --id r2ext_formal_20261227T145320Z --gpu 3 -- run formal --record 20261227T164316Z...PASS`；DA s42/s43 各 48 周期（并行 GPU2/GPU3，54.2s）；固定日期簇→GPU：cluster 0–5→GPU2、6–11→GPU3；48 周期逐周期 AIFS 72h 轨迹（每周期 7 臂×1 主 replicate，每臂单次 72h 调用 12 yield；84 个逐时效场经 SHA 校验流式交给独立评分进程，评分成功原子写 per-cycle SSES/mechanism/records 后删除临时场，仅保留抽样周期 `20210105T00Z` 全部场）；每周期写 `cycles/cycle_<sid>_DONE.json`（含 trajectory/score SHA、wall、prune 记录）。
- 正式结果计数：主 `records.jsonl` **4,032 条**（48×7×12，sha `d9eb3b22…`）、`lead0_records.jsonl` **672 条**（sha `116089e7…`）、`mechanism.csv` 48,384 行（sha `704a5f50…`）、`fidelity.csv`（48 周期×6 臂共 288 行）；`score_summary.json` sha `2f22b0d8…`：`ok=true`、`anchor_cycles_ok=true`、`anchor_s43_ok=true`（336 项检查 max_abs_diff 0.0）、`ws10_crosscheck_ok=true`（max diff `7.275957614183426e-12`）、`target_roundtrip_max_abs=0.0078125`、`complete_48` 等约束全过；48 周期 anchor 每臂每条 E2 main 最多 2（≤8）、Cauchy max 余量比 0.152（≤1）、WS10 max 0.0294（≤1）。
- 正式性：`formal/run_manifest.json` sha `9bacf9ec…`、`forecast_complete.json`、state → `R2EXT_FORECAST_COMPLETE`。attempt 2 GPU 8,767.3s（traj 8,142.0 + score 571.1 + DA 54.2）。正式执行树 `f36c1e3`，代码指纹 `440432f4…`。

## 4. E3 分析与裁决（CPU）

- `scripts/research_v2_r2_ext_analyze.py --scope formal --figures --out formal/analysis`（6.4s CPU）：读 4,032 主记录 + 672 lead0 + 诊断记录/控制 + mechanism；输出 `rmse_by_lead_arm.csv`、`gains_by_lead.csv`（13 条件×8 指标×6 比较×3 组）、`bootstrap_summary.json`（5,000 次、RNG 20261223、共享 12 日期簇季节分层样本、等权双 seed）、`strata_metrics_by_lead.csv`、`t2m_strata_gains.csv`、`season_phase_metrics.csv`、`cluster_gains_T2M.csv`、`leave_one_cluster_T2M.csv`、`protections_by_lead.csv/json`、`mechanism_by_lead.csv`、`mechanism_selected_by_lead.csv`、`diag_noise_by_lead.csv`、`diag_controls_by_lead.csv`、`diag_field_controls_by_lead.csv`、`native_fidelity_summary.json`、4 组曲线图 PNG/PDF、`decision.json`、`MANIFEST.json`、`analysis_summary.json`。
- 分析脚本 CPU 修复（2 处：strata 初始化、未使用 `ps_of` 笔误；不改变评分/统计语义）；正式 selfcheck CPU 通过（`formal/selfcheck.json` sha `ed8c08cf…`，其中修复了 selfcheck 中残留旧锚点 helper 调用，随后重跑通过）。
- 关键结果：见最终报告 §3。状态 **`R2EXT_COMPLETE`**（全部 10 项门禁 true：score/anchor/S43/WS10/4032/672/mechanism identity/figures/budget/diag summary）。`finalize --decision <run>/formal/analysis/decision.json` → state `R2EXT_COMPLETE`，`final_state.json` sha `5100f6e9…`。
- 最终门禁（当前代码含 analyze/selfcheck 修复）：`consistency_check.py --diff f36c1e3` 附 11 份 formal/诊断 GPU 证据 → PASS `outputs/consistency/20261227T180023Z_f36c1e3_PASS.json` sha `b4ee40de…`（73 tests 0/0/0；最终代码指纹 `90fbde26c622`；`--require-record --for-gpu-run` PASS）；ext 代码签名 `84083664…`。

## 5. 资源、失败与留痕

| 项目 | 数值 / 证据 |
|---|---|
| 新增 GPU 总账本 | **16,840.54 s = 4.6779 h ≤ 21,600 s（6h）**；余 4,759.5 s |
| 分解 | E1 诊断 3,518.9 s（含 4 周期主/控制、5 次 restart、5 次 score-cycle、merge/selfcheck 与重跑）；调试 88.1 s；正式 attempt 1 4,466.1 s；正式 attempt 2 8,767.3 s |
| HDD / 设备 | 新 run 根当前 **8.69 GiB**，峰 ≤20 GiB；尝试 1 大数组已剔除，问题周期场与所有小表/哈希保留；仅 GPU2/3 各一单卡队列；0/1 未占用；tmux 已清理 |
| 工程/锚点 amendments | 预注册首试 `20261227T143443Z` 路径匹配阻断（无模型/target 数值）；delta 禁词检查、等价检查 BF16 容差、轨迹记录 `n_yields` bug；锚点 v1→v2→v3（q_100 近零通道 Cauchy 界）；E2 控制门限于冻结校准 +6h，长 lead 场控制记录；详见 `research_v2_r2_ext_tables/engineering_fixes_E1.json` 与 `prereg/amendments/`；所有失败 GPU 秒数入账 |
| 边界 | 2022/2023/2008–2017 数值读取 0；2023 封存链/旧 R2/R1b 原件与裁决未改；无重训、无 FVL/DIO、无长时效外推、无 cycling、无新外部数据 |

## 6. 交付与交接

- 实验 ID：`research_v2_r2_ext` ｜ 状态：**`R2EXT_COMPLETE`**（工程/评分完成；长期技巧无自动通过/失败裁决）｜ 报告日期 2026-12-28 ｜ run `20261227T145320Z` ｜ 分支 `main`；正式执行树 `f36c1e3`；最终提交见本记录所属提交。
- 交付文件：最终报告 [`2026-12-28_research_v2_r2_ext_0-72h衰减探针报告.md`](2026-12-28_research_v2_r2_ext_0-72h衰减探针报告.md)；本运行记录；小表目录 [`research_v2_r2_ext_tables/`](research_v2_r2_ext_tables/)（`prereg/`、`diag/`、`formal/`、`attempt1_anchorfail/`、`MANIFEST.json`）；原件 HDD `/home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_ext/20261227T145320Z/{prereg,diag,formal,formal_attempt1_anchorfail,ledger,logs}`。
- 索引/注册表：`docs/experiment_logs/README.md` 顶部主表、`docs/EXPERIMENT_REGISTRY.md` 阶段 23、`docs/EXPERIMENTS.md` Research V2 R2-ext 节已更新；原 R2 裁决与旧记录未改写。
- 已核实：输入/目标锁、4 周期诊断、正式 attempt 2 全 48×7×12=4,032 主记录与 672 lead0、锚点 S43 逐位/S43 归档（336 项差 0）、native Cauchy/E2 锚点、WS10 两路径、机制恒等（48,384 行）、分层/保护/留簇/分 seed、预算与封存边界、最终门禁。未验证/限制：2021 固定 48 周期开发年（非独立年/非业务验证）、12 日期簇点态 CI 非整曲线同时推断、诊断噪声仅 4 周期、长 lead 同状态 BF16 场差记录不作全 48 噪声上界、结论仅描述性机制不构成因果/源级归因。
- **STOP**：不启动训练/微调、不进入 R3/FVL/R4/DIO、不扩长时效、不循环同化、不调写回系数、不打开 2022/2023；待研究端基于全曲线决定后续方向。
