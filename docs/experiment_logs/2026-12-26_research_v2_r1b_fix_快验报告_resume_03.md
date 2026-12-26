# research_v2_r1b_fix ｜ 快验报告（resume_03：REAL s42 修复版完整训练完成；F3 全量评分完成；**裁决步阻断**）
> **rev6 指向（2026-12-26 13:19）**：L272 一行修复 + rev6 仅裁决授权后，预注册 `decide` 已产出正式裁决 **`R1BFIX_PASS_S42`**（新增 GPU 0 s）。见 [rev6 最终裁决报告](2026-12-26_research_v2_r1b_fix_rev6_最终裁决报告.md)。本报告正文（阻断事实）不改。


> 实验 ID `research_v2_r1b_fix` ｜ 报告日期 **2026-12-26**（resume_03 02:2x → 06:0x CST）｜ 计划 [`docs/RESEARCH_V2_R1BFix_GPU_FINAL_EXECUTION_PLAN.md`](../RESEARCH_V2_R1BFix_GPU_FINAL_EXECUTION_PLAN.md) @ `be5b53a`（用户 02:04 HKT 授权）｜ 运行 ID `20261225T072101Z` ｜ 运行记录 [`2026-12-26_research_v2_r1b_fix_运行记录_resume_03.md`](2026-12-26_research_v2_r1b_fix_运行记录_resume_03.md) ｜ code `1fe549a`（= 执行版本）；交付 `eb638f4` → 本报告提交 ｜ 小表 `research_v2_r1b_fix_tables/resume_03/`（`MANIFEST.json` 列 HDD 大件 SHA）

## 0. 结论（一句话）

**REAL s42 修复版第一次被真正训练完成并通过全部工程门（F2：43,840 步、11 次 2021 全量验证、终检 ✓；F3 `final`：1,460 周期 × 6 臂正式评分、选模记录逐位复现 ✓），但预注册的裁决步 `research_v2_r1b_fix_score.py decide` 在导出分层表的一行上崩溃（1-D 数组按 2-D 索引，`IndexError`），发生在任何 bootstrap / 保护项 / 裁决计算之前。修复是一行索引改动，但计划 §2.2(4) 明确排除修改评分脚本，且改动会改变 `research_code_sha256` → 需研究端再授权（rev6）重绑正式门禁 PASS。按计划 §5：保存证据并 **STOP（`BLOCKED_F3`）**。**本报告不含 §5.1 裁决；下列数字均为正式门禁下产出的 F3 `final` 原始结果，不是裁决。**

## 1. 本轮确立的证据

| 项 | 结果 | 证据 |
|---|---|---|
| F1 最小收尾（工程修正 #4） | 独立 bench 在 GPU 3 实际入口一次通过：验证成本 = 完整新鲜 1,460 周期重放 0.1508 s/周期（续跑终版 0.0702 低估值明确不用）；F3 成本 = 真实四臂入口两点稳态探针 0.1125 s/周期（3 周期 stand-in 不可比）；128 步 + 两步精确续跑 + 初值恢复 ✓；投影 F2 15,631 s + 300 ≤ 16,200 ✓、F3 369 s ✓ | `resource_bench.json`、`bench_evidence/`、`engineering_fix_4.json` |
| 正式门禁与授权 | 一致性门禁 **PASS** `20261225T183132Z_1fe549a`（sha `4e6f1d68…`；`--diff d08d147`；72 测试 0/0/0；钉住 GPU 证据 ×2）；rev5 诊断 → 正式（22/22）；`close` 18/18 → `F1_READY_FOR_S42`；cap 逐字继承 rev4，F1 计数器不重置 | `consistency_record_1fe549a_PASS.json`、`resume_authorization_rev5_formal.json`、`ready.json` |
| **F2 ｜ REAL_s42_fix 正式训练**（GPU 3，launch_guarded，02:33 → 05:55 CST） | 从锁定初值 `2a5e65ce…` 起训（与旧 META / REAL 初值相同；逐 epoch 样本顺序 SHA 与旧 META s42 **完全一致**）；43,840 步 / 10 epoch；每 epoch 完整 2021 验证：0.913757 → 0.912134 → 0.911864 → 0.911699 → 0.911575 → 0.911423 → 0.911325 → 0.911245 → 0.911211 → **0.9111819305801553**（best = final = step 43,840；单调改善）；NC 0.9146292425569487（== 计划 A0 记录）；训练 loss 0.8298 → 0.8243（旧 META 0.8298 → 0.8282）；终检 ✓（best 重载有限、空周期恒等逐位、A0 不变、选模全量复评 == 记录 best）；pair ✓ | `f2/result.json`、`f2/pair_s42_fix_vs_meta.json`、`f2/validation.jsonl`、`f2/epochs.jsonl`、`f2/training.jsonl`；HDD `best.pt` sha `37be17c8…` |
| **F3 ｜ 2021 全量正式评分**（GPU 3，launch_guarded，05:57 → 06:01 CST） | 1,460 周期、6 臂（BG / NC / META EMA+RAW / REAL_fix EMA+RAW）、82 通道、面积权重、同分母；**REAL_ema 与其选模逐周期记录逐位相等、META_ema 与旧选模记录逐位相等**；留出真实站 **1,084 / 1,137**（T2M 1,083），无时间错配 / 交集 / 角色错；META best SHA == 计划 | `f3/final_s42.json`、`f3/heldout_s42.json`；HDD `final_s42.jsonl` sha `3e748c28…` |

## 2. F3 `final` 原始结果（正式门禁下产出；**非裁决**）

**格点综合分 J（越低越好）**：BG 1.004816 ｜ NC 0.914629 ｜ META 0.913096 ｜ **REAL_fix 0.911182**（RAW：META 0.913108 ｜ REAL 0.911196）。
由正式 J 直接算得的相对收益：**REAL vs META +0.2096%**、**REAL vs NC +0.3769%**、META vs NC +0.1676%（RAW：REAL vs META +0.2094%）。

| 量（RMSE） | BG | NC | META (EMA) | **REAL_fix (EMA)** | REAL vs NC | REAL vs META |
|---|---:|---:|---:|---:|---:|---:|
| 格点 T2M (K) | 0.42981 | 0.37490 | 0.37199 | **0.36291** | −3.20% | −2.45% |
| 格点 MSLP (Pa) | 26.056 | 21.917 | 21.860 | 21.874 | +0.26% | +0.07% |
| 格点 U10 / V10 (m/s) | 0.3842 / 0.3922 | 0.3375 / 0.3462 | 0.3370 / 0.3459 | 0.3370 / 0.3459 | ≈0 | ≈0 |
| **留出 T2M report-equal**（1,323,833 报文） | 2.31356 | 2.27844 | 2.28032 | **2.25501** | **−1.03%** | **−1.11%** |
| **留出 T2M station-equal**（1,083 真站 gid） | 2.34028 | 2.30537 | 2.30738 | **2.28339** | **−0.95%** | **−1.04%** |
| 留出 MSLP report-equal（506,834） | 154.82 | 153.27 | 153.20 | 153.13 | −0.09% | −0.05% |
| 留出 U10 / V10 report-equal | 2.0081 / 2.2640 | 2.0163 / 2.2743 | 2.0161 / 2.2739 | 2.0162 / 2.2741 | ≈0 | ≈0 |

分层 J（NC ｜ META ｜ REAL_fix）：land 1.01014 ｜ 1.00779 ｜ **1.00145**；ocean 0.87323 ｜ 0.87207 ｜ 0.87220（REAL 略逊于 META、优于 NC）；high_terrain 1.06924 ｜ 1.06759 ｜ **1.06529**；low_terrain 0.90719 ｜ 0.90566 ｜ **0.90376**。

机制诊断（仅诊断）：REAL 的 T2M 增量 RMS 0.0930 K ≈ 2.08 × META 的 0.0446 K；MSLP 1.68 vs 1.71 Pa；REAL 与 META 增量的 cos 相似度 T2M 0.37、MSLP 0.77。

**未计算（裁决所需，待修复后由 `decide` 产出）**：7 日循环块 paired bootstrap（5,000 @ 20261223；3 / 14 日敏感性）、Bonferroni 97.5%、Holm、保护项（vs NC 地表 ≤ 0.5%、海洋 06/18 风 ≤ 1.0%、组 > 1% 复核、相邻 3 层）、稳定性门（last vs best、仍在改善）、留出配对区间、`R1BFIX_PASS_S42 / INCONCLUSIVE / FAIL` 判定。

## 3. 阻断（具体原因与最小修复）

- **位置**：`scripts/research_v2_r1b_fix_score.py` L272（`decide()` 分层表导出）：`np.asarray(fin["strata_sse"][sk][k])[:, 2]` — `fin["strata_sse"][sk][k]` 是 82 通道的一维列表（`s_acc[sk][k].tolist()`），按二维索引 → `IndexError: too many indices for array`。此前 F3 从未运行，该行从未被执行；它与评分数学、bootstrap、裁决逻辑无关。
- **最小修复**（一行）：`float(np.sqrt(np.asarray(fin["strata_sse"][sk][k])[2] / fin["strata_den"][sk]))`（通道 2 = `2t`，与同函数其余 `s_[2]` 用法一致）。
- **为何未修**：计划 §2.2(4)「不修改模型、算子、数据、损失、**评分**、门禁工具和 Skill」；用户指令「仅修复独立 bench 路径的两个缺失成本参数」；且该文件属 `research_code_sha256` 绑定集，改动后 rev5 formal 授权 fail-closed、PASS 记录失效，需要 rev6 接线 + 新门禁 PASS + 重绑——本轮明确不自动批准接续工程循环（计划 §5）。
- **修复后路径（CPU，0 GPU·s）**：rev6 一行修复 → `consistency_check.py --diff <pre-change>`（GPU 证据可复用本轮 bench 证据？——按规则变更路径需对应钉住 GPU 证据；`decide` 为 CPU 步，若门禁判定 `gpu_code_touched` 则需绑定）→ 重绑 → `research_v2_r1b_fix_score.py decide`（输入 `f3/final_s42.jsonl` 等已在盘上、SHA 见 `MANIFEST.json`）。

## 4. 偏离与异常（全部列出）

| # | 内容 | 处置 |
|---|---|---|
| 1 | resume_02 遗留：`BLOCKED_F1`（bench 缺参）→ 本轮归档为 `resume_03/BLOCKED_F1.archived`，历史保留 | 授权 rev5 |
| 2 | F3 成本探针的 DataLoader 在 `limit` 中断时打印 worker terminate（Aborted）信息 | 已知无害伪影（与 resume_02 短检查相同）；探针两限均 `cycles == limit`、`code_path_ok` |
| 3 | 状态文件在 `close` 后残留 `authorization_mode=diagnostic` 标签（rev5 已 formal） | 仅标签更正（历史条目保留） |
| 4 | `f2/result.json.gpu_hours_total = 6.636 h` 是 Trainer 内部计数的**双重计数**（`train.py` L386 已把段时长加到 `gpu_hours_before`，L390 `_seg` 再加一次）；旧 META 记录 3.286 h 未出现此现象 | 不改代码（数值路径冻结）；**权威记账为账本：F2 12,074.4 s** |
| 5 | **`decide()` L272 IndexError → 裁决未产出** | `BLOCKED_F3`，STOP |

## 5. 资源与访问门

GPU·s（账本，精确）：F0 1,061.3 ｜ F1 1,842.5（历史 850.8 + resume_01 378.3 + resume_02 530.1 + **resume_03 83.3**）｜ **F2 12,074.4 ≤ 16,200** ｜ **F3 222.5 ≤ 1,800** ｜ **合计 15,200.7 s = 4.2224 h ≤ 6 h**；仅 GPU 3（GPU 2 未用；GPU 0/1 未触碰）；无遗留 tmux；F2 后台监控未触发 STOP。数值读取：2018–2020 训练 4,384 周期 × 10 + 统计 288；2021 验证 / 评分 1,460；**2008–2017 / 2022 / 2023 读取 0**（封存链与 148/148 访问门复用核验）；2024+ 不访问；seed 43 / R2 / AIFS 未启动。HDD 运行根合计 4.13 GiB（含 resume_02 的 2.7 GiB xc32 导出；本轮新增 ≈ 0.8 GiB）；NVMe 0；外部下载 0。完成核验：封存链 / 旧 R1b 根 / A0 / NC 统计不变 ✓（`completion_checks_at_stop.json`）。

## 6. 交接（下一责任端：研究端）

`research_v2_r1b_fix` ｜ `resume_03 / F2_REAL_S42_FIX_DONE + BLOCKED_F3`（F1 ✓、F2 ✓、F3 final ✓、decide ✗）｜ branch `main`，code `1fe549a`（执行版本，一致性记录 `4e6f1d68…`），交付见本报告提交 ｜ 路径：运行记录 resume_03、本报告、小表 `research_v2_r1b_fix_tables/resume_03/`（含 `MANIFEST.json`）、HDD `…/20261225T072101Z/{f2/REAL_s42_fix,f3,resume_03}` ｜ 已核实：§1 全部 ｜ 未核实：§5.1 裁决及其 bootstrap / 保护项 / 稳定性 ｜ 下一步：研究端决定是否授权 rev6（`score.py` L272 一行修复 + 重绑，CPU 即可完成 `decide`）；执行端不再自行修正或续跑。**止于裁决步；不进 R2；不解封；不启动 seed 43。**

**解释限制**：§2 的数字是单种子（42）开发快验的正式评分产出，未经 bootstrap 区间与保护项判定，不能作为 H1 修复版归因的结论；旧 R1b 的 REAL 结果已因单位错配作废，不作对照。
