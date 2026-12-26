# R1b-fix rev6｜最终统计裁决收尾（零 GPU、冻结既有评分）

- 实验 ID `research_v2_r1b_fix`，沿用 run ID `20261225T072101Z`。
- **用户于 2026-12-26 09:21 HKT 明确批准 rev6：仅完成最终统计裁决。**
- 唯一恢复基线：`main@2ed18f09770c2fae89e4df98dafb58a84a0e3a99`；实际状态 `F2_REAL_S42_FIX_DONE + BLOCKED_F3`，F1、F2 和 F3 final 均已完成，尚无正式 §5.1 裁决。执行代码 `1fe549a`、rev5 formal、一致性记录 `4e6f1d68…`。
- 前序 [resume_03 执行计划](RESEARCH_V2_R1BFix_GPU_FINAL_EXECUTION_PLAN.md) @ `be5b53a`、[原科学协议](RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md) @ `d91a6e2` 全部科学、数据、预算及终止条件不变。**本轮仅替代“不允许修改评分脚本”在下述一行索引错误上的限制，并允许必要的 rev6 裁决专用绑定接线。**
- 事实来源：[resume_03 快验报告](experiment_logs/2026-12-26_research_v2_r1b_fix_快验报告_resume_03.md)、[运行记录](experiment_logs/2026-12-26_research_v2_r1b_fix_运行记录_resume_03.md)、[小表与 MANIFEST](experiment_logs/research_v2_r1b_fix_tables/resume_03/MANIFEST.json)。

## 1. 目标和硬边界

已有 REAL s42 43,840 步、10 epochs，2021 全量评分 1,460 周期 × 6 arms；最佳 EMA J=0.9111819305801553，与选模记录逐位相同，META J=0.9130958890252976、NC J=0.9146292425569487。REAL 相对 META +0.2096%、NC +0.3769%，留出 T2M report-equal 2.25501 K、station-equal 2.28339 K；这些是正式评分的点估计，**不是科学裁决**。

本轮直接使用已保存的逐周期 SSE、分母、冻结统计、留出聚合与 F2 历史生成原协议的 `decision.json` 和统计表。**新增 GPU 占用 0 秒。** 既有累计 15,200.7 GPU·s（4.2224 h），各阶段 cap 及原 21,600 s 总上限不变，不重置账本。无需 GPU、无需重新训练、无需重新评分、无需重新执行 F0/F1/F2 或 GPU smoke；不占用 GPU2/3，也不得用 GPU0/1。本步骤本来就是纯 CPU 数值后处理，而非 CPU 预检或 GPU 代码调试；隐藏 CUDA，不执行任何模型 forward 或原始天气/观测数值加载。不放宽 GPU-only 项目规则。

禁止更改模型、损失、样本、KNN、统计、种子、原评分/分母、bootstrap 公式及裁决阈值；不新增实验。**不读取 2008–2017/2022/2023 数值、不访问2024+，2023 封存链、旧 R1b/A0/META/REAL 权重不变。** 无 seed43、R2、AIFS 预报或解封授权。

## 2. 一次最小修复

检查安全同步、单一执行会话、工作区与当前 STOP。实际代码 [score.py L272](https://github.com/jialiangZ/offgrid-da/blob/2ed18f09770c2fae89e4df98dafb58a84a0e3a99/scripts/research_v2_r1b_fix_score.py#L272) 的 `decide()`：

```python
# Before: strata_sse 已累计为一维 (82,)；错误地当成 (cycles,82)
np.asarray(fin["strata_sse"][sk][k])[:, 2].sum()

# After: 通道 2 = 2t；保持原分母、开方及单位
np.asarray(fin["strata_sse"][sk][k])[2]
```

在原表达式中仅替换上述索引（原式 `float(np.sqrt(... / fin["strata_den"][sk]))` 不变）。不得把 82 通道误当周期维，不能 reshape 来掩盖错误；确认 `MT.IDX["2t"] == 2`。以现成全量 `final_s42.json` 的所有 strata/arms 核对 `(82,)` 和对应正分母，再以已有逐周期 `final_s42.jsonl` 同组 SSE 的第2通道池化、独立复算 RMSE；两条路径一致，合成 82 维已知答案及错误二维索引反例可作为设备无关契约测试。此验证属于纯 CPU 统计逻辑本身，不安排额外 CPU 预检阶段。对不符立即报告；不以补零、跳表或改阈值规避。其余数值、评分逻辑保持逐字不变。

源码中 bootstrap、部分保护项逻辑在 L272 之前，但崩溃导致未写出有效裁决/完整证据；不能采用前一次内存中未持久化的结果。修正后完整执行一次真实 `decide`。

## 3. rev6：仅裁决的证据继承，保留 rev5 原件

按现有 fail-closed 机制最小接线（`common.py`、`research_v2_r1b_fix_resume.py`、必要的 `decide` 入口/证据验证；不得重构整体授权）。记录本计划提交/内容 SHA、用户批准时间、执行版本、原运行 ID。仅可从基线已知 `F2_REAL_S42_FIX_DONE + BLOCKED_F3` 且确切 L272 错误恢复。拒绝 F1/F2 未完成、F3 final 不完整、其他 STOP 或任意历史篡改。原 BLOCKED_F3、rev5 formal、旧 ready、日志、证据/账本原件归档只读（SHA 绑定），不能删除或覆盖历史状态。

- 核验 [MANIFEST](experiment_logs/research_v2_r1b_fix_tables/resume_03/MANIFEST.json) 对应真实 HDD 产物：`f2/REAL_s42_fix/best.pt` SHA `37be17c8ac96945bf036fa1e9c50b5cd4626434c1071d2c145c7f6405a1c3c61`、`f3/final_s42.jsonl` SHA `3e748c285bc5a93178a998ecd8aa2dd5f516ac708ce5e4d10e4cc22aaef1974f`，以及 `final_s42.json`、`heldout_s42.json`、heldout per_day / per_station_gid、F2 result/pair/validation/epochs、F1 ready 与原 evidence SHAs、原 rev5 与 PASS、封存链、A0/旧 META。核验日历完整、唯一 1,460 ID、同分母、TRUE 站身份/计数及已存在的完整评分（非 smoke、非 stand-in）；只校验所需既有制品，不打开原始天气数值或重哈希全量原 ERA5。核验代码 diff 确认原训练和 GPU final 计算路径未变。
- 重要接线：当前 `decide()` L318–326 比较 F1 ready 中绑定的授权 SHA 与当前授权 SHA；rev6 不能将老 ready 生硬重绑成历史事实。以 rev6 专用后继证据明确验证原 ready → 原 rev5 SHA 与原 evidence SHA，再验证 rev6 → 原证据及新代码/新 PASS；如需要派生 ready 绑定文件，保留原证书，标明**仅继承/重绑定而非重跑**。同样，F2 结果/权重及 F3 final 记录绑定 rev5 的历史事实不改变。保持旧验证强度，不将 `ready_bound` 直接设 True，不冒充新的 GPU 结果。
- rev6 只允许 `score.py decide` 的 CPU 路径，拒绝启动 `final`、train、bench、任意新 GPU 工作；精确核对原 rev4/5 cap、首次 accounting_since、账本前缀和已花秒数，不能重新签发而重置预算。归档旧 blocker 后按授权迁移的最小实现解除本次特定阻断，保留历史；不得通用解除其它 block。
- 现行一致性门禁使用确切改动前祖先 `--diff 2ed18f09770c2fae89e4df98dafb58a84a0e3a99`，新 PASS 绑定当前代码及冻结数据、账本等，按 CPU 正式裁决入口要求验证 `--require-record`；用原 rev5 PASS 和原实测 GPU 证据说明**未改变**的 GPU 计算路径，若门禁支持可绑定原路径/sha并明确来源，不制造新 GPU 证据。本轮实际仅 CPU 后处理，不用 `--for-gpu-run` 启动任何任务。不可跳过正式门禁、改工具或假造 GPU evidence；不存在 CPU GPU-code preflight。对裁决授权、旧 ready 与签名不匹配、额外 GPU/final/train 请求要 fail closed。提交推送必要代码和证据后进入统计裁决。

## 4. 直接执行并完成正式裁决

使用当前实际仓库 CLI（原入口 `CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_score.py decide`，在合规 rev6 绑定与正式记录检查后执行；必要时用无 `--gpu` 的 `launch_guarded.py`），仍用原 run ID、授权数据根。只读既有产物，输出统计表。不要重复 `final`，也不要为了此步骤额外跑 GPU。原科学协议 §5.1 完整执行：

- BG/NC/META/REAL 的同分母 J 及相对收益；完整 2021 逐周期 SSE、原 7 日循环块 bootstrap 5000 次、RNG 20261223、3/14 日敏感性、原 Holm/Bonferroni 报告。严格保持原比较方向、池化后开方及阈值。
- 82 通道/层、陆海、地形、季节、相位、覆盖、缺档、邻域诊断，四个地表变量/海洋06/18Z风速保护、分组与连续层复核；原 best/last 与末轮稳定性条件。不得仅凭点估计判 PASS。
- 真站 gid 留出 T2M/U10/V10/MSLP、report-equal 与 station-equal、原配对区间及实际分母，保留 1,084 真站（T2M 1,083）的身份锚；不要将 5,150 局部索引或 buggy REAL 当有效对照。保留机制、增量和损失诊断；不把开发结果宣称独立确认。
- 原互斥门槛不变：工程/数据/预算均通过，REAL vs META 改善≥0.01%且95% CI下界>0，REAL vs NC 改善>0且95% CI下界>0，留出 T2M 双口径不劣/无明显反向证据，保护/稳定性/组层风险均过，才能 `R1BFIX_PASS_S42`；否则按原 `INCONCLUSIVE / FAIL / BLOCKED` 区分。只能如实裁决，禁止修订合同、选择重跑结果或追求 PASS。

若发现另一个错误，记录确切回溯及已落盘结果，不扩展授权、不重跑训练/评分；STOP 交研。

## 5. 交付即 STOP

输出 `f3/decision.json`、`bootstrap_summary.json`、`strata.csv`、`metrics_by_channel.csv`、`neighbourhood.csv`、`heldout_metrics.csv`，如原判据 PASS 则原 quickcheck_manifest（仅单种子开发快验，不冻结后继候选）。核对内容、分母、数值方向与原评分 SHA，记录累计账本（新增 GPU=0）、授权/代码/PASS SHA，权重及评分原件不改变、访问边界和封存链仍完好。新增 `docs/experiment_logs/2026-12-26_research_v2_r1b_fix_rev6_最终裁决报告.md` 与必要运行记录/小表（独立 rev6 目录），补索引/注册表的新事实，不改写历史阻断报告。阶段提交推送并核验远端，最终报告正式裁决、关键 CI、保护及风险；**停止，不自动启动 seed43/R2/预报或解封。**
