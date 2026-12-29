# R2-ext：SSE 导出勘误服务器只读复核（R2.5-A）

2026-12-30 ｜ experiment `research_v2_r2_ext` ｜ 原 run `20261227T145320Z` ｜ 只读复核，新增 GPU = 0 ｜ 不重跑模型、不重新解码目标、不覆写旧 analysis。

## 1. 版本与同步

- 规则/索引/计划对齐：`main@6e4b1fa8ee63db857c91202c2ee0cb60479d6377`（含设计基准 `0557a07143ed5c39e5ac5cbd2f7a7f687f7838fd` 与 R2.5 计划），快进前工作树仅剩用户本地未提交 `.opencode/skills/scientific-consistency-check/SKILL.md` 修改（1 行标题），已 stash/快进/复原并保留原样、未提交。
- 计划文件 SHA256：`docs/RESEARCH_V2_R2_5_INCREMENT_DECISION_PLAN.md` = `90e58df92fdb88a53e6a980edf76b56636a6b445f6c9f9e3de975eb74aee648b`；计划提交 `6e4b1fa8ee63db857c91202c2ee0cb60479d6377`。
- 实际门禁代码版本：`e72f48d` 后继 / 此次 A 门禁在原树 `6e4b1fa` + 本地 skill 修改（dirty）上执行。门禁命令 `.venv/bin/python scripts/consistency_check.py --diff 3c14324`，退出码 0，`PASS`，测试 `expected=23 executed=23 passed=23 failed=0 skipped=0`，record `outputs/consistency/20261229T153248Z_6e4b1fa_PASS.json`，sha256 `90b8aefcd6421cc7c71d9da0a776f016f4ffcf3170b046770ced10077660dbc8`。保存于 [A_erratum_20261229/consistency_gate_diff_3c14324.log](research_v2_r2_5_tables/A_erratum_20261229/consistency_gate_diff_3c14324.log)。本记录又发现并修整了门禁执行后研究端勘误已修的 E3 导出，无需新增 GPU。

## 2. 只读绑定与重导出

原 run formal score 绑定（只读，SHA 见 [verification_result.json](research_v2_r2_5_tables/A_erratum_20261229/verification_result.json) `bindings`）：

- `formal/score/score_summary.json` 声明与 `records.jsonl`、`lead0_records.jsonl`、`mechanism.csv` 摘要相符；`formal/run_manifest.json`、`formal/analysis/MANIFEST.json`、`prereg/input_lock.json`、`prereg/table48.csv` 一并绑定。
- 12 日期簇 ×4 相位 / 48 起报与原 `table48.csv` 一致。
- 固定 E3 脚本：`.venv/bin/python scripts/research_v2_r2_ext_analyze.py --run-dir /home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_ext/20261227T145320Z --out /home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_ext/20261227T145320Z/formal/analysis_sse_erratum_20261229`；退出码 0，`R2EXT_COMPLETE`，未覆写 `formal/analysis`，未解码天气场或运行模型。日志 [e3_reexport.log](research_v2_r2_5_tables/A_erratum_20261229/e3_reexport.log)。

## 3. 对账结果

- 14 条件 ×8 指标 ×6 比较 ×3 组 = 2,016 行逐键核对通过；非 SSE 字段与修正版表及旧表逐项一致（RMSE、增益、CI、bootstrap mean/CI、裁决）。相对修正版表最大差：SSE 点值 `1.907e-6`（相对 `5.70e-16`），SSE 差 `3.815e-6`（相对 `1.97e-9`）；其余字段为 0。`bootstrap_summary.json` 2,016 条键一致，仅 `sse_diff` 最大差 `3.81e-6`。
- 逐 seed 物理 SSE = D × RMSE² / J 有效 SSE 闭合：`n_checked=4032`，最大相对差 `5.32e-16`；joint `SSE = mean(seed SSE)`、`RMSE = mean(seed RMSE)` 最大相对差 `0` / 绝对差 `0`。独立从原 formal 逐周期 records 重算 2,688 个 seed 点，最大相对差 `7.50e-16`，失败键 0。
- 224 条 global 机制对账（14 条件 ×4 成分 T2M/Z500/MSLP/WV850 ×2 比较 REAL vs META/NC ×2 seed）：`matches=224`，最大 MSE 差 `4.40e-12`，失败键 0；新/旧机制表聚合差全 0。
- 裁决复现：`R2EXT_COMPLETE`，`complete=true`，全部 gates 一致，advisory 一致。
- 所有失败键为空（`fail_keys=[]`）；`ok=true`。旧无效 SSE 列未作参考。

## 4. 证据与结论

- [verification_result.json](research_v2_r2_5_tables/A_erratum_20261229/verification_result.json)、[verify_erratum.py](research_v2_r2_5_tables/A_erratum_20261229/verify_erratum.py)、[verify.log](research_v2_r2_5_tables/A_erratum_20261229/verify.log)（退出码 0）。
- 服务器版修正重导出在运行根 `formal/analysis_sse_erratum_20261229/`（服务器侧大表；仓库小表为 A 对账摘要与门禁日志）。
- 结论：A 对账全绿，可进入 B；未启动 B 之外训练/FVL/DIO/R3/C/扩年；2022/2023 未读取。未验证项：无（A 范围内）；此 A 只读复核新增 GPU = 0。
