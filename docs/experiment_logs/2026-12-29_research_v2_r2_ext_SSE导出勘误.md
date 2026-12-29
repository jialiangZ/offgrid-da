# R2-ext：逐指标 SSE 导出勘误（研究端复核）

2026-12-29 ｜ experiment `research_v2_r2_ext` ｜ run `20261227T145320Z` ｜ source `main@3c1432404a411f1d0f0ee62a865ebd6bff0789f7` ｜ 用户授权修复及推送；新增 GPU = 0，无模型前向、重训或原始数据解码。

## 1. 影响范围

R2-ext 使用冻结 AIFS-single-1.1 与 A0/META/REAL 双种子候选，原48个2021起报，0–72h。评估仍使用固定物理单位、同分母与共享日期簇 bootstrap。原 `scripts/research_v2_r2_ext_analyze.py` L153–178 在计算正确的 named metric RMSE / gains / CIs 后，错误地用 `cn["cs"].sum()`、`cr["cs"].sum()` 导出八类指标的 SSE。该操作加总了全部82个不同物理单位的通道，不是任何命名指标的 SSE。

**只将这些字段标记 `INVALIDATED_BY_METRIC_SSE_EXPORT_BUG`：** 原 `formal/gains_by_lead.csv` 的 `sse_new_point`、`sse_ref_point`、`sse_diff_new_minus_ref`；原 `formal/bootstrap_summary.json` 每条结果的 `sse_diff`。原始文件、原 manifest、原始逐周期评分、机制表、模型、权重及裁决保留，不覆写。源码审阅和发布表逐项对账显示 RMSE、相对收益、CI（由各指标独立分子计算）、原 `R2EXT_COMPLETE` 结论不变。

## 2. 正确口径与代码修复

- 标量指标 SSE = 对应单通道的 cosφ 加权平方误差和（原生单位的平方乘面积权重）。
- WS10 = 已保存的逐点风速模长 SSE，不能由 U/V 分量 SSE 代替；WV850 = U850 SSE + V850 SSE，不除2。
- J 的有效 SSE = Σ_c w_c SSE_c / σ_c²（加权归一化量），不加总异量纲原始通道。所有指标共同分母 D>0。
- 单 seed 闭合关系 SSE_m = D × RMSE_m²；joint SSE 等权平均两个 seed 的 SSE，并**不是** D × 两 seed 平均 RMSE 的平方。原 joint gain/equal-seed bootstrap 均值保持不变。
- E3 新 `metric_point_fields` 按真实对应分子直接计算，并独立与现有 RMSE 函数的 D×RMSE² 作浮点闭合检验，异常拒绝；gain/CI 路径不变。CSV/JSON 新增 `sse_aggregation` 明确单seed或均值口径。
- 新增 `test_r2ext_named_metric_sse_export_contract` 并登记 ledger，覆盖全部8指标、不同方向反例、无关通道、WS10/WV850、J、joint 与非正分母/缺WS10；无需 GPU 测试。

## 3. 发布表零 GPU 修正版与验证

版本化目录 [sse_erratum_20261229](research_v2_r2_ext_tables/sse_erratum_20261229/)：完整可用 [gains_by_lead.csv](research_v2_r2_ext_tables/sse_erratum_20261229/gains_by_lead.csv)、[bootstrap_summary.json](research_v2_r2_ext_tables/sse_erratum_20261229/bootstrap_summary.json)、[MANIFEST.json](research_v2_r2_ext_tables/sse_erratum_20261229/MANIFEST.json)，附 `reconstruct.py`。在已公开的逐 seed 原生 RMSE 与 D 上逆推有效分子，再按原 joint 定义汇总；因此为 **RECONSTRUCTED_FROM_PUBLISHED_PER_SEED_RMSE**（浮点舍入级），不是从服务器逐周期原始 score 重新导出。三个源文件 SHA 与 R2-ext 原裁决清单完全相同。

复核全部 2,016 行 CSV 及 2,016 条 bootstrap 结果，旧非 SSE 字段逐项一致；224 个逐seed、逐lead、global机制对账（T2M/Z500/MSLP/WV850，REAL vs META/NC），最大 MSE 差 6.33e−12。+24h seed42 REAL vs NC 示例（new−ref）：

| 指标 | 旧错误值 | 正确 SSE 差 |
|---|---:|---:|
| T2M | −9,783,854.43 | −197.09914 |
| Z500 | −9,783,854.43 | +2,560,047.28477 |
| MSLP | −9,783,854.43 | +3,272,708.87676 |

单位分别为 K²、(m²/s²)²、Pa² 乘权重；符号应与同指标 RMSE 差一致。完整原始逐周期评分重导出须由服务器复核，不能假称已执行。

重建命令（只读已发布表，输出新目录，不覆盖）：

```bash
python docs/experiment_logs/research_v2_r2_ext_tables/sse_erratum_20261229/reconstruct.py --out /tmp/r2ext_sse_reconstruction
```

## 4. 测试、边界与交接

研究端在基线克隆执行了实际 E3 helper 与原 metric_values_from_sums 的独立 NumPy 解析样例，全8项、相反符号、joint 反例与异常输入均通过；编译、YAML、diff 检查通过。正式 `python scripts/consistency_check.py --diff 3c14324` 在研究端云环境缺 torch/pytest 与服务器冻结制品，static import FAIL 且门禁输出遇 `KeyError: executed_n`，**未取得全项目 PASS**；不得用此次研究端测试冒充正式门禁。未改变门禁规则。本次为仅分析导出勘误，不涉及 GPU 路径；服务器可按项目正常流程同步后运行完整一致性门禁并（如需原始精度重导出）用旧 formal score SHA 绑定的新只读分析目录复核，禁止覆写旧 formal/analysis。不要重跑 AIFS 或任何训练。

代码：`scripts/research_v2_r2_ext_analyze.py`、`tests/test_research_v2_r2_ext.py`、`configs/consistency_ledger.yaml`；原计划、报告与证据保留，报告新增勘误指引。研究端 → 服务器验证；GPU新增0，2008–2017/2022/2023数值读取0，2023封存未触碰，未修改 Skill。STOP，不启动 FVL、DIO、R3 或后续实验。
