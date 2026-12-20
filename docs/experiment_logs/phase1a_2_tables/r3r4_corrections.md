# R3–R4 ｜ 更正表（脚本生成 2026-12-20T19:04:23；数据键见 r3r4_corrections.json）

## 二值掩码后分层（每种子先开方再取均值；高地 NA）

| 层 | 面积份额 | A s42 | A s43 | **A 均值** | S s42 | S s43 | **S 均值** | 与逐周期重算之差 (A) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| land | 0.287 | 0.903165 | 0.903492 | **0.903329** | 0.908497 | 0.909979 | **0.909238** | 0.0e+00 |
| ocean | 0.713 | 0.753280 | 0.753587 | **0.753433** | 0.753730 | 0.753755 | **0.753743** | 0.0e+00 |
| low_terrain | 0.958 | 0.789566 | 0.789904 | **0.789735** | 0.790749 | 0.791344 | **0.791046** | 0.0e+00 |
| high_terrain | 0.042 | NA | NA | **NA** | NA | NA | **NA** | —（1000hPa, 925hPa 无有效样本） |

## 风场退化归因（每种子 MSE_A−MSE_S 先算再平均 × 份额 ÷ 全球同分量差；矢量 = U、V 的 MSE 差先相加）

| 组合 | U10 | V10 | 矢量风 |
|---|---:|---:|---:|
| 06Z+18Z | 71.91 % | 73.30 % | 72.62 % |
| ocean×06Z+ocean×18Z | 60.63 % | 64.13 % | 62.43 % |
| 00Z+12Z | 28.09 % | 26.70 % | 27.38 % |
| land 06Z+18Z | 11.28 % | 9.17 % | 10.19 % |

互斥划分加总核验（每个划分内各分量比例之和 = 1；不同划分之间不相加）：

| 划分 | 份额和 | Σ比例 U / V / 矢量 | 通过 |
|---|---:|---|---|
| surface (land / ocean)（2 格） | 0.999999984005 | 1.000000000000 / 1.000000000000 / 1.000000000000 | True |
| terrain (high / low)（2 格） | 0.999999984005 | 1.000000000000 / 1.000000000000 / 1.000000000000 | True |
| phase（4 格） | 1.000000000000 | 1.000000000000 / 1.000000000000 / 1.000000000000 | True |
| surface × phase（8 格） | 0.999999984005 | 1.000000000000 / 1.000000000000 / 1.000000000000 | True |
| terrain × phase（8 格） | 0.999999984005 | 1.000000000000 / 1.000000000000 / 1.000000000000 | True |

全球 Δ̄（A−S，物理 MSE m²/s²）：U 2.451107e-03，V 2.608388e-03；净差均不接近零（阈值 1e-6 × 全球 MSE），故比例有效。

## 更正清单

| # | 位置 | 原值 / 原文 | 新值 / 更正 | 数据键 | 影响决策 |
|---|---|---|---|---|---|
| C1 | 2026-12-20_phase1a_1_nc_audit_修复与复核报告.md §1(5)/§6；f5_masked_sensitivity.json advantage_decomposition.note | “掩码后保留 A 优势的 95.9 %，即 A 相对 S 的优势只有 4.1 % 来自地下格点” | 掩码后/无掩码的 A−S score² 差之比 = 0.959 是**敏感性比较**（掩码同时改变所有模型的误差与逐通道分母），不能解释为地下层对 A 优势的精确因果贡献 | `f5_masked_sensitivity.json → advantage_decomposition.retained_fraction_masked_over_unmasked` | 否 |
| C2 | 同上 §1(6)/§7；f6_wind_review.json main_sources | “72 % 来自 06Z/18Z”“海洋×06Z/18Z 约占 60 %”（未给矢量风、未按种子先差后均值列明） | 06Z+18Z：U 71.91 % / V 73.30 % / 矢量 72.62 %；海洋×06Z+海洋×18Z：U 60.63 % / V 64.13 % / 矢量 62.43 %（每种子 MSE_A−MSE_S 先算再平均，乘分母份额，除全球同分量差；矢量先加 U、V 的 MSE 差） | `f6_wind_review.json → table[*].models[*].mse_u/mse_v, area_share, n_cycles` | 否 |
| C3 | 同上 §6 分层表；f5_masked_sensitivity.json strata | 分层行给出单种子值（如陆地 A 0.90317 / S 0.90850）而未标明为 s42 | 按种子先开方再取均值（二值掩码后）：陆地 A 0.903329 / S 0.909238；海洋 0.753433 / 0.753743；低地 0.789735 / 0.791046；高地整体 NA（925/1000 hPa 无有效样本） | `f5_masked_sensitivity.json → strata.<k>.masked.<model>.score` | 否 |
| C4 | 所有 A vs S 区间文案（f4_phase_analysis / f5_masked_sensitivity / f6_wind_review） | bootstrap 的 L/H 由均分排序决定（本数据恰好 A 低） | 方向按模型名固定：分析场收益 r = 100×(S−A)/S（正值 = A 更好），风退化 100×(A−S)/S（正值 = A 更差）；每个结果带 numerator / reference / unit；本数据数值不变 | `*.A_vs_S_*bootstrap → numerator, reference, unit, fixed_by` | 否 |
| C5 | f7_candidate_registry.json（phase1a_1） | F7 条件由排序得到的 both_seeds_favour_A 等标志判断 | 新增独立 f7_shadow_decision.json：按具名分数逐对检查 A_s < S_s，并与 r、区间、F1–F6 一致；与旧登记一致（不改旧 registry） | `f7_shadow_decision.json` | 否 |
| C6 | f5f6_forward.json（phase1a_1 恢复版） | 恢复摘要中写死 GPU 3 / UUID / 耗时，strata 布尔化 | R2：正常结束与恢复共用 summarize_forward；设备 / 耗时只来自本次 header / 日志，缺失为 null 并标来源；v1 文件显式转换 strata_den（原始格点数 → cos-lat 面积） | `r2_rebuild_identity.json` | 否 |
