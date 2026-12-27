# AI4DA 核心分析与预报评估规范（WeatherBench 2 风格）

**2026-12-26 用户决定**：后续研究报告采用七类可与主流天气评估体系对话的物理指标；J 保留为内部训练、选模与已预注册消融指标，不再作为唯一论文主指标。适用 offgrid-da；不改历史科学合同、裁决、模型/训练损失、数据权限、AIFS 版本或预算。

参考：[WeatherBench 2 (Rasp et al., 2024), §4.6 Table 3](https://doi.org/10.1029/2023MS004019)；[AIFS-single-1.1 官方验证](https://huggingface.co/ecmwf/aifs-single-1.1)；[HealDA v2 §3.9](https://arxiv.org/html/2612.15734v1#S3.SS9)；[DADA](https://arxiv.org/html/2610.03172v1)。WB2 的 TP24h 为第八项，这里不纳入当前 82 通道分析场主指标。以下为 **WB2 风格、项目统一评估口径**，并非宣称不同数据/网格/初始化的公开 WB2 结果可直接比较或逐位相同。

## 1. 固定七类核心变量

| 指标 | 通道与计算 | 单位 | 意义 |
|---|---|---|---|
| Z500 | `z_500` | m²/s² | 中层环流、天气系统演变 |
| T850 | `t_850` | K | 低层温度与热力结构 |
| T2M | `2t` | K | 地表气温 |
| WS10 | 先在**每个时间和格点**计算 `sqrt(10u²+10v²)` | m/s | 10 m 风速模长 |
| MSLP | `msl` | Pa | 气压与气旋、天气系统 |
| Q700 | `q_700` | kg/kg | 水汽输送 |
| WV850 | `u_850`、`v_850` 的矢量误差 | m/s | 低层大气运动 |

以物理 RMSE 为核心；允许报告中明确换算 Z500 位势高度（位势除标准重力 9.80665 m/s² → gpm）、MSLP hPa、Q700 g/kg，必须对所有臂及真值使用同一换算、标注单位。通道映射以冻结 `CHANNELS_SHORT` / `MT.IDX` 为准，不能手猜索引。

## 2. 统一计算口径

- 对固定时效 l、共同样本 i、格点 g，按面积权重 a_g = cos(latitude_g) 进行池化。物理量预测与 ERA5 真值处于同单位/网格/有效时刻。单标量 RMSE = sqrt(Σ_{i,g} a_g (prediction−target)² / Σ_{i,g} a_g)。每一臂同样本同掩码同分母；全量 SSE 用 float64，**先池化再开方**，不平均逐周期 RMSE；不对数值再使用 J 的归一化或组权重。
- **WS10**：分别从预测与目标的 U10、V10 求风速模长，再计算其平方误差。仅有 U/V 的边际 RMSE 或 SSE 时，无法还原速度模长 RMSE。不能用 sqrt(RMSE_U² + RMSE_V²) 或其 /sqrt(2) 冒充 WS10。
- **WV850**（WB2 deterministic wind vector RMSE）：sqrt(Σ a_g[(u_pred−u_ref)² + (v_pred−v_ref)²] / D)。在同分母条件下等价 sqrt(RMSE_U850² + RMSE_V850²)，**不除2再开方**。注意现有 `metrics.py::wind_vector_rmse` 定义含 0.5，是另一种分量平均 RMS；不能直接将其当作 WB2 WV850，也不改历史调用。保留原 U/V10、U/V850、U/V250 分量与 82 通道诊断。
- 统一比较方向：gain% = 100 × (RMSE_reference−RMSE_experiment)/RMSE_reference，正值代表改善。明确 REAL vs META（真实观测值的边际归因）、REAL vs NC（DA 总收益）、META vs NC（结构/元数据对照）。其他基线在同条件下报告。相对增益不代替绝对物理 RMSE。
- 显著性沿用每次实验事先指定的 paired block bootstrap（同一时间块的所有臂/相位/变量共同抽样，先池化 SSE 和分母再开方）；报告95% CI、样本数、年/时相及块长，不把事后补报的七指标当作已预注册的主假设或独立确认。对多指标显著性主张按新实验预注册的校正规则处理。既有 R1b 的 J 阈值与裁决一字不改。
- 测试/评审采用独立解析例或真实产物复算，特别是 WS10 同速异向例（预测 (3,4)，目标 (−3,4)，风速误差0、矢量误差6 m/s）、WV850 公式、通道身份、单位、同分母与时间配对。遵守项目科学一致性 Skill；GPU 路径直接在空闲 GPU2/3 调试，不做 CPU 预检。

## 3. 报告与预测阶段

1. 分析场（lead = 0）：七指标的 BG/NC/META/REAL（或阶段真实对应臂）物理 RMSE、两种 REAL 改善率与置信区间；附 82 通道/逐层/陆海/观测覆盖和原保护项；留出 METAR 真站 T2M/U10/V10/MSLP 的 report-equal 与 station-equal 单独报告，不将网格 ERA5 误差等同独立实测误差。
2. 预报（未来另行授权 R2 及后续）：同一个固定 AIFS checkpoint、同起报时刻、同原生写回和 rollout、同 ERA5 真值。分别绘七指标的 RMSE–lead time 与 REAL vs META/NC 相对收益曲线；主图优先 Z500/T850/T2M/WS10，完整七指标及各臂绝对误差附表。后续完整轨迹如 0、6、12、24、48、72、120、168、240h；**现 R2 探针仍仅按其独立预注册授权，不提前拓展至10天**。ACC 作为辅助（固定训练侧气候态，明确时相与公式）；有效提前期差仅在共同误差阈值/曲线覆盖允许时报告（不得外推）。确定性 AIFS-single 不强制 CRPS；集合路线另评。
3. J: 继续用于既定损失/选模和历史可比性；不是跨论文标准指标。保持旧方案/结果/通过门及封存不变。2021 仍是开发集，2023 保持封存；不得凭该规范启动 seed43、R2、任何新训练或读取未授权数据。

## 4. 当前 R1b-fix：先补一份零 GPU 分变量表（本次用户要求）

**状态（2026-12-26 补表；2026-12-27 S43_CONFIRMATION 补齐 WS10 与双种子）**：s42 六项补表见 [WB2 七指标补充报告](experiment_logs/2026-12-26_research_v2_r1b_fix_WB2七指标补充报告.md)（code `5609d8c`）；**2026-12-27 `S43_CONFIRMATION`** 已按本规范在 s42/s43 两 seed 的 2021 全量评分中保存真实逐格点 **WS10**（`sse_extra.ws10` / `physical_rmse_extra.ws10`，两路径一致 ≤3.7e-15），两 seed 同入口完成 7 指标物理 RMSE、REAL vs META/NC 逐 seed 与联合配对 CI（共享日期块、两种子收益均值）：见 [双种子复验与七指标报告](experiment_logs/2026-12-27_research_v2_r1b_fix_双种子复验与七指标报告.md)（code `70f04c3`，一致性 `42dc6699…`；小表 `experiment_logs/research_v2_r1b_fix_tables/s43_confirmation/`，裁决 `R1BFIX_DUAL_DEV_PASS`）。计算入口统一为 `src/offgrid_da/research_v2/wb2.py`（分析场与今后逐时效预报表共用；契约测试 `tests/test_research_v2_wb2.py`、`tests/test_research_v2_r1b_fix_s43.py`）；s42 六项 RMSE 与补表逐位一致（新评分增加 WS10 统计，不改旧结果）。

基线 `main@0dec43ccae186bbb3e361b4e4775a6c88ee6e687`：rev6 已正式产生 `R1BFIX_PASS_S42`。[原裁决报告](experiment_logs/2026-12-26_research_v2_r1b_fix_rev6_最终裁决报告.md) 保持不变。

服务器 agent 只读取已完成的 2021 F3 全量评分与其逐周期 SSE/分母（1,460 周期、6臂），核对原件 SHA，复用 BG/NC/META EMA/REAL EMA 形成一份新增独立补充报告：
- 直接从已有 `final_s42.json` 的物理 RMSE 及原逐周期 SSE/den 计算 Z500、T850、T2M、MSLP、Q700、WV850；以相同日期块复算按变量的 REAL vs META/NC CI。两者口径一致，保存计算脚本/实际输入原件 SHA、各臂分母与 CSV/JSON 汇总。
- 对 WS10：检查**已保存**的预测/目标风速 SSE 或配对物理 U/V 格点数据。若已有足够的同分母数据，直接计算；如果只有分量 SSE（当前公开 `final_s42.json` 仅列分量），**标注 NOT_COMPUTABLE_FROM_SAVED_SSE**，不得近似、不得重跑模型/原始评分。等下一次独立获授权的 GPU 评价时一次性加入真正 WS10：评估遍对每周期每臂调用 `wb2.speed_sse` 保存逐格点模长 SSE 到逐周期记录 `sse_extra.ws10[arm]` 与汇总 `physical_rmse_extra.ws10[arm]`，`wb2.headline_from_records` 在两键齐全时按同样的两路径一致性检查计算（单边存在则拒绝）。保留 U10/V10 分量作为当前诊断。
- 此项是既有数据的纯 CPU 统计后处理，新增 GPU=0；不修改原评分入口/历史授权或 rerun `decide`，不重新训练、不重新前向、不读取 2022/2023 数值。新增代码若需要，必须依现行 Skill/门禁进行独立、非覆盖旧输出的只读后处理；不为补指标重签历史复用链。将报告、数值小表与独立复算依据写到 `docs/experiment_logs/` 并补索引和注册表链接，提交推送后停止。
- 项目相应未来正式实验在各自计划中加入这七指标及必要 WS10 SSE，按预算一次生成所需证据；本规范不是额外 GPU 或数据授权。不要将指标选择混同模型改变。
