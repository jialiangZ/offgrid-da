# Implementation Status

**更新：2026-12-02**（原 Round-1 快照已被取代；本文件现维护当前能力地图；2026-12-02 按 11-15 复核结果更正 step4/obs_diagnostics 两行并补 AIFS/传统 DA 行）。

## 当前能力（按数据流）

| 环节 | 状态 | 关键模块 / 位置 |
|---|---|---|
| 数据源接入（ERA5/METAR/Pangu 审计） | ✅ | `src/offgrid_da/data/{metar,observations,qc}.py`；DATA_AUDIT.md |
| 预报模型（ArchesWeather-M 6h，320k 步含 AR 微调） | ✅ | `experiments/archesweather-reproduction/`；F1–F7 |
| 预报冻结契约（sha256 钉死） | ✅ | `configs/forecast/archesweather_6h_contract.json`、FORECAST_INTERFACE.md |
| 82 通道背景生成 + 归一化 | ✅ | `scripts/generate_full_state_backgrounds.py`、`outputs/bg_t2m_*` |
| 五变量 METAR 观测接入 | ✅ | `src/offgrid_da/data/metar_multivar.py`（single_da_06） |
| 单周期神经 DA（dim128 交叉注意力，82 进 82 出，误差配权损失） | ✅ | `scripts/{run_error_balanced_pipeline,train_error_balanced}.py`（single_da_09） |
| Cycling DA（t2m 线 + full82 线，free/NC/DA 对照） | ✅ | `outputs/cycling_*`；24×5d、24×15d |
| 观测诊断（创新量分解 + 合成观测四臂对照） | ✅ | `outputs/obs_diagnostics_2021`、`outputs/step2_*`（2026-11-08~09） |
| 合成观测 DA 匹配训练 | ✅ | `scripts/train_step2_synthetic.py` |
| 2023 独立确认 | ✅ DA −1.3% vs free（2.280/2.282 vs 2.311，双种子/留出站/区域一致） | `outputs/cycling_t2m_06_confirm_2023` |
| 观测替换诊断（零创新/打乱/注意力关）+ 空间分层 | ✅ 收益全走注意力、位置净贡献 0、集中 <300km 桶 | `outputs/step3_*`（方案 §五/§六） |
| 脉冲响应探针 | ✅ 稠密区 400km / 稀疏区 1200km 足迹 | `outputs/step3_impulse` |
| 延长训练预算检查（§四）| ✅ 双臂收回缺口 5%/9.5%，步数非主因 | `outputs/single_da_10_budget_extension` |
| 噪声剂量-响应（§八扩展①）| ✅ 噪声剂量闭合合成→真实差距 67–75%（分片线性交点 k≈0.78–0.83，PCHIP 0.85–0.90；2026-11-15 复核更正，原记 k≈0.95 在任何标准内插下不可复现） | `outputs/step4_noise_response`；注册表 S4 |
| 预报模型升级（AIFS 质量上限线） | ✅ P0–P4 全链完成（2026-11-19）：P2 1458 配对 T2M 0.4298 vs 0.4414；P3 4 臂 DA 0.3759/0.3761、NC 0.3777/0.3777；2022 DA 0.3490/0.3492；✅ 观测边际跨年复核（2026-12-02）：2022/2021 每日 00Z Δ = RMSE(NC) − RMSE(DA) 0.00234/0.00242 K，区间在零上；✅ 留出站实测验证 + 露点屏蔽（2026-12-02）：站测参考 G = 0.0095 K（区间在零上），屏蔽露点后 DA 劣于 NC（推理期依赖）；未做 AIFS +6h 起报 / 循环反馈 | `experiment_logs/2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md`、`experiment_logs/2026-12-02_single_da_12_AIFS单周期同化结果复盘.md`、`experiment_logs/2026-12-02_single_da_12_NC匹配与跨年观测增益_结果报告.md`、`experiment_logs/2026-12-02_step8_留出站实测验证与露点屏蔽消融_结果报告.md`、`configs/forecast/aifs_single_1_1_6h_contract.json` |
| 传统 DA 基线（静态 3D-Var / LETKF-pbc） | ✅ 2021/2022 全年：da_11 0.4284 < letkf 0.4391 ≈ var3d 0.4398 < 背景 0.4414；屏蔽露点后神经优势消失 | `experiment_logs/2026-11-16_traditional_da_v1_传统DA对比_汇总报告.md`、`TRADITIONAL_DA_V1.md`、`src/offgrid_da/traditional/` |

## 实验线索引

- **按日期浏览全部实验记录（2026-12-02 起）**：`experiment_logs/README.md`
- 实验目录索引（含命名规范、权重依赖）：`EXPERIMENTS.md`
- 动机/结论叙事（全部实验）：`EXPERIMENT_REGISTRY.md`
- Round-1 原始日志（2026-10-26/27，历史）：`experiment_logs/2026-10-26_round1_E1-E4_数据审计与最小管线_原始日志.md`

## 测试

- Round 1：80/80 通过（数据管线、指标、归一化、无泄漏）。
- 各实验自带验收（frozen 指纹、配对初始化、无观测恒等、观测敏感性检查），
  见各实验目录 `acceptance.json` / `status.json`。

## 核心数字速查

| 量 | 数值 | 出处 |
|---|---:|---|
| 2021 背景基线 T2M RMSE | 0.441409 K | single_da_01 |
| 真实观测 DA（seed42/43）| 0.43494/0.43516 K | single_da_09 |
| 合成观测 DA | 0.42928/0.42969 K | step2_synthetic_da |
| 合成+局地基线（理想天花板）| 0.41720 K | step2_local_baseline |
| 创新量噪声占比 | 95.6%（d 占创新量方差；r 5.2%；2026-11-15 更正，原记 94.8% 实为 1−SNR） | obs_diagnostics_2021 |
| 零创新观测（仅位置）| ≈背景（位置净贡献 0）| step3_obs_content |
| 收益空间分布 | <300km 桶 −3.1%/−5.6%（占 25.5% 格点）| step3_spatial |
| 延长训练收回缺口 | real 5% / syn 9.5%（步数非主因）| single_da_10 |
| 噪声剂量闭合点 | k≈0.78–0.83（线性）/ 0.85–0.90（PCHIP）；原记 k≈0.95 不可复现 | step4_noise_response |
| 2023 确认 cycling | DA 2.280/2.282 vs free 2.311（−1.3%）| cycling_t2m_06 |
