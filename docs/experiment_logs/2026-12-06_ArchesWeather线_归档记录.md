# ArchesWeather 线归档记录

| 字段 | 内容 |
|---|---|
| 实验 ID | **ArchesWeather 线（整线归档）**：阶段 1 复现 F1–F7；其背景家族（T2M 三族、全状态两族）；消费这些背景的全部实验 single_da_00–11、cycling_t2m_01–06、cycling_full82_01–02、step2–5、S1–S4 合成观测诊断、traditional_da_v1 |
| 日期 | 归档决定与记录：**2026-12-06**。线的运行区间：2026-10-27 ~ 2026-11-18 |
| 状态 | **已归档**（用户 2026-12-06 决定）。证据、权重与脚本原位保留；不再重生成其背景、不再在该线上开展后续实验。延续线只剩 AIFS（single_da_12、step6–8） |
| 配置与模型版本 | ArchesWeather-M，6 h 时效，1.5°（240×121）。冻结包 `outputs/forecast_freeze/archesweather_250k_20261031/`：checkpoint sha256 `267641ee…`、config `5252c5e3…`、statistics `9e618417…`；geoarches head `fb2285fc…` + worktree patch `630acb76…`（本机 2026-12-05 重放 clone + patch，diff sha 一致） |
| 数据与时段 | ERA5 1.5°（WB2 240×121 面积平均）1998–2023；DA 训练 2018–2020 / 验证 2021 / 测试 2022，2023 为循环确认时段 |
| 比较臂 | 背景质量：AIFS-single-1.1（N320 → 0.25° → 1.5°）vs ArchesWeather-M；DA：single_da_12（AIFS 背景）vs single_da_09（ArchesWeather 全状态背景，损失平衡） |
| 指标与单位 | T2M RMSE（K）；P2 为 1458 配对时次口径，DA 为全年 6 h 周期口径 |
| 证据路径 | §3 |
| 结论 | §4 |
| 未验证项 | §7 |

本记录只做归档与指引；各实验的原始记录不改写。

> **2026-12-11 更正**：§2（"`bg_t2m_*` 不再重生成"）、§5 第 4 条与 §6（"da_12 缓存自建、不依赖 warmup / AIFS 链不再触碰 ArchesWeather 数据文件"）
> 对 da_12 的**数据集**不成立：`MultivarMetarDataset → FullStateInputDataset → LazyArchesDataset` 以 T2M 两族
> （train/val）的清单为索引并据此建采样缓存，缺它们时训练与 2021/2022 评估都构造失败。迁移必做数据因此加回
> T2M 两族、legacy 采样缓存与 METAR token 缓存；`bg_t2m_test_2022` 与全状态两族仍不必重生成。原文保留，见
> [`2026-12-11_ArchesWeather归档范围更正_da12活依赖_复核记录.md`](2026-12-11_ArchesWeather归档范围更正_da12活依赖_复核记录.md)。

## 1. 归档理由

1. **P2 配对（2021 全年 1458 时次）**：T2M AIFS **0.42977** vs ArchesWeather **0.44139**（ratio 0.974），82 通道中 81 个 AIFS 更好——背景质量 AIFS 胜（`2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md`；`experiments/aifs-background/p2_paired82/results.json`）。
2. **DA 层面**：da_12 2021 全年 DA s42 / s43 **0.375869 / 0.376055**（NC 0.377711 / 0.377732；背景 0.42981）vs da_09 **0.434938 / 0.435161**（背景 0.441409）。两条线的训练配置不同（损失平衡、邻居调度等），不是严格消融，但方向与量级与 P2 一致。
3. da_12 线随后完成 NC 匹配、跨年确认（2022 每日 00Z）、82 通道观测收益、留出站实测验证（step7 / step8），全部以 AIFS 背景为前提；ArchesWeather 线没有后续计划中的实验。
4. 用户 2026-12-06 决定：后续实验不在 ArchesWeather 上展开，整线归档。

## 2. 归档范围与处置

| 类别 | 内容 | 处置 |
|---|---|---|
| 复现工作区 | `experiments/archesweather-reproduction/`：README、LOCAL_REPRO_NOTES.md、patches、scripts、stats、`data_manifests/`、swanlogs 归档（geoarches 克隆与其 `.venv` 为忽略项） | 原位保留；README 顶部加归档指引 |
| 冻结包与契约 | `outputs/forecast_freeze/archesweather_250k_20261031/`、`outputs/forecast_contract/arches250k_real_20201031/`、`configs/forecast/archesweather_6h_contract.json`、`docs/FORECAST_INTERFACE.md`、归一化 `outputs/normalization/arches_train_2018_2020.json` | 原位保留（均在搬运集） |
| 背景家族（可再生，新机未重生成） | `outputs/bg_t2m_{train_2018_2020,val_2021,test_2022}`（别名 `arches_backgrounds_*`）、`outputs/single_da_05_input82_ablation/backgrounds`、`outputs/fullstate_backgrounds_test_2022` | **不再重生成**；指纹存档在 `experiments/archesweather-reproduction/data_manifests/backgrounds/`；两个悬空别名链接保留 |
| 生成 / 校验脚本 | `scripts/generate_arches_backgrounds.py`、`generate_full_state_backgrounds.py`、`generate_arches_val_test.py`、`validate_arches_m2*.py`、`verify_arches250k_background.py`、`prepare_arches_norms.py`、`supervise_arches_preparation.py`、`migration_check_backgrounds.py` | 原位保留，不再运行（复现配方） |
| 消费这些背景的实验 | single_da_00–11、cycling_t2m_01–06、cycling_full82_01–02、step2–5、S1–S4、traditional_da_v1（静态 3D-Var / LETKF，用 da_09 权重与 da_05 背景） | 结果、权重、记录原位保留；权重依赖见 `docs/EXPERIMENTS.md`「权重依赖」 |
| 依赖的测试 | `tests/test_single_cycle_training.py` 两项、`tests/test_single_cycle_resume.py` 一项（读 `arches_backgrounds_train_2018_2020/manifest.json`） | 标记 skip，原因指向本记录；套件预期 **181 通过 / 3 跳过** |
| 迁移计划 | 指南 §5.2（ArchesWeather 背景）、§5.3 / 5.4（da_06 线的 METAR 与采样缓存预热）、§8 第 5 项（背景逐位对账） | 从必做项移除；命令保留为复现配方 |

## 3. 证据路径

- 叙事：`docs/EXPERIMENT_REGISTRY.md` 阶段 1（F1–F7）、阶段 2（single_da_00–09）、阶段 3（cycling）；索引 `docs/experiment_logs/README.md` 中 2026-10-27 ~ 11-18 的相关行。
- 复现：`experiments/archesweather-reproduction/LOCAL_REPRO_NOTES.md`、`README.md`、`data_manifests/`。
- P2：`docs/experiment_logs/2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md`；`experiments/aifs-background/p2_paired82/results.json`。
- 数值锚点汇总：`docs/MIGRATION_GUIDE.md` §8。
- 传统 DA：`docs/experiment_logs/2026-11-16_traditional_da_v1_传统DA对比_汇总报告.md`。

## 4. 结论

ArchesWeather 作为本项目的背景模型与复现对象，已完成其使命并整线归档：证据链完整（权重、指标、报告、清单指纹均在搬运集与 git 中），但不再重生成其背景、不再开展依赖它的实验。项目今后的数据与实验线只围绕 AIFS 背景（single_da_12 及其后续）。

## 5. 归档后仍与 ArchesWeather 耦合的活依赖

这些不属于归档范围，但会影响 AIFS 线在新机上重跑背景（指南 §5.5 / 5.6）：

1. **`experiments/aifs-background/run_aifs_background.py` 的 `REF_NPZ`**（ArchesWeather 全状态背景 `state_20180101T00.npz`）只取其 `latitude / longitude / pressure_hpa` 作网格参照。**已于 2026-12-06 解耦**：改为脚本内常量 `LATITUDE = linspace(90, −90, 121)`、`LONGITUDE = arange(240) × 1.5`、`np.array(PRESSURES)`——与 `generate_full_state_backgrounds.py` 写入 npz 的表达式逐字相同；验证：与搬运集里一个 ArchesWeather 生成的 npz 逐位相等（float64），与 `full_state_data.PRESSURE` 逐位相等（int64），按新写法写出的 npz 通过 `read_state()`，加载器对错误纬线轴的拒绝照旧。
2. **（同日更正）`train_year_prep.sh` 的 P2 验收门不依赖 ArchesWeather 的数据文件**：它只等待 `p2_final.log` 的 `P2 FINAL DONE` 标记（已在搬运集）并读取**已入库**的 `p2_paired82/results.json`（n = 1458，0.42977 vs 0.44139）做完整性断言；`verify_smoke_rmse` 读的是 ERA5 1.5° 参考（只是文件位于名为 `archesweather-reproduction/data` 的目录）并对绝对阈值 0.65 判定。归档记录首版把它写成"须改为只对 ERA5"，属误判，无需改动。只有重跑 P2 本身（`eval_p2_paired82.py`）才需要重生成 `bg_t2m_val_2021`，而 P2 结果已归档。
3. **P2 门**（`eval_p2_paired82.py`）以 ArchesWeather T2M 2021 背景为基线；结果已在搬运集（`p2_paired82/`），无需重跑。若要重跑需重生成 `bg_t2m_val_2021`（旧机实测不到 10 分钟 GPU）。
4. `scripts/warmup_da_cache.py`、`scripts/prepare_multivar_metar.py` 属 da_06 线；da_12 的观测缓存由 `MultivarMetarDataset` 懒加载自建，不依赖它们。
5. **geoarches 环境**仍被 `prepare_era5_2023_arco.py`（指南 §5.1 的 2023 分片）与传统 DA 的运行脚本引用；本机 2026-12-05 已建（torch 2.13.0），保留。

## 6. 对迁移计划的影响

- §5.2 不再做：省去 T2M 三族 + 全状态两族背景（约 60 GB、GPU 约 1.5 小时）与逐位对账；`migration_check_backgrounds.py` 在新机预期退出码 2（家族缺失）。
- §5.3 / 5.4 不再做（da_06 线）；da_12 的 METAR 缓存在首次运行时自建。
- §8：pytest 预期 **181 通过 / 3 跳过**（归档提交时实测：181 passed, 3 skipped）。
- 仍需：era5_240 1.5°（AIFS 线的参考与验收门都读它）、AIFS 输入与背景（§5.5 / 5.6）；`REF_NPZ` 已解耦（§5 第 1 条），AIFS 链在新机上不再触碰任何 ArchesWeather 数据文件。

## 7. 未验证项

- 解耦后的 `run_aifs_background.py` 只做了导入、常量等价与 npz 往返验证，尚未在新机用真实输入跑完整链（§5.5 / 5.6 待做）。
- 归档后未在新机重跑任何 ArchesWeather 相关脚本（按定义不再运行）。
