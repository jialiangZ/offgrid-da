# ArchesWeather 线归档范围更正：da_12 对 T2M 背景两族的活依赖

| 字段 | 内容 |
|---|---|
| 实验 ID | 复核对象：ArchesWeather 线归档记录（2026-12-06）§2、§5 第 4 条、§6。受影响的延续线：single_da_12（AIFS 背景）及 step6–8 |
| 日期 | 2026-12-11（复核与记录同日；起因是当日开始 1.5° 数据重备，见 [`2026-12-11_1p5数据重备_运行记录.md`](2026-12-11_1p5数据重备_运行记录.md)） |
| 状态 | ✅ 已完成（只读复核 + 不写数据的构造实测）。两族背景的重生成在运行记录里跟踪 |
| 配置与模型版本 | 不适用（无训练、无推理）。代码位置以行号引用；当日提交见 §4 |
| 数据与时段 | 不适用 |
| 比较臂 | 不适用 |
| 指标与单位 | 不适用。判据是"数据集对象能否构造、样本数是否为 train 4384 / val 1460" |
| 证据路径 | §4 |
| 结论 | §3 |
| 未验证项 | §5 |

## 1. 被更正的表述

归档记录里有三处相关表述：

- §2：背景家族 `outputs/bg_t2m_{train_2018_2020,val_2021,test_2022}`（别名 `arches_backgrounds_*`）——"**不再重生成**"；
- §5 第 4 条："`scripts/warmup_da_cache.py`、`scripts/prepare_multivar_metar.py` 属 da_06 线；da_12 的观测缓存由 `MultivarMetarDataset` 懒加载自建，不依赖它们"；
- §6："§5.2 不再做 … §5.3 / 5.4 不再做（da_06 线）… AIFS 链在新机上不再触碰任何 ArchesWeather 数据文件"。

仍然成立的部分：AIFS **背景生成链**（`run_aifs_background.py`、`assemble_aifs_backgrounds.py`）不读任何 ArchesWeather 数据文件。不成立的部分：由此推出"da_12 整条线不再需要 ArchesWeather 背景"。da_12 的**数据集**仍然以 ArchesWeather T2M 两族为索引，并以它们构建采样缓存。

## 2. 代码事实

依赖链是 `MultivarMetarDataset → FullStateInputDataset → LazyArchesDataset → ArchesSingleCycleDADataset`：

1. 训练入口 `scripts/run_single_da_12.py` 与 2021/2022 评估入口 `scripts/eval_independent_2022_da12.py:119`（step6/7/8 都经它）都构造 `MultivarMetarDataset(ROOT, split, experiment=EXP)`。
2. `src/offgrid_da/data/full_state_data.py:47-53`：先构造 `LazyArchesDataset(root, split)`，并要求它的全部采样文件已存在，否则抛出 `Validated T2M/observation cache must already be complete`。
3. `src/offgrid_da/data/arches_training.py:42-47`：`LazyArchesDataset` 以 `outputs/arches_backgrounds_{train_2018_2020,val_2021}/manifest.json`（指向 `bg_t2m_*` 的符号链接）为索引，把清单的 sha256 计入 signature；采样文件写在 `outputs/da_sample_cache/<signature>/`。
4. `src/offgrid_da/data/arches_dataset.py:21-28`：`ArchesBackgroundReader` 在构造时逐个检查清单里每个 npz 存在（否则 `Invalid forecast file path`）；生成采样时读出 T2M 并校验 sha256（`:37`）。

所以，即使 AIFS 背景与组装集已经到位，da_12 的训练与评估还需要：

- (a) `bg_t2m_train_2018_2020` 与 `bg_t2m_val_2021` 两族的清单和全部 npz；
- (b) 由 `scripts/warmup_da_cache.py` 建立的 legacy 采样缓存（train 4384 + val 1460 个 `.pt`）；
- (c) 其后才可能建立的 METAR token 缓存（`MultivarMetarDataset.observation_sample` 懒加载）。

两族 T2M 的数值在 da_12 里会被 AIFS 的 82 通道状态覆盖（`full_state_data.py:87-94`），但索引、站点成员、signature 和缓存命名空间都来自它们。`bg_t2m_test_2022` 与全状态两族不在这条链上（只被已归档的 da_09/da_11 评估、cycling 系列与传统 DA 使用），确实不必重生成。

## 3. 实测与结论

2026-12-11 在新机上（两族 T2M 背景不存在）构造三个数据集对象，全部在同一处失败：

```
FAIL  LazyArchesDataset(val): FileNotFoundError: .../outputs/bg_t2m_val_2021/manifest.json
FAIL  FullStateInputDataset(val, da_12): （同上）
FAIL  MultivarMetarDataset(val, da_12): （同上）
```

结论：

1. **归档范围不变**（不再在 ArchesWeather 上开展实验），但"迁移必做数据"要加回三项：T2M 背景两族（train/val，4384 + 1460 个 npz）、legacy 采样缓存（5844 个 `.pt`）、METAR token 缓存。
2. 指南 §5.2 里 T2M 的两条命令（train、val）因此是必做项而不是"仅复现配方"；`bg_t2m_test_2022` 与全状态两族仍不必做。§5.3/5.4 对 da_06 的归档不变，但 da_12 需要等价的 `warmup_da_cache.py` 与 token 预热（新脚本 `scripts/warm_metar_tokens_da12.py`）。
3. 重备的顺序约束：era5_240 → T2M 两族 → legacy 采样缓存 → METAR token；AIFS 输入/背景可与后两者并行，但组装集必须在 token 预热之前完成（`MultivarMetarDataset` 构造时读 da_12 的背景清单）。

## 4. 证据路径

- 构造实测的完整输出：`outputs/data_rebuild_1p5/review_2026-12-11_dataset_construction.txt`。
- 重备完成后的反向验证：`outputs/data_rebuild_1p5/reconciliation.json` 的 `legacy_sample_cache` 一项（构造成功且 train 4384 / val 1460），由 `scripts/rebuild_1p5_check.py --phase inventory` 生成。
- 代码行号见 §2；当日提交：`git log --since=2026-12-10 -- scripts/prepare_data_1p5.sh`。
- 被更正的记录：[`2026-12-06_ArchesWeather线_归档记录.md`](2026-12-06_ArchesWeather线_归档记录.md)（原文不改，顶部已加指引）。

## 5. 未验证项

- T2M 两族在 Blackwell + torch 2.13.0 上能否推理、是否与旧机逐位一致：要等重备的 `t2m` 阶段出结果（归档记录 §7 也列为未验证）。验收以数值锚点为准（2021 全年 T2M RMSE 对 era5_240，da_09 背景口径 0.441409）。
- signature 变化对"续训旧 checkpoint"的影响：`scripts/error_balanced_trainer.py:163` 要求 `prep["signatures"] == dataset.signature`，而 legacy signature 含 T2M 清单的 sha256、数据集 signature 含 AIFS 组装清单的 sha256。两份清单再生后 sha256 必然变化（AIFS 背景跨次运行不逐位可复现），所以旧的 `preparation*.json` 签名失效：**评估不受影响**（评估脚本只加载权重与同目录的 `config.json`，不校验数据签名），但旧的训练臂不能用 `--resume` 续训；新训练会由 `run_single_da_12.py:73-80` 重写 `preparation.json`。这一点只读过代码，未实测续训。
