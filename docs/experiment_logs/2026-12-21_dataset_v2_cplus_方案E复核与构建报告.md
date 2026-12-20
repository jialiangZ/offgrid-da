# dataset_v2_cplus ｜ 方案 E-v2 复核与构建报告（D4.2 独立验证 → D5.0–D5.3 自动构建）

| 项 | 值 |
|---|---|
| 实验 ID | `dataset_v2_cplus`（Dataset V2，方案 E-v2；计划 [`docs/DATASET_V2_PLAN_E_D42_D53.md`](../DATASET_V2_PLAN_E_D42_D53.md) @ `216bb6b`，Issue #6；接续 E-v1 [D4.1 报告](2026-12-21_dataset_v2_cplus_方案E数据构建与冻结报告.md) 与 [C+ 审计](2026-12-20_dataset_v2_cplus_数据可用性与扩充成本审计报告.md)） |
| 报告日期 | **2026-12-21**（首版：D4.2 裁决 + D5.0 首月验收）；运行区间 2026-12-21 02:00 → （D5 进行中，见 §5 逐阶段状态） |
| 计划 / 代码版本 | 计划提交 `216bb6b41347ffd23be3b09b72e54f33405c5079`（`pull --ff-only` 自 `db0f292`）；**预注册 + 实现提交 `9737e79`**（先于任何新增验证）；D4.2 裁决提交 `e6bd5f4`；运行代码签名（流水线源文件 sha）见 §4 放行记录；交付 SHA 见提交后交接 |
| 运行根 | HDD `/home/user/hdd/jialiang/offgrid-da/data/dataset_v2_plan_e/20261221b/`（逻辑 `outputs/dataset_v2_plan_e/20261221b/`，设备标记 + realpath 守卫）；E-v1 运行 `20261221/` **只读复用**（2019 校准前向文件、台账结转）；旧 FAIL、旧阈值 `thresholds_locked_v1.json`、旧报告、旧权重、V1.0.1 全部保留 |
| 配置与模型版本 | AIFS-single-1.1 ckpt sha256 `6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`；旧链 `run_aifs_background.py` / `prepare_aifs_inputs.py` 未修改；AIFS venv torch 2.8.0+cu128 / anemoi-inference 0.6.3 / earthkit-regrid 0.4.0 / bf16 autocast；重网格权重矩阵 sha 逐次记录；GPU 3 `GPU-7f325da3-…`（验证与 D5）与 GPU 2（回归测试）按 UUID/索引钉死 |
| 数据与时段 | 校准：2019 年 1/4/7/10 月 5、20 日 × 00/06/12/18 UTC = 32 周期（E-v1 的 A0/A1/B0 前向只读复用，96 新-新比较）；验证：**2020 年**同设计 32 个全新周期（本地 2020 原始帧白名单复用；A 两次 + 重启进程 B 一次）；旧背景 `bg_aifs_train_2020/state_*.npz`（da_12 组装清单 sha 作来源签名）仅作漂移对账。无观测读取；2022–2025 数值零读取 |
| 比较臂 | 每周期 3 对新-新（A0A1、A0B、A1B）+ 3 对新-旧；复核 = 新进程 R0 对该周期预先固定的 A0 |
| 指标与单位 | 逐通道（82）× 逐指标：\|bias\|、RMSE、空间 \|Δ\| P99、P99.9（四项主判据）、空间 abs_max（仅报警），物理单位，cos-lat 面积权重；阈值 `T[c,m] = 2 × quantile(96 值, 0.999, linear)`，零分位 → 严格零；超限 = 严格大于 |
| DA 标注 | 背景 AIFS-single-1.1 +6 h（帧 t−12 h / t−6 h）；无观测更新、无 NC/DA 推断、无训练、无评分、无预报 |
| 证据路径 | 小表 [`dataset_v2_plan_e_tables/`](dataset_v2_plan_e_tables/)（`release.json`、`thresholds_e2.json`、`calibration_e2.json`、`validation_2020_*`、`fault_injection.json`、`recompute_d41.json`、`offline_regression.json`、`acceptance_v2.json`…）；HDD 运行根各子目录；复算命令 §7 |
| 结论 | **D4.2a 复算全部重现（31/19,680、36、55；复核 31 次 = 8 持续 + 25 新增 = 33 为全量重扫）；D4.2b E-v2 阈值锁定（2019，96 比较）、合成故障 17/17、2020 独立验证 VALIDATED（32/32 周期、39,360 项主判据零超限、1 项 abs_max 报警、无漂移）、离线回归通过 → READY_FOR_D5（签名 `50ff4ef1…`，后因 ERA5 目录创建缺陷修正并重跑回归后以新代码签名重签，见 §4）。D5 按状态机自动执行：D5.0 → D5.1 → freeze → prep2023 → seal。逐阶段状态见 §5。** |
| 未验证项 | 见 §6 |

---

## 0. 首页回答

| 问题 | 回答 |
|---|---|
| **旧 31/33 到底是什么** | 从原件（`calibration.json`）重算：验证新-新超限 **31 / 19,680**（48 对 × 410 项；bias 15、RMSE 3、max 13；涉及 11/16 周期；q_100 14 项），校准新旧 36、验证新旧 55——全部重现。31 个触发项各做了一次新进程复核（31 次，11 个周期）：复核对（R0 vs A0）全量重扫得 **33** 项 = 8 项原触发持续 + 25 项复核对自身新增；"31 变 33"的说法不成立，列为勘误。 |
| **替代规则的精确数** | E-v2 定义（绝对 bias、线性分位、严格大于）：仅 2019 年 5 日校准（48 比较）P99.9×2 → 验证集 **3/410**；合并 5/20 日（96 比较）→ **0/410**；合并阈值在同一合并数据上 0/410 不证明泛化。旧报告"2/410"来自粗略内联计算，列为勘误。分母：410 = 82 通道 × 5 指标格（任一对超限即计）；19,680 = 48 对 × 410 逐对项；周期 16。 |
| **E-v2 校准与验证** | 阈值由 2019 年 32 周期 × 3 对 = 96 个新-新比较锁定（LOCKED）；2020 年 32 个新周期：身份项全过、96 对新-旧来源签名全部核验、**首检主判据零超限**（39,360 项）、1 项 abs_max 报警（q_250，4.81e-6 vs 4.61e-6 kg/kg，31.5°N 75°E，邻域均值仅为峰值 1/8，无固定位置重复）、0 次复核、新旧偏差方向最大同向 23/32（< 30，无漂移复核）→ **VALIDATED**。GPU 863.8 s。 |
| **放行机制** | 放行记录 `release/release.json` 签名绑定：E-v2 计划 SHA、E-v1 计划 SHA、流水线代码 sha、输入清单、阈值、设备环境、状态、验证/复算/故障注入/离线回归证据 sha；`require_ready()` 为 CLI、库、恢复、队列共用的唯一门禁；`ratify-thresholds` 已撤回；阈值文件存在、任意 authority 字符串、旧 acceptance.json 均不能放行（测试覆盖）。状态机 CALIBRATING → LOCKED → VALIDATED → READY_FOR_D5；FAILED 终态。 |
| **D5 调度** | 串行状态机 `supervisor.py` 以 systemd 用户单元运行（`Restart=on-failure`，`StartLimitBurst=3/小时`，成功/BLOCKED/拒绝即退出不重启）；每阶段在 tmux 中执行；单实例锁；持久阶段记录；STOP 在安全边界暂停；BLOCKED 不复活；每阶段至多 3 次尝试；完成判定以证据为准（非 marker）。D5.0 仅下载 2008-01；D5.1 下载领先 ≤ 1 月；freeze 逐月 ID 精确比对 120 份清单；prep2023 需 NC_READY。合成夹具演练（顺序、首月失败阻断、STOP、BLOCKED、锁）通过。 |
| **资源** | E-v1 结转：GPU 0.197 h；D4.2 GPU 0.240 h（上限 1）；外部传输 5.33 GiB（两次测试缺少 download 桩导致意外下载 2008-01 帧，已记账、23 帧保留复用）；D5 消耗见 §5 账本。 |

---

## 1. D4.2a ｜ 可复现复算与代码修复

- **复算来源**：`20261221/calibration/calibration.json`（原件，含每对每通道逐指标记录与复核记录）、`thresholds_locked_v1.json`、`calibration_summary.json`、服务器日志；不按行号猜测。输出逐对明细表 `pair_channel_stats_with_ids.csv`（显式配对标识 A0A1 / A0B / A1B / *_old，原件键 `new_new:A0` = A0 vs A1）。
- **重现结果**：`recompute_d41.json` → `status: reproduced`。
- **复核账目**：31 触发 → 31 次复核（11 唯一周期）；原触发在复核对中持续 8 项；复核对新增 25 项；合计 33（全量重扫）。新实现每周期至多一次新进程复核，首次与复核分别列出，不覆盖同名文件（`A`, `A_2`, … 尝试目录）。
- **系统偏差定义**：每周期固定 B0 对旧背景，逐通道正/负/零分别计数（零不计方向），不把共享前向的三对当独立样本。
- **替代规则机器表**：`e2_thresholds_day5_only_2019.json`、`e2_thresholds_merged_2019.json`；仅 5 日 vs 合并分列。
- **勘误**（已写入 `recompute_d41.json` 与本报告）：①"31 → 33"；②"2/410"。

## 2. D4.2b ｜ E-v2 锁定与 2020 独立验证

| 项 | 结果 |
|---|---|
| 校准（2019） | 32 周期 × 3 对 = 96 比较；身份项全过（帧 sha、checkpoint、权重矩阵、网格一致）；阈值 `thresholds_e2.json` sha `1422a6bc…`（内容校验）/ 文件 sha `3cb53359…`（放行绑定）。关键通道 abs_max 界：2t 0.120 K、10u 0.174 m/s、msl 10.2 Pa、t_850 0.109 K、u_500 0.313 m/s、z_500 6.61 m²/s²、q_850 1.00e-4、q_100 1.53e-7 kg/kg、w_500 0.0427 Pa/s；q_100 噪声/场标准差中位 0.018。 |
| 合成故障（读 2020 前） | `fault_injection.json` 17 例全过：身份失败、缺件、NaN、主项超限未复核、复核清除→通过+报警、复核仍超限→失败、复核新增→失败、仅 abs_max→报警非失败、固定位置重复→阻断、指标分级、严格大于、零界严格、空校准拒绝、负/NaN/覆盖不全阈值拒绝。 |
| 验证（2020） | 32/32 周期 PASS；首检 96 对 / 39,360 项：主判据超限 0、报警 1；复核 0 次；新-旧 96 对来源签名全部核验（da_12 清单），主判据超限 0（仅列示）；新旧偏差方向逐通道最大同向 23/32；GPU 3，863.8 s（0.240 h），墙钟 966 s。 |
| 离线回归 | `CUDA_VISIBLE_DEVICES=2`：首次 **409 过 / 1 跳过 / 43 取消选择 / 0 失败**；目录修正后重跑 **410 过 / 1 跳过（设备守卫：钉卡忙）/ 43 取消选择 / 0 失败**（最终绑定）；新增 `test_dataset_v2_plan_e_v2.py` 23 项 + `test_dataset_v2_plan_e.py` 27 项 = 50 过。 |

## 3. 调度、预算与安全

- 监督服务：`systemd-run --user --unit=plan_e_supervisor --property=Restart=on-failure --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 --setenv=OFFGRID_DA_PLAN_E_RUN_ID=20261221b bash scripts/dataset_v2_plan_e_supervisor.sh`；阶段顺序 d50_download（仅 2008-01）→ d50 → d51 → freeze → prep2023 → seal2023；`supervisor/stage.json` + `history.jsonl` 持久记录；单实例 `flock`；每阶段至多 3 次。
- 子进程显式运行根（`OFFGRID_DA_PLAN_E_RUN_ID`）；`ensure_run_root` 拒绝只读运行 id；所有库入口经 `require_ready()`。
- 预算：总额不重置——外部 4 TiB（含重试）、GPU 36 h（已用 0.197 + 0.240）、HDD 峰值 1 TiB、NVMe 32 GiB；账本 `ledger/events.jsonl` 含 E-v1 结转；每月开工前 `check_budget`。意外测试下载 5.33 GiB 已计入。
- GPU：仅物理 2/3，`CUDA_VISIBLE_DEVICES` 钉死；回归测试亦钉卡（此前两次全套回归未钉卡，4 项小型 H6 GPU 测试可能在默认设备 0 上各运行数秒——记为规则偏差，已纠正）。

## 4. 放行记录

- 首次 READY 写入（签名 `fa7cb8a3…`）把阈值绑定为内容校验而非文件 sha，其自身门禁判为证据漂移、从未可用；在任何 D5 产物存在前以 `--reissue` 重签（签名 `50ff4ef1…`，`superseded_signature` 记录）。
- 随后发现 `era5.py` 未创建 `era5/full` 与 `era5/staging` 目录（WB2 `job()` 的 rename 失败，D5.0 下载阶段第 1 次尝试退出码 1）；修正后流水线代码 sha 变化 → 按"签名漂移"规则（门禁拒绝旧记录）重跑离线回归（410 过 / 1 跳过 / 0 失败）并重签 READY（`6bf62b3c…`）。第二次：两次意外测试下载的帧从 pytest 暂存目录移入运行根时带入了 2 个悬空符号链接，使 `d50_download` 连续 3 次退出码 1 → 监督服务按规则写出 `BLOCKED_SUPERVISOR` 并退出（不复活）；修正（悬空链接视为非帧并清除、回归测试新增用例）、再次重跑离线回归（411 过 / 1 跳过 / 0 失败）并重签。**最终放行签名 `bc0e0cd23b86b3c6…`（取代链 `50ff4ef1…` → `6bf62b3c…`），流水线代码 sha `61df287470e8987a…`**；人工清除 BLOCKED（账本记录原因）后重启监督服务。此三次重签均发生在任何 D5 产物（月份 marker / PUBLISHED）存在之前。

## 5. D5 逐阶段状态

（随构建进度更新：D5.0 / D5.1 / D5.2 / D5.3 / 账本 / 失败与重试 / 恢复点）

## 6. 未验证项 / 限制

（最终填写）

## 7. 复算与恢复命令

```
.venv/bin/python scripts/dataset_v2_plan_e.py d42a                                   # D4.1 复算（只读 20261221/）
.venv/bin/python scripts/dataset_v2_plan_e.py calibrate-e2                           # E-v2 阈值锁定 + 合成故障
tmux new-session -d -s plan_e_val20 'cd <仓库> && .venv/bin/python scripts/dataset_v2_plan_e.py validate-2020 --gpu 3'
tmux new-session -d -s plan_e_regr 'cd <仓库> && CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m pytest tests -q -m "not slow and not requires_gcs" …'
.venv/bin/python scripts/dataset_v2_plan_e.py issue-ready --regression <json>
systemd-run --user --unit=plan_e_supervisor … bash scripts/dataset_v2_plan_e_supervisor.sh   # 串行 D5
.venv/bin/python scripts/dataset_v2_plan_e.py status                                 # 阶段、预算、放行状态
# 暂停：touch outputs/dataset_v2_plan_e/20261221b/STOP（安全边界暂停）；恢复：rm STOP；阻断：BLOCKED_* 文件需人工清除
```
