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
| 结论 | **D5.1 完成（120 月、14,612 对、每相位 3,653、回放全 PASS）；D5.2 NC_READY（统计一致性、重载与年份门禁通过）；D5.3 进行中。** D4.2a 复算全部重现（31/19,680、36、55；复核 31 次 = 8 持续 + 25 新增 = 33 为全量重扫）；D4.2b E-v2 阈值锁定（2019，96 比较）、合成故障 17/17、2020 独立验证 VALIDATED（32/32 周期、39,360 项主判据零超限、1 项 abs_max 报警、无漂移）、离线回归通过 → READY_FOR_D5（签名 `50ff4ef1…`，后因 ERA5 目录创建缺陷修正并重跑回归后以新代码签名重签，见 §4）。D5 按状态机自动执行：D5.0 → D5.1 → freeze → prep2023 → seal。逐阶段状态见 §5。** |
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
| 离线回归 | `CUDA_VISIBLE_DEVICES=2`：随每次工程修正重跑共 12 次，最终 **413 过 / 1 跳过（设备守卫：钉卡忙）/ 43 取消选择 / 0 失败**（绑定）；新增 `test_dataset_v2_plan_e_v2.py` 26 项 + `test_dataset_v2_plan_e.py` 27 项 = 53 过。 |

## 3. 调度、预算与安全

- 监督服务：`systemd-run --user --unit=plan_e_supervisor --property=Restart=on-failure --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 --setenv=OFFGRID_DA_PLAN_E_RUN_ID=20261221b bash scripts/dataset_v2_plan_e_supervisor.sh`；阶段顺序 d50_download（仅 2008-01）→ d50 → d51 → freeze → prep2023 → seal2023；`supervisor/stage.json` + `history.jsonl` 持久记录；单实例 `flock`；每阶段至多 3 次。
- 子进程显式运行根（`OFFGRID_DA_PLAN_E_RUN_ID`）；`ensure_run_root` 拒绝只读运行 id；所有库入口经 `require_ready()`。
- 预算：总额不重置——外部 4 TiB（含重试）、GPU 36 h（已用 0.197 + 0.240）、HDD 峰值 1 TiB、NVMe 32 GiB；账本 `ledger/events.jsonl` 含 E-v1 结转；每月开工前 `check_budget`。意外测试下载 5.33 GiB 已计入。
- GPU：仅物理 2/3，`CUDA_VISIBLE_DEVICES` 钉死；回归测试亦钉卡（此前两次全套回归未钉卡，4 项小型 H6 GPU 测试可能在默认设备 0 上各运行数秒——记为规则偏差，已纠正）。

## 4. 放行记录（含全部重签与 D5.0 首月试点的事故记录）

放行记录 `release/release.json`：签名绑定 E-v2 计划 SHA、E-v1 计划 SHA、流水线代码 sha（17 个源文件）、校准输入清单、阈值、设备环境、状态、验证/复算/故障注入/离线回归证据的**文件** sha；`require_ready()` 为 CLI、库、恢复、队列共用的唯一门禁。数值证据（2019 校准、2020 验证、复算、故障注入）自首次签发以来**未变**；下列重签均源于流水线**工程代码**的缺陷修正（代码 sha 变化 → 门禁拒绝旧记录 → 重跑离线回归 → 重签），每次重签的 `superseded_signature` 与原因写入记录与账本：

| # | 签名 | 代码 sha | 触发原因 | 当时的 D5 产物 |
|---|---|---|---|---|
| 1 | `fa7cb8a3…` | cd90c6b2… | 首签；阈值绑定为内容校验而非文件 sha → 自身门禁判为证据漂移，**从未可用** | 无 |
| 2 | `50ff4ef1…` | cd90c6b2… | 重签（文件 sha 绑定） | 无 |
| 3 | `6bf62b3c…` | 3a22ac04… | `era5.py` 未创建 `era5/full`、`era5/staging`（WB2 `job()` rename 失败） | 无 |
| 4 | `bc0e0cd2…` | 61df2874… | 意外测试下载移入运行根时带入 2 个悬空符号链接 → `d50_download` 3 次失败 → `BLOCKED_SUPERVISOR`（监督服务正确阻断）；修正：悬空链接视为非帧并清除 | 无（仅输入帧） |
| 5 | `146d18a0…` | a9fd4b1a… | `d50` 命令仍检查 E-v1 阈值文件；监督服务在 BLOCKED 时非零退出被 systemd 复活至突发上限 → 改为故意停止退出 0 | 无 |
| 6 | `c50e95ff…` | ef7f72f1… | `chain_signature` 引用未定义常量 | 124 件 raw（未发布） |
| 7 | `3375676d…` | 21ff48ee… | D5.0 在损坏演练前就轮换帧（顺序缺陷）；演练证据改可从账本回溯 | 124 件 raw |
| 8 | `eb5501ce…` | bd61efd1… | 重建子集时间戳格式（`YYYYMMDDTHH`）未归一化；无效发布月自动重开；prep2023 METAR 视图改隔离子进程（否则会写入冻结的 V1 树） | 2008-01 曾以无效状态"发布"（1 件被隔离）→ 标记已移除 |
| 9 | `63f9941d…` | e646cb0a… | D5.0 成本预测中变量先用后定义；新增合成端到端 D5.0 尾部测试 | 2008-01 曾有效发布（第 8 项记录下，含演练修订）→ 为重签移除标记，重跑时逐件复核并原子重发布（文件 sha 不变）；**D5.0 PASS 在此记录下完成** |
| 10 | **`4bbb0c60…`** | **58489b29…** | D5.1 首次启动：`process-loop` 命令仍残留 E-v1 阈值文件检查（与第 5 项同类）→ 统一 `require_ready`；重签守卫改为"已发布月必须逐件复核通过才允许重签"（记录 `reverified_published_months`）；freeze 绑定 `thresholds_e2` | 2008-01 已发布 → 重签前逐件复核通过并记录 |
| 11 | `dcf0ab05…` | 9957deb0… | D5.1 下载预取重叠（月 i 可在月 i−1 处理期间下载，月 i−2 须已发布） | 2008-01/02 逐件复核通过 |
| 12 | **`（见 release.json）`** | （见 release.json） | 用户授权提高入口带宽至 ≈50 MB/s：下载 worker 2 → 4（方案上限 ≤4 CPU worker；网卡 1 Gb/s、HDD 顺序写 624 MB/s 实测，均非上限；原"12 worker 仍 16 MiB/s"系 12-11 的 30 MiB/s 限速代理所致） | 已发布月份逐件复核通过 |

**最终放行：签名以 `release/release.json` 为准（第 12 次签发），流水线代码 sha `58489b29d6f54ee1…`，离线回归 413 过 / 1 跳过 / 0 失败。** 数值证据（2019 校准 / 2020 验证 / 复算 / 故障注入）自第 1 次签发以来未变；十次签发全部为工程代码修正，每次 `superseded_signature` 与原因在记录与账本中；第 9 项之前无任何月份发布，第 10 项在 2008-01 逐件复核通过后进行。

D5.0 首月试点事故记录：(a) 第 8 项记录下的 `d50` 运行在损坏演练中隔离了 1 件后重建崩溃（时间戳缺陷），月处于"PUBLISHED 但缺 1 件"的无效状态——已增加"无效发布月自动重开重建"的恢复语义（测试覆盖），并移除无效标记；(b) 第 7 项之前的旧顺序已在首次 `process()` 中轮换了 2008-01 的帧，使演练无法重建——已改为演练后轮换；为恢复，移除下载标记并通过**未修改的**流水线下载步骤重新获取 122 帧（≈25 GiB，计入外部传输预算），再由 `d50` 走正常路径。两次 `d50` 失败均未写出 BLOCKED（手动运行），但均在账本留痕。

## 5. D5 逐阶段状态

### 5.0 D5.0 ｜ 2008-01 首月试点 — **PASS**（`d50/acceptance_v2.json`，绑定放行签名 `63f9941d…`）

| 项 | 结果 |
|---|---|
| 范围 | 仅下载 2008-01 所需输入（125 帧，含 2007-12-31 12/18 UTC 边界帧；124 新下载 25.6 GB @ 22.7 MiB/s，2 帧复用）与 2008 年 ERA5 目标（4 片 13.9 GB，单列开销）；未启动十年下载 |
| 124/124 严格配对 | ✓ 每相位 31；ID 集精确比对；无缺件 / 重复 / 非有限；逐件 sha + 加载校验（R3）；原子发布 `months/2008-01/manifest.json`（链签名 `9a95bcc2…`） |
| 中断恢复演练 | 链在 ≥40 件时被 SIGTERM 终止（进程组），续跑后**中断前已完成的每一件字节一致**；被截断的 1 件在续跑的逐件校验中被隔离并重建（账本 2 次演练事件：03:42 杀于 40 件、04:26 杀于 123 件） |
| 损坏隔离重建演练 | 翻转 1 件末字节 → `verify_published` 检出 → 两名（state_/background_）隔离至 `quarantine/2008-01/corruption_drill/` → 单件重建（子集帧暂存）→ 复核通过 → 清单修订记录（sha 前/后）→ 全月复验通过 |
| 回放 | 2008-01-15T00Z（相位轮换从 00 起）：以已生成文件为固定参照，独立回放 1 次 → **PASS**，主判据 0 超限、0 报警、无固定位置重复 |
| 目标与结构 | ERA5 2008 时间轴 124/124；回放周期背景与目标：lat 90→−90、lon 0→358.5、层序、单位合理、极点/接缝诊断 |
| 帧轮换 | 演练后执行：删除本月帧，仅保留 2008013112（2008-02 首周期依赖） |
| 余下 119 月预测 | 14,489 帧 ≈ 2,791 GiB（@22.7 MiB/s ≈ 35 h 下载）、ERA5 9 年 125 GiB、HDD 持久 ≈0.31 TiB、并存峰值 ≈0.10 TiB；GPU：验收文件中的 0.44 h 来自续跑墙钟（仅重建 1 件）**为误估**，按实测 3.2 s/件（首次全量链 84 件 270 s；C+ 阶段剖析 2.6 s 前向 + 0.6 s 解码）十年 ≈ 14.3 GPU·h、2023 ≈ 1.3 GPU·h、回放 ≈ 0.3 → **合计 ≈ 16 GPU·h < 36**；传输合计 ≈ 3.1 TiB < 4 TiB ✓ |
| 预算（试点后） | 外部传输 62.2 GiB（含 5.33 GiB 意外测试下载与 2008-01 的两次获取）、GPU 0.57 h（含 E-v1 0.197）、HDD 峰值 0.038 TiB |

### 5.1 D5.1 ｜ 2008-02 … 2017-12 逐月生产 — **完成（12-22 14:58）**

| 项 | 结果 |
|---|---|
| 发布 | **120 / 120 月**，逐月 ID 集精确比对（freeze 阶段对 120 份清单逐件 sha + 加载复核）；**14,612 对，每相位 3,653**；跨月帧衔接连续；无效月 0；月份失败 0；下载重试 0 |
| 调度 | 监督服务 `plan_e_supervisor`（systemd 用户单元，Restart=on-failure，StartLimitBurst 3/h）→ tmux `plan_e_d51` → `plan_e_dl51`（下载，预取领先 ≤1 月：月 i 可在月 i−1 处理期间下载，月 i−2 须已发布）+ `plan_e_proc51`（等待 marker → 生成（已存在即跳过）→ R3 逐件校验 → 回放 v2 → 目标配对 → 结构检查 → 原子发布 → 轮换帧） |
| 回放 v2 | 120 次月度回放（每月 15 日，相位 00/06/12/18 轮换）**全部 PASS**：主判据（\|bias\|、RMSE、P99、P99.9）零超限；复核 0 次；**1 项 abs_max 报警**（t_50 0.108 vs 0.105 K，46.5°S 289.5°E，孤立、无固定位置重复） |
| 重建 / 结构 | 坏件重建 0；ERA5 目标配对 120/120 月全部 ok；背景与目标结构检查全部通过（lat/lon/层序/单位/极点/接缝） |
| 节拍 | 2 worker 21.5 MiB/s、19 min/月 → 用户授权后 4 worker（方案上限）**27.4 MiB/s、15 min/月**（每 worker 由 10.7 降至 6.8 MiB/s → 入口链路 ≈27–30 MiB/s 为上限，50 MB/s 不可达）；闰年 2008/2012/2016 的 2 月（116–120 周期）与年界单月均通过 |
| 资源 | 十年下载 2,833 GiB（含 2008-01 两次获取）@ 26.4 MiB/s；GPU 生成 12.53 h（3.09 s/件，峰值显存 50.7 GiB）；HDD 峰值 0.25 TiB（帧暂存 ≤2 月） |

### 5.2 D5.2 ｜ 统计重估、冻结与重载 — **NC_READY（12-22 22:05）**

| 项 | 结果 |
|---|---|
| 范围 | 仅十年 NC 分片（14,612 对）参与 float64 分块累计：82 通道背景均值/标准差（全部格点，424,332,480 格点/通道）与 cos-lat 加权背景−目标 MSE（分母 267,890,595.85）；fit_years **2008–2017**（签名绑定）；旧 da_09 配权与 2018–2020 统计未参与 |
| 损失权重 | 同公式 `error_balanced.fit_weights`（10 组各 0.1，组内下限）重估：权重/尺度**逐位对账**，10 组贡献 = 0.1（1e-8），训练背景基准 score = 1.0 |
| 一致性 | 分块 vs 向量化独立抽样（48 周期）：均值相对差 0.0、标准差 ≤3.4e-13、物理 MSE 0.0；单位往返（由冻结统计重算）1.5e-11 |
| 关键通道 | 2t 均值 278.6 K / std 21.35 / 背景−目标 RMSE 0.432 K；10u std 5.45 / RMSE 0.388 m/s；msl std 1338 / RMSE 26.0 Pa；z_500 std 3377 / RMSE 19.9 m²/s²；t_850 RMSE 0.305 K；q_850 RMSE 3.00e-4 kg/kg；w_500 RMSE 0.0794 Pa/s。与 2018–2020 旧统计相比 std 相差 <1 %（诊断：旧尺度仅作历史对照） |
| 冻结 | `freeze/NC_status.json` = **NC_READY**，绑定放行签名 `c4674374…`、120 月清单 sha、`thresholds_e2` sha、统计文件 sha（`state_stats` f5c5902a…、`loss_weights` 78468c70…）、加载器签名；新进程重载通过并测试年份门禁：2018 / 2021 / 2023 的样本 ID 均被拒绝（RoleError），2008 可解析 |
| 事故 | ① 16:11 systemd-oomd 因页缓存计入本单元（78.8 GiB，匿名 0.3）杀掉监督服务 cgroup，统计遍历损失 73 min；缓解 `MemoryHigh=48G`（运行中单元属性，不改代码）。② 三个工程缺陷（`implementation_check` 调用签名；复用路径缺往返键；`NC_status` 写入顺序晚于读取它的重载测试）各导致一次 freeze 失败，监督服务三次后 BLOCKED（按规则不复活）；修复均配测试与回归（414 过）并重签（120 月逐件复核）后人工清除 BLOCKED；两遍统计（≈2 h）本身一次完成并被复用 |

### 5.3 D5.3 ｜ 2023 隔离制备（进行中）

- 入口：`prep2023 --i-accept-prep-only`（需 READY_FOR_D5 + NC_READY + 临时 OPEN 标记；标记单实例——存活持有者拒绝第二次进入，死亡进程遗留的标记按"陈旧"清除并记账；SIGTERM/SIGHUP 转为 SystemExit 使 finally 必定关闭授权；封存后拒绝）。

| 步骤 | 状态 | 结果 |
|---|---|---|
| 2023 背景 | ✅ 12/12 月发布（12-23 02:41） | **1,460 对，每相位 365**；逐月下载 → 链式生成 → R3 逐件校验 → 结构检查 → 原子发布 → 轮换帧；2023-01-01T00 复用 2022 尾状态（R6）；无回放−目标误差、无评分 |
| ERA5 身份 | ✅（12-23 06:1x 重跑） | 四个本地 `era5_240_2023_*` 分片（ARCO 0.25° 一阶守恒重网格，12-12 对 2022 WB2 分片验证）对 2022 分片：层级 / 变量 / 365 日时间轴精确一致；lat/lon **在 1e-9° 内一致**（实际最大差 4.3e-14° / 5.7e-14°，浮点生成差异） |
| METAR | ⏳ | 8,760 小时分区（2022-12-31 17Z … 2023-12-31 18Z）→ 隔离内容寻址缓存 → V1.0.1 视图（隔离子进程，1,460 周期） |
| NNJA | ⏳ | 2,560 对象（aircar 1,100 + sfcshp 1,460）+ 本地 2022-12-31T18Z 边界对象 → V1 下载器 / 解码器 / 视图（隔离子进程）→ 表 → seal2023 |

**事故与修正（12-23）**：首次 prep2023（22:16 → 02:41）完成 12 月背景与 ERA5 身份后在 METAR 步骤失败 3 次 → BLOCKED：`from ..obs_time`（无此包）。对剩余路径做静态审计又发现 5 处从未执行过的缺陷并一并修复：① 隔离 V1 根的存储标记缺 `st_dev`（所有复用的 V1 入口都会被 `storage.guard` 拒绝）；② 清单边界对象无 `bytes` → V1 解码器跳过 2022-12-31T18Z → 2023-01-01T00Z 视图将为 `partial_archive` 并被误记为源缺档；③ `tables()` 用 S3 键而非周期串匹配清单（锚点 1,095/10/355 无法复现）及一处键名错误；④ METAR 明细行为带时区时间戳；⑤ ERA5 身份用严格浮点相等比较 lat/lon（`contract_ok=false`）。修复均配合成测试（隔离子进程收到 SIGTERM 亦关闭授权）、单对象 METAR/NNJA 取回冒烟（隔离临时根，非运行目录），回归 420 过 / 0 败 / 1 跳（GPU 2），READY 重签 `33ea8d92…`（120 月逐件复核）；为让全部 D5.3 产物出自同一签名，ERA5 修正前主动停止了运行中的 prep2023（METAR 取回 594/8,760，可续）。⑥ 此外 CLI 曾先 `require_open()` 后写 OPEN 标记（12-22 22:08，已修复）。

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
