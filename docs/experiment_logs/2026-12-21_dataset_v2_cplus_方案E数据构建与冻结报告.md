# dataset_v2_cplus ｜ 方案 E 数据构建与冻结报告（D4.1 完成；D5.0–D5.3 未启动——R2 门禁停止）

> **后续（2026-12-21，E-v2）**：本报告的 R2 判定、复核计数（"31 → 33"）与替代规则数字（"2/410"）由 [方案 E-v2 复核与构建报告](2026-12-21_dataset_v2_cplus_方案E复核与构建报告.md) 复算并勘误（§D4.2a）；原 FAIL 记录与阈值保留只读，不追认。

| 项 | 值 |
|---|---|
| 实验 ID | `dataset_v2_cplus`（Dataset V2，方案 E-v1；计划 [`docs/DATASET_V2_PLAN_E.md`](../DATASET_V2_PLAN_E.md) @ `b4eb73b`，Issue #5；接续 C+ D0–D4 [审计报告](2026-12-20_dataset_v2_cplus_数据可用性与扩充成本审计报告.md)） |
| 报告日期 | **2026-12-21**；运行区间 2026-12-21 00:35 → 01:35（服务器端） |
| 计划 / 代码版本 | 计划提交 `b4eb73bb1add065691be60fda43879bde368f004`（`git pull --ff-only` 自 `66d483b`，工作区干净）；**运行前协议提交 `87de478`**（原 `ca89a47`，推送前因远端新增用户提交 `c6587c2` 而 rebase，内容不变；R1–R7 修复 + 测试，先于任何 GPU 运行）；交付 SHA 见提交后交接消息 |
| 只读源 | V1.0.1（`outputs/dataset_v1`）、`experiments/aifs-background/data`、ERA5 1.5° 本地分片、NNJA raw、旧权重、默认配置——**全部未修改，V1 源码未修改**（签名级回归测试 §6） |
| 新输出 | HDD `/home/user/hdd/jialiang/offgrid-da/data/dataset_v2_plan_e/20261221/`（逻辑 `outputs/dataset_v2_plan_e/20261221/`，`.storage_device` 标记）：`d0_protocol_registration.json`、`d41/{coverage_classes_*,gap_categories.csv,v1_reconciliation_r5.json,resource_plan_r6.json}`、`calibration/{calibration.json,thresholds.json,*_record.json,A*/B*/R*.npz,key_channels_by_pair.csv,new_old_bias_by_channel.csv,channel_absmax_cal_vs_val.csv,all_pair_channel_stats.csv}`、`ledger/{events.jsonl,budget.json}`、`logs/`；Git 小表 [`dataset_v2_plan_e_tables/`](dataset_v2_plan_e_tables/)（14 文件，4.9 MB） |
| 配置与模型版本 | AIFS-single-1.1 `aifs-single-mse-1.1.ckpt` sha256 `6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`；旧链 `run_aifs_background.py` / `prepare_aifs_inputs.py` 未修改（sha 记入链签名）；AIFS venv torch 2.8.0+cu128 / anemoi-inference 0.6.3 / earthkit-regrid 0.4.0 / bf16 autocast；重网格权重矩阵 sha（in/out）逐次记录；GPU 3 `GPU-7f325da3-…` 按 UUID 钉死 |
| 数据与时段 | 校准/验证仅 **2019 年（da_train，计划 §1 允许）** 1/4/7/10 月：5 日校准、20 日验证，各 00/06/12/18 UTC → 16 + 16 = 32 周期；每周期同环境独立前向 3 次（进程 A 2 次 + 新进程 B 1 次）；参考为 2026-12-11 生成的 `bg_aifs_train_2019/state_*.npz`；**无下载、无 2008–2017 / 2023 数据移动、无观测读取、2022–2025 数值零读取** |
| 比较臂 | 每周期 3 对新-新（A0–A1、A0–B0、A1–B0）+ 3 对新-旧（A0/A1/B0 vs 旧文件）；同输入复核 31 次（新进程 R0 vs A0） |
| 指标与单位 | 逐通道（82）× 逐统计量（面积加权符号偏差 bias、RMSE、|Δ| P99 / P99.9 / max），物理单位（K、m/s、Pa、m²/s²、kg/kg、Pa/s），cos-lat 面积权重；**不以混合单位的 max / RMS 作通过条件** |
| DA 标注 | 背景 AIFS-single-1.1 +6 h（帧 t−12 h / t−6 h，N320→0.25° 线性→7×7 盒平均→1.5°）；无观测更新、无 NC、无训练、无预报、无评分 |
| 证据路径 | 见"新输出"；复算命令 §7；测试 `tests/test_dataset_v2_plan_e.py`（27 项）+ 全套离线回归（§6） |
| 结论 | **D4.1 七项修复完成并经测试与前后对账；R2 校准的身份项全部通过、环境一致、无系统偏差；但锁定阈值规则在独立验证集上超限（31/19,680 = 0.16 %，同输入复核后 33），按协议停止批量发布。D5.0、D5.1、D5.2、D5.3 均未启动；外部传输 0、GPU 0.197 h（上限 36）、HDD 0.8 GiB。阈值规则修订建议见 §4，续跑点见 §5。** |
| 未验证项 | 十年 NC 数据本体、2023 制备、D5.0 月试点的全部通过条件（未运行）；阈值修订后的验证集重放（需研究端批准后执行） |

---

## 0. 首页回答

| 问题 | 回答 |
|---|---|
| **D4.1 做了什么** | R1 逐通道验收（82 通道 × 5 统计量，物理单位，面积加权；身份项严格不可豁免）；R2 32 周期独立校准协议与执行；R3 缺件拒绝（ID 集精确比对先于容差；逐件 sha + 加载校验；隔离重建）；R4 覆盖分类（互斥、加总 = 理论；2023 锚点 1,095 / 10 / 355 / 365、349 全缺在 4–6 月，完全吻合）并修复 C+ 负"缺"列；R5 V1 对账（`train` 为 2018–2020 合计，V1 内部无矛盾；C+ 报告已加勘误）；R6 资源账本（对象并集减已验签可复用项 22 件；计划 3.319 TiB / GPU 21.0 h / HDD 峰值 0.05 TiB，均在预算内）；R7 权限绑定（可信签名日历 → 用途白名单 → 规范路径 → sha；跨年白名单；符号链接逃逸 / 未发布 / 过期 sha 在打开前拒绝；读后核对内嵌时间与内容 sha）。 |
| **校准结果** | 32 周期 × 3 前向全部完成（GPU 1,018.7 s）；身份项 192/192 对全部通过（期望时刻、输入帧、checkpoint、权重矩阵、坐标、通道序、单位、形状、有限性）；进程 A/B 环境一致（venv、torch、CUDA、GPU UUID、TF32、确定性标志、权重矩阵、checkpoint 全同；仅 pid 与 PyTorch 初始种子为进程随机，前向无随机算子）；阈值锁定（sha）后验证：**新-新超限 31 项**（bias 15、abs_max 13、rmse 3），同输入复核后 **33**；新旧偏差无系统性（正负比 0.38–0.69，中位 ≤1e-5 K/m/s）；超限集中于 `q_100`（14 项，100 hPa 比湿：场标准差 1 月 1.15e-7 → 7 月 5.22e-7 kg/kg，运行间 \|Δ\|max 8.1e-9 → 7.7e-8 ≈ 0.15 × 局地标准差）及 `z_100 / z_50 / u_600` 的 abs_max（超限比值中位 1.18、最大 2.50）。跨通道验证/校准 abs_max 比值中位 1.03、P90 1.37——与链路固有 bf16 噪声的极值抽样一致，而非环境变化。 |
| **为什么停在门禁** | 协议："校准新旧或验证任一超限只复核同输入，保留失败记录，禁止调阈值刷通过。未解释的超限或系统偏差停止批量发布，提交证据与修订建议。" 超限可被解释为 16 周期经验上界 ×1.5 未覆盖夏季极值，但按锁定规则它就是失败；且若沿用该规则做月度回放（每 16 验证周期约 2 个超限），十年中约 10–15 % 的月份会被隔离而无法冻结。**阈值规则本身需研究端修订**，故本轮不启动 D5.0。 |
| **资源消耗** | 外部传输 **0**；GPU **0.197 h**（校准 1,018.7 s 含 64 次进程启动）；新增 HDD **0.8 GiB**（校准 32 × 3 前向文件 + 记录）；无 NVMe 暂存。 |
| **测试** | 新增 27/27；全套离线回归见 §6。 |
| **到哪停** | D4.1 完成即停：D5.0 月试点、十年构建、统计冻结、2023 制备均**未启动**；未批量下载、未训练、未评分、未改默认 NC。 |

---

## 1. D0 ｜ 版本、协议登记与预算

- `git status -sb`：`main...origin/main [behind 1]` → fetch → `pull --ff-only` 66d483b→**b4eb73b**（计划提交，`merge-base --is-ancestor` 通过）；tmux 空、GPU 全空闲。工作区另有用户本地未提交的 `AGENTS.md`（英文版），**非本任务文件，未纳入提交**。
- 运行根 `outputs/dataset_v2_plan_e/20261221/`（HDD `/dev/sda`，可用 22.9 TiB；设备标记 + realpath 守卫；NVMe 临时使用 0）。预算上限写入 `common.BUDGET`：外部传输 4 TiB、GPU 36 h、HDD 峰值 1 TiB、NVMe 32 GiB、1 条重 I/O 管线、≤4 worker、GPU 2/3。
- 活动日历（2008–2023）：23,376 周期，四相位各 5,844，签名 `8467e924…`（引用 C+ 父签名 `ab543db6…`）。
- 协议登记 `d0_protocol_registration.json`：采样 ID 列表（32）、容差算法、回放抽样规则（每月 15 日、相位随月序轮换）、GPU 策略、资源上限、恢复方法、链 SHA（旧链 / 准备脚本 / checkpoint / 常量）。登记后才运行 GPU。

## 2. D4.1 ｜ R1–R7 修复与验收

| 项 | 修复 / 实现 | 测试与对账 |
|---|---|---|
| **R1 分通道验收** | `plan_e/compare.py`：每通道 bias = Σw(a−b)、rmse = √Σw(a−b)²、\|Δ\| 面积加权 P99 / P99.9 / max（w = cosφ，场内和为 1）；身份项（期望时刻、输入帧、帧 sha、checkpoint sha、权重矩阵 sha、坐标、层序、通道序、单位、形状、有限性）严格布尔，任一不满足即 identity 失败；混合单位按单位分组仅供定向报告。 | 合成场：相同→全零；2t +0.5 K / msl +100 Pa 逐通道正确；极点行权重≈0；身份项逐项失败路径（帧错、ckpt 错、矩阵错、时刻错、通道序反、纬度翻转、NaN）；阈值锁定 sha 行序无关、零上界→严格相等。前后对账：C+ 用混合单位 max 作唯一判据 → 本版逐通道。 |
| **R2 独立校准** | `plan_e/calibrate.py` + `scripts/dataset_v2_plan_e_forward.py`（AIFS venv）：协议 32 周期；进程 A 2 次 + 新进程 B 1 次；3 新-新 + 3 新-旧；阈值 = 校准新-新 \|值\| 上界 ×1.5，零→严格，sha 锁定后才评估验证；超限仅同输入复核一次并保留记录；系统偏差 = 新-旧 bias 同号 ≥15/16。 | §3。 |
| **R3 缺件拒绝** | `plan_e/verify.py`：`set_check` 期望/生成/已发布 ID 集与数量精确比对（缺、多、重复、空、乱序→失败）先于容差；`piece_check` sha + 键 / 形状 / dtype / 坐标 / 层序 / 有限性；无账本 sha 的文件（中断写入）不信任，重新 sha + 加载；`verify_month_pieces` 隔离坏件到 `quarantine/` 并列出重建。 | 集合检查 8 种失败路径；好/坏/截断/错形/inf 件；月校验隔离→缺失→重建后通过；已发布月逐件 sha 复验（篡改 1 字节即失败）。 |
| **R4 缺档统计** | `plan_e/coverage.py`：按必需分片集合分类 complete / partial / fully_missing / unknown / not_produced / not_required，互斥且加总 = 理论（6,048 个年×月×相位×源单元全部通过）；本地/远端另列（complete_local / complete_remote_only）；缺口类别 archive_gap / download_failed / decode_failed / empty_after_window_qc / ok_listing_only（2023 仅清单）。`audit.py` 的负"缺"列改为 `_not_registered`。C+ 历史文件不改写，新表在 `d41/`，C+ 报告加勘误指引。 | 2023 aircar 锚点：对象 1,100、完整 1,095、部分 10、全缺 355、非完整 365、全缺按月 {4:115, 5:119, 6:115, 11:3, 12:3}、4–6 月 349 → **与方案锚点完全一致**。两分片窗口与跨年口径写在 `coverage_classes.json`。 |
| **R5 V1 对账** | V1 `freeze/v1.0/split_manifest.json` 的键是 `train` = **2018–2020 合计**（10 = 3 + 0 + 7，22 = 6 + 0 + 16），`val` 2021 28 + 8 = 36、`test` 2022 119 + 4 = 123 均与逐周期表一致——V1 内部无矛盾；C+ 报告"2018: 10+22"为上一轮误标，**已加勘误指引**（规则 5）。非完整周期 ID 按年列出（2018: 9、2019: 0、2020: 23、2021: 36、2022: 123）。仅诊断，不补观测。 | `v1_reconciliation_r5.json` 三个 finding 全 True。 |
| **R6 资源账本** | `plan_e/common.py` 账本：按事件记录真实传输字节（含重试）、冷/热缓存、串/并行墙钟、GPU 秒、峰值 RSS/显存；HDD 峰值按 inode 去重的在盘字节；`resource_plan_r6.json`：对象并集 − 已验签可复用项（ERA5 2017 ×4、2017-12-31 12Z 帧、D3 试点 14 帧、2022-12-31 12/18 帧、2023-01-01T00 尾状态；22 件全部验签）。 | 计划外部传输 **3.319 TiB**（NC 帧 2,949 GiB + ERA5 125 GiB + 2023 帧 295 GiB + NNJA 27.6 + METAR 2.4）< 4 TiB；C+ 估计 2,967.9 GiB = 2.898 TiB 对账；GPU ≈ 21.0 h < 36；HDD 持久 0.30 TiB、暂存峰值 0.05 TiB < 1。本轮实际：传输 0、GPU 0.197 h、HDD 0.8 GiB。 |
| **R7 权限绑定** | `plan_e/binding.py`：可信签名日历 → 用途白名单（metadata / nc_fit / loader_nc / nc_prep / replay_2019 / calibration_2019 / prep2023 / loader_test）→ 由 ID 与制品类型推导规范路径（调用方不能传日期或路径）→ 打开前检查角色、制品类型、跨年依赖白名单（2008←2007、2023←2022 首 12 h；观测边界仅 t ≤ 2023-01-01T06）、路径穿越 / 畸形 ID、规范位置的符号链接、realpath 逃逸、未发布 / 过期 sha → 打开后核对内嵌时间（ERA5 时间坐标、视图 funnel）与内容 sha。 | 合成文件：2023 在 nc_fit / nc_prep / calibration 下拒绝；帧非 nc_fit 制品；路径穿越与畸形 ID 拒绝；符号链接逃逸拒绝；未发布 → StaleCache；内容 sha 不符 → ContentError；跨年白名单正反例；观测依赖偏移仅 0/6 h。**回归教训**：曾为在隔离子进程复用 V1 代码给 `dataset_v1/common.py` / `obs_time/metar_timeline.py` 加默认不变的环境变量覆盖，但这两个文件的 sha 属于 obs_time 缓存签名（`befdbf86…`→`ae184397…`）与 V1 METAR 视图签名，导致 4 项 H6 测试失败——已**回退**，改为进程内 `decode.YEARS` 补丁（fork 池继承）与线程池调用未改的 `metar_view._worker`，并新增签名级回归测试（obs_time 签名 = `befdbf86…`、V1 视图签名 = 冻结清单记录值）。 |

## 3. D4.1 R2 ｜ 校准结果

**协议执行**：32 周期（校准 16：1/4/7/10 月 5 日；验证 16：各月 20 日；四相位）；进程 A 两次前向 + 新进程 B 一次（pid 两两不同）；GPU 3（UUID `GPU-7f325da3-…`）；前向时间：首次 4.49 s（含 CUDA 初始化），热 0.56 s，B 进程单次 4.52 s；GPU 合计 1,018.7 s，墙钟 1,082 s。帧 sha（2019 本地分片）、旧背景 sha、BF16 配置、TF32（matmul False / cudnn True）、确定性标志（False）、进程种子均记录。

**身份与环境**：192 对比较身份项全部通过；A/B 环境（除 pid、初始种子）全同。

**锁定阈值**（校准新-新上界 ×1.5，sha `thresholds.json`；关键通道 abs_max / rmse）：2t 0.066 K / 0.0033 K；10u 0.128 / 0.0060 m/s；10v 0.139 / 0.0064；msl 7.5 / 0.37 Pa；t_850 0.071 / 0.0039 K；u_500 0.237 / 0.011 m/s；z_500 5.1 / 0.26 m²/s²；q_850 7.5e-5 / 3.9e-6 kg/kg；w_500 0.032 / 0.0010 Pa/s。

**验证集**：新-新超限 **31**（bias 15、abs_max 13、rmse 3；通道：q_100 14、z_100 / w_200 / w_50 / v_700 / v_850 各 2、其余 1），超限比值 1.01–2.50（中位 1.18）；同输入复核 31 次（新进程 R0 vs A0）后仍 **33** 项——噪声可复现，非偶发。新旧超限：校准 36、验证 55（仅列示，非判据）；新旧 bias 方向：正负比 0.38–0.69，中位 ≤1e-5 K/m/s、≤0.0085 Pa/m²/s² → **无系统偏差**。

**解释（供研究端裁定）**：跨通道验证/校准 abs_max 比值中位 1.03、P90 1.37、最大 3.76（q_100）；q_100 的运行间 |Δ|max 与场标准差同比例变化（1 月 8.1e-9 / 1.15e-7 → 7 月 7.7e-8 / 5.22e-7，≈0.15 × 局地标准差）——bf16 输出噪声随场变化，5 日校准集欠采样夏季。即：超限是链路固有噪声的极值抽样，不是环境变化或系统偏差；但锁定规则（16 周期 max ×1.5）在独立验证集上失败。替代规则在验证集上的违例数（410 通道×统计量）：max×1.5 → 15，×2 → 3，×3 → 1，×5 → 0；P99×3 → 1，P99.9×2 → 2。

## 4. 门禁判定与修订建议（待研究端批准）

**判定**：按协议停止批量发布；D5.0 不启动。建议（三选一，均不改数据、不改链、不刷阈值）：

1. **统计包络规则（推荐）**：阈值改为"校准 + 验证合并的新-新分布（32 周期 × 3 对）每通道每统计量的 **P99.9 × 2**（零→严格）"，并在报告中声明这是经验包络、覆盖两季；月度回放以 **bias 与 rmse 为主判据**，abs_max 超限仅报警不隔离（隔离条件改为 bias/rmse 超限或身份项失败）。按此规则验证集违例 2/410 且均为 abs_max。
2. **放宽因子**：保持 max 规则，因子 ×5（验证集 0 违例）；代价是对环境变化的灵敏度下降。
3. **维持 ×1.5 并扩展校准集**：补做 2 月 / 8 月各 2 日 × 4 相位（16 周期，GPU ≈ 9 min）后重新锁定——仍不能保证覆盖所有季节极值。

批准方式：`python scripts/dataset_v2_plan_e.py ratify-thresholds --file <新阈值 json> --authority "Issue #5 <评论/提交>"`（原锁定文件保留为 `thresholds_locked_v1.json`，新文件 sha 记入账本并导出小表）。

## 5. 未启动项与续跑点

| 阶段 | 状态 | 续跑 |
|---|---|---|
| D5.0 2008-01 月试点 | 未启动 | 批准阈值后：`systemd-run --user --unit=plan_e_watchdog --property=Restart=always bash scripts/dataset_v2_plan_e_watchdog.sh`——看门狗按序启动下载循环（2008-01，含 ERA5 2008）→ `d50`（124/124、中断续跑演练、损坏隔离重建演练、回放、原子发布、119 月成本预测）→ 通过后自动启动处理循环（2008-02…）；每月 15 日轮换相位回放、闰日 2008/2012/2016 单测、R3 逐件校验、帧按月轮换（保留跨月依赖帧）。 |
| D5.1–D5.2 十年构建、统计、冻结 | 未启动 | 处理循环完成 120 月后 `freeze`：float64 分块统计（仅 nc_train，82 通道均值/标准差）+ da_09 同公式配权重（`fit_weights` 逐位对账、组贡献 0.1、基准 score）+ 分块/向量化实现一致性 + 单位往返；版本清单、签名加载器、新进程重载与年份门禁；`NC_READY` / `NC_INCOMPLETE`。代码与测试已就绪（`stats_freeze.py`、`loader.py`）。 |
| D5.3 2023 隔离制备 | 未启动 | `prep2023 --i-accept-prep-only`：背景 1,460（2023-01-01T00 复用 2022 尾状态）、ERA5 身份核验（ARCO 一阶保守重网格，2026-12-12 按 2022 验证；契约与 2017–2022 一致）、METAR 8,760 分区 + V1 视图、NNJA 2,560 对象下载 → V1 解码（venv-bufr，4 worker）→ V1 视图（隔离子进程，V1.0.1 代码不变）；逐周期状态表、主表 / 完整 / 非完整 / 完整无 ACARS 子集、季节×月×相位汇总、D4 清单双列对账；`seal2023` 关闭入口并以负测试证明默认封存。代码与测试已就绪。 |

资源余量：传输 4 TiB 全部可用；GPU 35.8 h；HDD 峰值 0.999 TiB。所有步骤幂等可恢复；`STOP` 文件暂停。

## 6. 测试与验收

- 新增 `tests/test_dataset_v2_plan_e.py`：**27 通过**（R1 5、R2 1、R3 3、R4 2、R5 1、R6 1、R7 5、V1 环境覆盖 1、D5.2 3、D5.3 1、月计划 4）。
- 全套离线回归 `.venv/bin/python -m pytest tests -q -m "not slow and not requires_gcs" -p no:cacheprovider --junitxml=…`（tmux `plan_e_tests2`）：**387 通过 / 1 跳过（`test_device_guard_accepts_single_allowed_card`，GPU 套件未钉卡）/ 43 取消选择（slow / requires_gcs）/ 0 失败**，440.7 s（`logs/pytest_full.{log,xml}`）。前一次运行 4 项 H6 测试因 V1 签名漂移失败（见 R7 回归教训），回退后归零。
- 只读源：tracked 文件改动仅 `src/offgrid_da/dataset_v2/audit.py`（R4 列修复）；V1.0.1 / obs_time 源码未改（签名级回归测试通过）；旧数据、V1.0.1 产物、权重、默认 NC 未动；封存年数值零读取。

## 7. 复算命令

```
.venv/bin/python scripts/dataset_v2_plan_e.py d0
.venv/bin/python scripts/dataset_v2_plan_e.py d41
tmux new-session -d -s plan_e_calibrate 'cd <仓库> && .venv/bin/python scripts/dataset_v2_plan_e.py calibrate --gpu 3'
.venv/bin/python scripts/dataset_v2_plan_e.py export-tables
.venv/bin/python -m pytest tests/test_dataset_v2_plan_e.py -q
# 研究端批准阈值后（§4）：
.venv/bin/python scripts/dataset_v2_plan_e.py ratify-thresholds --file <json> --authority "<Issue #5 …>"
systemd-run --user --unit=plan_e_watchdog --property=Restart=always bash scripts/dataset_v2_plan_e_watchdog.sh
```

**到此停止。** D4.1 完成并交付；D5.0–D5.3 未启动；不训练、不选模、不评分、不改默认 NC；不补 ACARS 缺档；不处理 2024–2025；2023 评分封存。
