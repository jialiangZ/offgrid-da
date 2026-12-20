# dataset_v2_cplus ｜ Dataset V2 C+ 年份隔离：数据可用性与扩充成本审计报告（D0–D4）

| 项 | 值 |
|---|---|
| 实验 ID | `dataset_v2_cplus`（Dataset V2，方案 C+；计划 [`docs/DATASET_V2_CPLUS_PLAN.md`](../DATASET_V2_CPLUS_PLAN.md) @ `ffb17d8`，GitHub Issue #4） |
| 报告日期 | **2026-12-20**；运行区间 2026-12-20 21:40 → 22:35（服务器端，单机） |
| 计划 / 代码版本 | 计划提交 `ffb17d84ff26bdad86f62e7145d90e0a1e11a956`（本地同步 `git pull --ff-only` 自 `7317ead`，工作区干净，`merge-base --is-ancestor` 通过）；运行起始代码 SHA `ffb17d8` + 本轮新增文件（见 §7）；交付 SHA 见交接消息与 §7 |
| 只读源 | V1.0.1（`outputs/dataset_v1` HDD）、`experiments/aifs-background/data`（HDD 链接）、`outputs/single_da_12_aifs_background`、ERA5 1.5°、NNJA raw、旧 A/S/H6/da_12 权重、默认配置——**全部未修改**（§5.3 验收：tracked 文件零改动、只读输入今日 mtime 零触碰） |
| 新输出 | HDD `/home/user/hdd/jialiang/offgrid-da/data/dataset_v2_cplus/20261220/`（逻辑入口 `outputs/dataset_v2_cplus/20261220/`，设备标记 `.storage_device` st_dev 2048 `/dev/sda`）：`split_calendar.{json,csv,sha256}`、`forecast_batch_denominators.json`、`audit/{split_manifest.{json,csv}, availability.{csv,_by_year.csv}, missing.csv, lineage.{json,csv}, availability_summary.json, remote_evidence.json}`、`pilot/{replay_2019,y2008,y2012,y2017}/{inputs,out,comparison.json}`、`pilot/{stage_profile,determinism,pilot_summary}.json`、`pilot/pilot_ledger.jsonl`、`cost/{cost.json,cost_by_batch.csv}`、`d4/{readiness,batches,tests_summary,run_manifest,acceptance_checks}.json`、`logs/`；Git 小表 [`dataset_v2_cplus_tables/`](dataset_v2_cplus_tables/)（26 文件，428 KB） |
| 配置与模型版本 | AIFS-single-1.1 `aifs-single-mse-1.1.ckpt` sha256 `6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`（与 da_12 组装清单、bg_aifs_2022 清单一致）；AIFS venv torch 2.8.0+cu128 / anemoi-inference 0.6.3 / earthkit-regrid 0.4.0（bf16 autocast 补丁）；仓库 venv torch 2.13.0+cu130 / numpy 2.5.5 / pandas 3.1.2 / xarray 2026.12.0 / zarr 3.4.2；静态 `static_1p5.npz` sha `42db6378…`（= manifest）；重网格权重缓存 `~/.cache/earthkit-regrid/*.npz` mtime 2026-12-10/11（与 12-11 历史生成相同，未变更） |
| 数据与时段 | 数据年份 **2008–2025**（UTC 有效时刻年）；理论 26,300 个 6 h 周期；**2022–2025 仅目录 / 对象清单 / manifest / Zarr 元数据与时间坐标**，未打开任何气象数值；2008–2021 仅 2019-01-15（da_train）与 2008-01-01 / 2012-02-29 / 2017-12-31（nc_train）共 4 天 16 个周期的 AIFS 输入帧被数值读取（试点）；观测、ERA5 场值本轮未读 |
| 比较臂 | 回放：旧链 `run_aifs_background.py`（未修改）在 2019-01-15 四相位（+1 额外周期 2019-01-16T00）的输出 vs `bg_aifs_train_2019/state_*.npz` vs 组装清单 sha；同进程多次前向两两比较（确定性探针）；旧年份仅结构检查与配对，无 NC/DA 评估 |
| 指标与单位 | 逐通道最大/平均绝对差（物理单位：K、m/s、Pa、m²/s²、kg/kg、Pa/s）及其相对参考场标准差；运行间噪声（同输入多次前向）；下载 MiB/s；每背景秒；GPU·h；峰值 RSS/显存；元数据流量 MiB |
| DA 标注 | 背景来源 AIFS-single-1.1 +6 h（起报 t−6 h，输入帧 t−12 h / t−6 h，N320→0.25° 线性→7×7 盒平均→1.5°，82 通道）；本轮**无观测更新、无 NC、无训练、无预报轨迹、无循环**；评估对象仅为背景文件本身的结构与可复现性 |
| 证据路径 | 见"新输出"；机器表 [`dataset_v2_cplus_tables/`](dataset_v2_cplus_tables/)；复算命令 §8；测试 `tests/test_dataset_v2_cplus.py`（35 项）+ 全套离线回归（§5.1） |
| 结论 | **D0–D4 完成并停止。** 分区 26,300 周期签名 `ab543db6…`；十年 NC 批次 **CONDITIONAL**（链路可运行、旧年份结构全过、资源可行；但回放**非逐位**——已定位为生产链固有 bf16 运行间噪声，D5 验收容差待研究端批准）；2023 **CONDITIONAL**（aircar 源缺档 365 周期、背景未生成、观测未解码）；**2024/2025 BLOCKED**（METAR 无可核实来源：WB2/MADIS 逐小时布局止于 2024-01-01T00；ERA5 1.5° 需 ARCO 重网格验证）。外部传输 2.72 GiB / 16、新数据 2.85 GiB / 32、GPU 0.030 h / 1（GPU 3 按 UUID 钉死）、元数据 37.4 MiB |
| 未验证项 | 见 §6（2023–2025 观测内容、2024–2025 ERA5 重网格、METAR 替代源、NC 十年 ERA5 1.5° 实际下载、aircar 2023 缺档成因、V1 `split_manifest.json` 与 `availability.csv` 的 aircar 缺档计数不一致成因） |

---

## 0. 首页回答

| 问题 | 回答 |
|---|---|
| **分区是否已固化** | 是。`split_calendar.json`：26,300 周期 = nc_train 14,612（2008–2017）+ da_train 4,384 + validation 1,460 + historical 1,460 + primary_test 1,460 + secondary_test 1,464 + extended_test 1,460；唯一、6 h 连续、相位 {00,06,12,18}、互斥；签名 `ab543db6723d97eb687224420475cbb80268e6ab0fef08286d4d21e3bb6a229b`（行序无关、内容敏感；篡改角色 / 截断 / 改到报截止任一即被 `load_document` 拒绝）。每周期记录 sample_id、UTC t、角色、相位、AIFS 两帧（t−12 h、t−6 h）、观测窗 (t−6 h, t]（下界开）、到报截止 t+30 min（含等号）、METAR 逐小时历史跨度（可跨年，仅上下文）、各源状态与缺失原因、版本与签名。首周期 2008-01-01T00Z 需 2007-12-31 12/18 UTC 帧（已在 ARCO 索引核实）。 |
| **防泄漏** | 默认拒绝：`AccessPolicy` 未授权角色在**打开文件之前**抛 `SealedAccessError`（对不存在的封存年路径亦是 `SealedAccessError` 而非 `FileNotFoundError`，测试据此证明拦截先于 open）；混合年份批次、跨分区标签、角色越权、签名不符缓存均拒绝；NC 统计仅允许拟合 2008–2017、DA 专属统计仅 2018–2020，旧 2018–2020 输入统计与 da_09 配权（无 fit_years 签名）被判"仅历史诊断"；`refit_loss_weights` 用同一公式（`scripts/error_balanced.fit_weights`，10 组 × 0.1）在声明范围内重估并签名；单位边界往返校验 ≤1e-9。 |
| **数据够不够** | 2008–2017：ARCO 两帧 **14,612/14,612 登记**（18 变量单位齐全，ERA5 有效至 2026-09-30，ERA5T 至 2026-12-14），ERA5 1.5° 由 WB2 保守 zarr `…1959-2022` 覆盖（本地仅 2017 已有 1,460）；AIFS 背景 0/14,612；观测不需要。2018–2022：与 V1 `availability.csv` 逐项一致（背景 7,304、ERA5 7,304、METAR 7,304、sfcshp 7,304、aircar 7,113 ok）。2023：AIFS 帧 ARCO 1,460/1,460（本地仅 2022-12-31 12/18 两帧）、背景 1/1,460（2023-01-01T00 尾状态）、ERA5 1,460 本地可复用、METAR 8,760/8,760 小时分区 HEAD 200、sfcshp 1,460/1,460、aircar 1,095 ok + 10 部分 + **355 源缺档**（S3 清单 1,100/1,460，与 V1 清单一致）。2024：sfcshp 1,464/1,464、aircar 1,325 ok + 48 + 91 缺档、METAR **0/96 探测 404**、ERA5 仅 ARCO 0.25°。2025：sfcshp 1,460/1,460、aircar 1,410 + 20 + 30 缺档、METAR 0/96、ERA5 同 2024。 |
| **回放是否逐位** | **否，且不可能**：锁定的逐位目标未达成——2019-01-15 四相位 + 额外周期 82 通道全部不逐位，最大绝对差 2.2–4.1（msl 3.16 Pa、z 2.5 m²/s²、10 m 风 0.06–0.07 m/s、T2M 0.032 K、t 0.033 K、q 5.5e-5 kg/kg、w 0.018 Pa/s；T2M 均值 0.0017 K）。**定位**：同一进程、同一输入、bf16 默认模式连续 3 次前向两两也不逐位（max 2.4–3.2，rms 0.069–0.072），与新 vs 旧（max 2.52，rms 0.083）同量级，比值 0.79；重网格权重文件未变；输入分片按符号链接同源。`torch.use_deterministic_algorithms(True)+CUBLAS_WORKSPACE_CONFIG=:4096:8` 尝试 OOM（需 37 GiB 额外显存）。**结论**：生产链固有 bf16 运行间噪声，差异物理量级比 NC 残差（0.37 K）低两个数量级；D5 验收须改用"噪声包络容差 + 生成文件 sha 账本"，容差由研究端批准（§6）。按计划"失败时先定位差异，停止扩展该链"：已定位，本轮不再扩展。 |
| **旧年份能不能生成** | 能。2008-01-01、2012-02-29、2017-12-31 各四相位共 **12 个 +6 h 背景**全部生成（下载 14 帧 2.72 GiB，2 worker 16.0–16.7 MiB/s），结构检查 12/12 通过（有限、lat 90→−90、lon 0→358.5、气压层序、单位合理：T2M 219–316 K、MSLP 94.5–105.6 kPa）；极点行与经度接缝诊断值与 2019 参考文件一致（接缝比 ≈1.3、北极点行 1.4–3.6）——链路固有特性，非试点引入。 |
| **成本** | 见 §4.5 表。十年 NC：外部流量 ≈2.97 TiB（AIFS 帧 2.84 TiB + ERA5 1.5° 130 GiB），HDD 常驻 3.01 TiB（保留帧）或 0.24 TiB（帧暂存后删），月暂存峰值 ≈26 GiB，GPU 16.8–19.8 h，**瓶颈为上行链路 ≈16 MiB/s**（2 worker 今日 16.2 MiB/s ≈ 12-11 历史 12 worker 279 帧/h），下载墙钟 49–52 h。2023/2024/2025 各 ≈313/330/335 GiB，GPU ≈1.7–2.0 h，瓶颈转为 NNJA 解码 CPU（57–79 CPU·h，8 worker 7–10 h）。本轮实测消耗：外部传输 2.72 GiB（17 %）、新数据 2.85 GiB（9 %）、GPU 108.7 s = 0.030 h（3 %）、审计元数据 37.4 MiB / 17,746 次请求（两次探测）。 |
| **就绪判定** | NC 十年 **CONDITIONAL**（无阻塞项；条件：容差批准、ERA5 2008–2016 与 AIFS 帧尚未下载）；2023 **CONDITIONAL**（无阻塞项；条件：aircar 355 源缺档处置、观测未解码、背景未生成）；2024 / 2025 **BLOCKED**（METAR 来源无法核实→DA 评估阻断；背景侧 CONDITIONAL：ERA5 重网格未验证）。无权限绕过、无数据错位、无来源不可核实之外的阻塞。 |
| **测试** | 新增 35 项全过；全套离线回归 **360 过 / 1 跳过（`test_device_guard_accepts_single_allowed_card`：GPU 套件未钉卡）/ 43 取消选择（slow / requires_gcs）/ 0 失败**，387 s；幂等重跑 5 张表逐字节一致；tracked 文件零改动；只读输入零触碰。 |
| **到哪停** | D4 完成即停：未启动 D5、未批量下载、未训练、未选模、未改默认权重、未读封存年数值。 |

---

## 1. D0 ｜ 版本、作业、存储与权限

- `git status -sb`：`main...origin/main [behind 1]` → `git fetch origin` → `git pull --ff-only` 7317ead→**ffb17d8**（计划提交）；`git branch -r --contains ffb17d8` = origin/main ✓；`merge-base --is-ancestor ffb17d8 HEAD` ✓。`tmux ls` 空；`nvidia-smi` 四卡空闲（0/1 留给他用户，本轮只用物理 GPU 3，UUID `GPU-7f325da3-4c4e-9abc-9b82-13bd9b7dac72`，`CUDA_VISIBLE_DEVICES` 钉死）。
- 存储：HDD `/home/user/hdd`（`/dev/sda`，ext4，29 T，可用 22.9 TiB）；新产物根 `/home/user/hdd/jialiang/offgrid-da/data/dataset_v2_cplus/`，`outputs/dataset_v2_cplus` 为符号链接，`.storage_device` 标记 st_dev 2048；`ensure_run_root` 校验 realpath = HDD_OUT 且设备一致，否则拒绝（不穿透旧目录、不回落系统盘）。NVMe 未暂存任何块（无实测 I/O 瓶颈需要）。
- 预算硬上限（写入 `common.BUDGET`）：外部传输 16 GiB、新增数据峰值 32 GiB、GPU 1 卡时、单路重 I/O、≤4 CPU worker；`pilot._check_budget` 在每次下载 / GPU 启动前核对账本。
- 依赖版本见首页"配置与模型版本"；AIFS 权重 sha 与两份历史清单一致。

## 2. D1 ｜ 分区固化与防泄漏（`src/offgrid_da/dataset_v2/{split,access,manifest,lineage}.py`）

- **日历**：按 `[当年 1 月 1 日, 次年 1 月 1 日)` 生成 00/06/12/18 UTC；闰年 2008/2012/2016/2020/2024 各 1,464；`verify_calendar` 检查唯一、6 h 连续、相位集、各角色理论数、互斥；签名 = 版本 + 每行 (sample_id|role|两帧|窗口|截止) 的 sha256。
- **依赖时刻**：AIFS 背景有效 t 用帧 t−12 h、t−6 h（起报 t−6 h）；观测窗 V1.0.1 (t−6 h, t]（上界闭、下界开）；到报 ≤ t+30 min 含等号；METAR 逐小时历史首分区 = floor(t−6 h−45 min)，跨年时（如 2021-01-01 00Z/06Z）只作上下文，标签年按 t。
- **访问策略**：`AccessPolicy` 默认拒绝；`POLICY_AUDIT_METADATA`（D2）无任何数值角色；`POLICY_PILOT`（D3）仅 nc_train/da_train/validation。`open_numeric` 先 `authorize` 再 `opener`。
- **拟合范围**（`lineage.json` 18 项）：旧 da_12 状态统计、da_09 配权、V1 观测矩、Phase 1A A/S 候选、H6/da_12 权重——fit_years 2018–2020 → **NC 拟合 / 选模不可接受**，DA 拟合"年份匹配但背景（冻结新 NC）不同→须重估"；AIFS ckpt 与 HealDA 为外部模型（披露，不参与拟合：AIFS 1.1 训练截至 2022→2023–2025 对 AIFS 样本外，2008–2022 在窗内；HealDA v2 2025+ 样本外）；静态场、站点留出、观测算子 / QC 链、ARCO、WB2 ERA5、NNJA、WB2 METAR 为不变量 / 原始源。
- **重估与对账接口**：`refit_loss_weights(mse_by_cycle, model)`（同公式、签名含 fit_years）；`assert_stats_header` 拒绝无 fit_years 的旧头；`reconcile_scales(new, old)` 给逐通道 std 比与均值漂移（旧尺度仅诊断）；`normalize/denormalize/round_trip_check`。本轮未拟合任何全量统计。
- **预报分批**：按起报年分组，另记验证时刻与角色；`forecast_leads_within_partition` 过滤跨分区标签并报告分母（如 2019-12-31T12Z +240 h 仅保留 lead 6 h，39 条跨分区；2025 年 730 次起报 400 条需 2026 年参考场，记为 `outside_split`，只列不取）。主表 00/12 UTC 起报（06/18 起报直接拒绝）。
- **测试**（35 项，合成数据）：闰日、年界、到报等号、未来观测、下界开/上界闭、重复 / 漏周期 / 越界相位、角色越权、封存年先于 open 拦截、混合年份 / 跨分区标签、拟合范围、旧头拒绝、重估公式一致、单位往返、缓存签名不符 / 恢复、篡改日历 / manifest 拒绝、预报分母、结构检查（翻纬度 / 乱层序 / NaN / 单位）、逐位比较、预算守卫。

## 3. D2 ｜ 数据清点与外部覆盖（`audit.py`；`POLICY_AUDIT_METADATA`）

方法：本地目录清单 + 既有 manifest（da_12 组装、bg_aifs_2022、V1 inventory / availability）+ 远程 **ListObjectsV2 / HEAD / Zarr `.zmetadata` 与时间坐标**。2022–2025 未打开任何场值；本地 NetCDF 仅读 time 坐标。两次探测（第一次未缓存证据，第二次写入 `remote_evidence.json`），之后三次重跑零流量、表逐字节一致。

### 3.1 年 × 源可用性（理论 / 登记 / 本地可读 / 可配对；完整月 × 相位表见 `availability.csv`，18 年 × 12 月 × 4 相位 = 864 行）

| 年 | 角色 | 理论 | AIFS帧 登记 | 本地 | AIFS背景 登记 | 本地 | ERA5 1.5° 登记 | 本地 | METAR 登记 | 本地 | aircar 登记 | 本地 | sfcshp 登记 | 本地 | 可配对(bg+ERA5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2008 | nc_train | 1464 | 1464 | 0 | 0 | 0 | 1464 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2009 | nc_train | 1460 | 1460 | 0 | 0 | 0 | 1460 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2010 | nc_train | 1460 | 1460 | 0 | 0 | 0 | 1460 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2011 | nc_train | 1460 | 1460 | 0 | 0 | 0 | 1460 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2012 | nc_train | 1464 | 1464 | 0 | 0 | 0 | 1464 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2013 | nc_train | 1460 | 1460 | 0 | 0 | 0 | 1460 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2014 | nc_train | 1460 | 1460 | 0 | 0 | 0 | 1460 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2015 | nc_train | 1460 | 1460 | 0 | 0 | 0 | 1460 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2016 | nc_train | 1464 | 1464 | 0 | 0 | 0 | 1464 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2017 | nc_train | 1460 | 1460 | 0 | 0 | 0 | 1460 | 1460 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2018 | da_train | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1457 | 1451 | 1460 | 1460 | 1460 |
| 2019 | da_train | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 |
| 2020 | da_train | 1464 | 1464 | 1464 | 1464 | 1464 | 1464 | 1464 | 1464 | 1464 | 1457 | 1441 | 1464 | 1464 | 1464 |
| 2021 | validation | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1432 | 1424 | 1460 | 1460 | 1460 |
| 2022 | historical | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1460 | 1341 | 1337 | 1460 | 1460 | 1460 |
| 2023 | primary_test | 1460 | 1460 | 1 | 1 | 1 | 1460 | 1460 | 1460 | 0 | 1105 | 0 | 1460 | 0 | 1 |
| 2024 | secondary_test | 1464 | 1464 | 0 | 0 | 0 | 1464 | 0 | 0 | 0 | 1373 | 0 | 1464 | 0 | 0 |
| 2025 | extended_test | 1460 | 1460 | 0 | 0 | 0 | 1460 | 0 | 0 | 0 | 1430 | 0 | 1460 | 0 | 0 |

"登记" = manifest / 远程索引 / 本地任一存在证据；"本地" = 文件在本机；aircar/sfcshp "登记"按窗口两端对象 (t−6 h, t] 都在（含上一年 12-31 18Z 边界对象，如 2023-01-01T00Z 用本地 2022-12-31 18Z）；"未知"列全为 0（2024–2025 METAR 记为 `remote_missing` 而非 unknown，原因见 3.2）。

**与 V1 交叉核验**（`availability_summary.json.v1_cross_check`）：2018–2022 背景 / ERA5 / METAR / sfcshp 逐项相等；aircar ok 1451 / 1460 / 1441 / 1424 / 1337 与 V1 `availability.csv` 完全一致。**一处 V1 内部不一致（不影响本轮）**：V1 `freeze/v1.0/split_manifest.json` 写 2018 `aircraft_archive_missing 10, aircraft_partial 22`，而 V1 `audit/availability.csv` 为 3 + 6 = 9 个缺口周期（本轮按逐周期清单得 9）；2020/2021/2022 两处一致（23 / 36 / 123）。

> **勘误（2026-12-21，方案 E D4.1 R5）**：上段“V1 内部不一致”不成立。V1 冻结清单的键是 `train` = **2018–2020 合计**（10 = 3 + 0 + 7 全缺，22 = 6 + 0 + 16 部分），并非 2018 单年；V1 内部没有不一致。逐年的正确数字即 V1 `availability.csv`：2018 年 9、2019 年 0、2020 年 23、2021 年 36、2022 年 123 个非完整周期，与本报告逐周期清单一致。另：本报告 §3.1 表中“登记 / 本地”口径重叠导致的负“缺”列已在方案 E 中改为互斥分类（完整 / 部分 / 全缺 / 未知 / 未生成 / 不需要，加总 = 理论数）。见 [`v1_reconciliation_r5.json`](dataset_v2_plan_e_tables/v1_reconciliation_r5.json) 与方案 E 报告。

### 3.2 外部来源核实（仅元数据）

| 源 | 核实结果 |
|---|---|
| **ARCO-ERA5 v3** `ar/full_37-1h-0p25deg-chunk-1.zarr-v3`（AIFS 输入帧） | attrs：`valid_time_start 1940-01-01`、`valid_time_stop 2026-09-30`、`valid_time_stop_era5t 2026-12-14`、`last_updated 2026-12-20`；时间坐标是 **1900–2050 固定小时模板**（1,323,648，chunks 67,706），有效性由 attrs 决定 → 2008–2025 全覆盖 ✓；18 个变量（12 地面 + 6 × 13 层）单位齐全（K、m s⁻¹、Pa、kg kg⁻¹、m² s⁻²、Pa s⁻¹…），2D chunks [1,721,1440]、3D [1,37,721,1440]，float32；层单位 hPa。许可：Copernicus ERA5 开放数据（GCP 公共数据集）。 |
| **WB2 ERA5 1.5° 保守 zarr**（目标） | 两个版本：`…1959-2022-6h…` 时间轴 1959-01-02→**2021-12-31T18**（92,040）；`…1959-2023_01_10-6h…` →**2023-01-10T18**（93,544）。故 2008–2021 直接可得（13.9 GB/年，本地 2017 已有），2022 用第二版（本地已有），**2023 全年及 2024–2025 只能走 ARCO 一阶保守重网格**（`prepare_era5_2023_arco.py`，2023 已在 2026-12-12 按 2022 验证后生成；2024/2025 同法未验证）。 |
| **NNJA convbufr** `s3://noaa-reanalyses-pds` | 2023：aircar 1,100 对象 14.0 GiB（与 V1 清单 1,100 一致）、sfcshp 1,460 / 13.6 GiB；2024：aircar 1,349 / 18.3 GiB、sfcshp 1,464 / 13.7 GiB；2025：aircar 1,420 / 24.2 GiB、sfcshp 1,460 / 13.9 GiB。窗口级缺口：2023 aircar 365 周期（355 两端全缺 + 10 部分缺）、2024 139、2025 50——**源缺档**（S3 清单本身无对象），非未下载 / 解码失败 / 真实零报告；成因元数据不可判定（见 §6）。公共领域（NOAA/NCEP）。 |
| **WB2/MADIS METAR 逐小时** `metar-timeObs-by-hour_2001-07-01T00_2024-01-01T00` | 2023 全年 8,760 小时分区 **HEAD 200 全部命中**；2024/2025 各 48 个（1 日 / 15 日 × 00/12Z）探测 **96/96 404**；布局名止于 2024-01-01T00；GCS 公共 JSON 列表不允许（`layouts_visible: null`）→ 是否存在更新布局 **UNKNOWN**。 |
| **AIFS 权重 / 静态场 / 重网格** | ckpt sha 与两份历史清单一致；static sha = manifest；earthkit 权重缓存未变。 |
| **元数据流量** | 两次探测合计 37.4 MiB（ARCO zmetadata 0.13 + 时间坐标 10.1 ×2、WB2 ERA5 时间坐标 1.4 ×2、NNJA 列表 2.7 ×2、METAR HEAD 8,856 ×2），17,746 次请求；无样本下载。 |

### 3.3 缺口（`missing.csv` 26,300 行逐周期；摘要）

2018 / 2020 / 2021 / 2022 aircar 9 / 23 / 36 / 123 周期（= V1）；2023 aircar 365；2024 ERA5 重网格 1,464 + METAR 1,464 + aircar 139；2025 同类 1,460 + 1,460 + 50。背景 `not_downloaded` 为未生成年份的预期状态，不计缺口。

## 4. D3 ｜ 受限实测与成本（`pilot.py`、`scripts/dataset_v2_cplus_{stage_profile,determinism}.py`）

### 4.1 回放 2019-01-15（da_train；容差运行前锁定为逐位）
- 暂存 `pilot/replay_2019/inputs/2019/` 仅符号链接到 6 帧（2019011412…2019011518）+ `constants_0p25.npy.zst`；旧链未修改：`/usr/bin/time -v venv-aifs-v1.1/bin/python run_aifs_background.py --inputs <暂存> --out <HDD>`，GPU 3 按 UUID 钉死；5 个输出（四相位 + 2019-01-16T00）。
- 结果：样本 ID / 时刻 / 82 通道名 / 形状 / 网格（lat、lon、气压）/ 有限性全部一致；参考文件 sha = 组装清单 sha = 组装文件 sha（`background_20190115T*.npz`）✓；**逐位 0/82**；逐通道最大绝对差（四相位最大）：msl 3.16 Pa、z_150 2.73 / z_1000 2.67 / z_100 2.61 / z_50 2.52 m² s⁻²，10u 0.074 / 10v 0.053 m s⁻¹，T2M 0.046 K（均值 0.0017），t_850 0.039 K，q 3.4e-5 kg kg⁻¹，w ≤0.014 Pa s⁻¹；相对参考 std：msl 2.4e-3、z 4e-4～2.6e-3、风 1.3～1.4e-2、T2M 2.3e-3、w 0.22（w 方差极小，绝对值 0.001–0.014 Pa s⁻¹）。
- 结构诊断（新文件与参考一致）：北极点行离散度 2.3–2.6、南极点行 1.0–1.4（N320→0.25° 对 ≈89.9° 环的插值继承），经度接缝比中位数 1.25–1.29——均为链路固有，参考文件同值。

### 4.2 差异定位（`determinism.json`，`scripts/dataset_v2_cplus_determinism.py`）
- 同一进程、同一两帧、bf16 默认：3 次前向两两 **均不逐位**，max 2.38 / 2.86 / 3.19，mean 0.023，rms 0.069–0.072；新 vs 旧 max 2.52、rms 0.083 → 比值 0.79；新 vs 本进程 run0 max 1.89、旧 vs run0 max 2.16。分组新 vs 旧：10u 0.060、10v 0.069、2t 0.032、msl 2.39、z 2.52、u 0.135、v 0.172、t 0.033、q 5.5e-5、w 0.018 Pa s⁻¹。
- 重网格权重：`~/.cache/earthkit-regrid/` 矩阵文件 mtime 2026-12-10/11（与 12-11 生成相同），输入分片同源（符号链接）→ 差异只来自 bf16 autocast 前向。`allow_tf32`（matmul False / cudnn True）为 venv 默认；无 `CUBLAS_WORKSPACE_CONFIG` 历史。
- 确定性模式（`use_deterministic_algorithms(True)` + `:4096:8`，保留 bf16 autocast）首次前向 **OOM**（申请 37.2 GiB，总 95 GiB 已占 83 GiB）→ 本机生产配置下无逐位模式。
- **判定**：逐位目标未达成但差异已完全定位并有界（物理量级 ≤ 0.05 K / 0.07 m s⁻¹ / 3 Pa，比 NC 残差 0.37 K 低两个数量级）。按计划停止扩展该链；D5 验收改为"生成文件 sha 账本 + 噪声包络容差（建议：T2M ≤0.1 K、10 m 风 ≤0.2 m s⁻¹、msl ≤5 Pa、z ≤5 m² s⁻²、t ≤0.1 K、q ≤1e-4、w ≤0.05 Pa s⁻¹ 的逐通道最大绝对差，取本次运行间噪声上界的 ≈1.5 倍）"，**待研究端批准**；再生成的背景不能以逐位 sha 复现，只能以统计等价 + 账本 sha 识别。

### 4.3 阶段剖析（`stage_profile.json`，2019011418+2019011500 → 2019-01-15T06）

| 阶段 | 冷读 s | 热读 s | 字节 |
|---|---|---|---|
| zstd 解码 t−6 h 帧 / t 帧 | 0.43 / 0.44 | 0.28 / 0.28 | 207.7 / 206.5 MB |
| 0.25°→N320 线性重网格（180 × 1,036,800 → N320） | 0.45 | 0.43 | — |
| AIFS 6 h 前向（bf16 autocast） | 4.62（含首次内核初始化） | **0.57** | 峰值显存 34,177 MiB |
| N320→0.25° + 7×7 盒平均 | 0.48 | 0.48 | — |
| `np.savez_compressed` 写 HDD | 0.29 | 0.29 | 8.23 MB |
| 合计 | 7.12 | **2.62** | — |

模型加载在首次 `run` 内（≈5 s）；整链小批（4–5 输出）实测 4.6–5.0 s/输出、峰值显存 50,677 MiB（含上下文）、`/usr/bin/time` 峰值 RSS 未能解析（见 §6）；历史同机同链 2026-12-11 全年 **869–999 输出/h**（3.6–4.1 s/输出）。下载 2 worker：16.0–16.7 MiB/s（14 帧 2.72 GiB，49–62 s/年）。

### 4.4 旧年份试点（nc_train；仅生成 +6 h 背景，无 NC/DA 评估，不按误差筛样）

| 试点 | 新下载帧 | 输出 | 结构检查 |
|---|---|---|---|
| 2008-01-01 四相位 | 2007123112, 2007123118, 2008010100, 2008010106, 2008010112（5 帧 991 MiB，59 s） | 4/4 | 4/4 通过；T2M 226–316 K、MSLP 95.4–105.6 kPa |
| 2012-02-29 四相位 | 2012022812, 2012022818, 2012022900, 2012022906, 2012022912（5 帧 998 MiB，62 s） | 4/4 | 4/4 |
| 2017-12-31 四相位 | 2017123012, 2017123018, 2017123100, 2017123106（4 帧 796 MiB，49 s）+ 复用本地 2017123112（2018 目录） | 4/4 | 4/4 |

配对：每周期 t−12 h / t−6 h 两帧均在暂存中（`frames_present` 12/12）；极点 / 接缝诊断与 2019 参考同量级。未覆盖：ERA5 1.5° 2008–2017 目标、月尺度批次、HDD 冷缓存下的持续吞吐（见 §6）。

### 4.5 成本：实测 vs 外推（`cost.json`、`cost_by_batch.csv`；复用不重复计费）

| 批次 | 周期 | 新帧 | 背景 | 外部流量 GiB（AIFS帧/ERA5/NNJA/METAR） | HDD 常驻 TiB 保留帧/帧暂存 | 月暂存峰值 GiB | GPU·h 实测小批/历史速率 | 下载墙钟 h（2w/12w） | NNJA 解码 CPU·h（8w 墙钟） | 瓶颈 |
|---|---|---|---|---|---|---|---|---|---|---|
| nc_decade_2008_2017 | 14612 | 14614 | 14612 | 2967.9（2838.3/129.6/0.0/0.0） | 3.01/0.24 | 25.7 | 19.81/16.81 | 49.5/52.4 | 0.0（0.0） | download_12_workers_proxy30 |
| primary_test_2023 | 1460 | 1460 | 1460 | 313.5（283.6/0.0/27.6/2.4） | 0.32/0.05 | 24.6 | 1.98/1.68 | 4.9/5.2 | 57.4（7.2） | nnja_decode_cpu_serial |
| secondary_test_2024 | 1464 | 1466 | 1464 | 329.7（284.7/13.0/32.0/0.0） | 0.34/0.06 | 25.7 | 1.98/1.68 | 5.0/5.3 | 66.7（8.3） | nnja_decode_cpu_serial |
| extended_test_2025 | 1460 | 1460 | 1460 | 334.6（283.6/13.0/38.1/0.0） | 0.35/0.07 | 25.6 | 1.98/1.68 | 4.9/5.2 | 79.4（9.9） | nnja_decode_cpu_serial |

- 合计外部流量 ≈3.95 TiB、GPU 16.8–19.8 + 3 × ≈1.7–2.0 h ≈ **22–26 GPU·h**；HDD 常驻 4.02 TiB（保留帧）或 0.42 TiB（帧暂存）；可用 22.9 TiB → 可行。
- 假设：帧 0.202 GiB（实测均值 207 MB）；ERA5 1.5° 13.9 GB/年（本地文件）；METAR 0.282 MiB/小时（本地 43,848 分区均值）；NNJA 字节按清单；解码按 V1 实测 872,383 s / 14,436 对象（≈48.5 CPU·h/年）按 raw 字节缩放；2023 复用本地 ERA5、2022-12-31 边界帧，2025 复用 2024-12-31 边界帧，2017-12-31 12/18 帧复用 2018 目录。
- 瓶颈区间：十年 NC 为**上行链路**（≈16 MiB/s ≈130 Mbit/s，2 与 12 worker 同速）；2023–2025 为 **NNJA 解码 CPU**（可并行）。2024–2025 ERA5 1.5° 若从本地 0.25° 帧推导则外部流量 −13 GiB/年但需等价性验证；METAR 2024–2025 成本 **UNKNOWN**（无源）。仅有清单的项为量级估计，不承诺工期。

### 4.6 预算消耗（`run_manifest.json.budget_consumed`）

| 项 | 消耗 | 上限 | 占比 |
|---|---|---|---|
| 新增外部传输（14 帧 2.72 GiB）+ 审计元数据 37.4 MiB | **2.76 GiB** | 16 GiB | 17 % |
| 新增持久数据（HDD 运行目录） | **2.85 GiB** | 32 GiB | 9 % |
| GPU（GPU 3 单卡：链 62.5 s + 剖析 ≈20 s + 确定性探针 ≈26 s） | **108.7 s = 0.030 h** | 1 h | 3 % |
| 并行 | 1 张 GPU、1 路重 I/O、2 个下载 worker（≤4） | — | — |

## 5. D4 ｜ 验收与交接

### 5.1 测试（`tests_summary.json`，`pytest_full.log/.xml`）
- 命令：`.venv/bin/python -m pytest tests -q -m "not slow and not requires_gcs" --junitxml=… -p no:cacheprovider` → **360 passed, 1 skipped, 43 deselected, 0 failed**，387 s。跳过：`tests/test_phase1a_nc.py::test_device_guard_accepts_single_allowed_card`（GPU 套件未以 GPU 2/3 钉卡运行，按既有标记跳过）。取消选择：slow / requires_gcs（含网络）。新增模块 35/35。
- 幂等：审计以缓存证据重跑 → `availability_by_year.csv / availability.csv / missing.csv / split_manifest.csv / lineage.csv` **逐字节一致**；日历 / manifest 签名 `ab543db6…` 不变；试点暂存可重建、下载 / 链按"已存在即跳过"恢复（本轮实际演练见 5.4）。
- 旧入口不变：`git status` 仅 6 项新增（`src/offgrid_da/dataset_v2/`、3 个脚本、1 个测试、小表目录），**tracked 文件零修改**；V1 / 旧权重 / 默认配置未动。
- 封存年：`POLICY_AUDIT_METADATA` 无数值角色；2022–2025 仅清单 / manifest / time 坐标；测试全部合成数据。
- 旧数据：`aifs_inputs`、`aifs`、`dataset_v1`、`era5_240`、`nnja`、`assembled_single_da_12` 今日 mtime 零触碰（`acceptance_checks.json`）。

### 5.2 就绪判定（`readiness.json`；准备就绪 ≠ 数据冻结）

| 批次 | 判定 | 阻塞项 | 条件项 |
|---|---|---|---|
| NC 十年 2008–2017 | **CONDITIONAL** | 无 | ① 回放非逐位（bf16 运行间噪声，比值 0.79）→ D5 容差待批准；② ERA5 1.5° 2008–2016 与 AIFS 帧尚未下载（2008–2017 仅试点 3 天）。组件：测试 ✓、身份 ✓、ARCO 覆盖 14,612/14,612 ✓、旧年份结构 12/12 ✓、预算可行 ✓、WB2 覆盖 ✓。 |
| 2023 primary_test | **CONDITIONAL** | 无 | ① aircar 源缺档 365 周期（成因元数据不可判定）；② METAR 8,760 分区在源但未解码（报文族 / 到报字段 / 产品换代待解封后验证）；③ 背景 1/1,460；④ 容差同上。ERA5 本地 1,460 ✓、sfcshp 1,460 ✓。 |
| 2024 secondary_test | **BLOCKED**（观测侧） | METAR 2024：WB2/MADIS 布局止于 2024-01-01T00（96/96 HEAD 404），桶列表不允许 → 来源无法核实 → DA 评估阻断 | 背景侧 CONDITIONAL：ERA5 1.5° 仅 ARCO 0.25°（重网格待验证）；aircar 139 缺档；背景 0/1,464；容差同上。 |
| 2025 extended_test | **BLOCKED**（观测侧） | METAR 2025 同上 | 背景侧 CONDITIONAL：同 2024；aircar 50 缺档；背景 0/1,460；+240 h 预报需 2026 年初参考场（400 条，只列不取）。 |

分批执行清单 `batches.json`（D5，未执行）：NC 输入按月（≈24.6 GiB/月流量上限、暂存 ≈26 GiB）、ERA5 1.5° 按年（13.9 GB）、背景按月（≈0.14 GPU·h/月，总 ≈17–20）、2023 整年（≈314 GiB、≈2 GPU·h、解码 57 CPU·h）、2024/2025 背景侧（≈664 GiB）、METAR 替代源评估（≤2 GiB）。**下一批推荐上限**：单月 ≤30 GiB 外部传输、≤32 GiB 新增数据、≤1 GPU·h、单路 I/O、≤4 worker；D5 启动前提：研究端批准容差与 aircar 2023 缺档处置。

### 5.3 预算、失败与恢复（`run_manifest.json`、`ledger.jsonl`、`pilot_ledger.jsonl`）
- 唯一中断：22:02:40 tmux 服务器随 OpenCode 服务器重启被杀（主机未重启，uptime 10 天；规则 4 场景），回放链写出 4/5 输出后终止，无计时记录；处置：ledger 记 `chain interrupted`（含部分输出 sha），删除 4 个可再生输出以获得整链计时，以 `setsid nohup tmux` 重启后 22:14:34 续跑完成（此后页缓存为热，已记入 `cache_state`）。
- 其余阶段退出码 0（`logs/audit.log` EXIT=0 ×2、`pilot_driver.log` EXIT_replay/profile/old/summary=0、`determinism.log` EXIT=0、`run_tests_driver.log` EXIT=0）。
- 恢复方法：审计重跑复用 `remote_evidence.json`（零流量）；暂存符号链接可重建；`prepare_aifs_inputs.py` 跳过已有帧；`run_aifs_background.py` 跳过已有 `state_*.npz`；GPU 步骤须在 tmux 中以 UUID 重启。

### 5.4 交接（AGENTS.md 规则 6）
实验 ID `dataset_v2_cplus` ｜ 阶段 **D0–D4 完成，停止**（D5 待研究端复核）｜ 负责端：服务器端执行与取证；下一接手端：研究端复核（容差、缺档处置、METAR 替代源）｜ 分支 `main`；计划 SHA `ffb17d84ff26bdad86f62e7145d90e0a1e11a956`；运行起始代码 SHA `ffb17d8`；交付 SHA 见提交后交接消息（本报告、代码、测试、小表一次提交）｜ 路径：报告本文件；计划 `docs/DATASET_V2_CPLUS_PLAN.md`；证据 `outputs/dataset_v2_cplus/20261220/`（HDD）与小表 `docs/experiment_logs/dataset_v2_cplus_tables/` ｜ 已验证：§0–§5；限制：§6 ｜ 下一步：研究端批准 → D5 按月构建 NC 数据；停止条件：本轮到此。

## 6. 未验证项 / 阻塞 / 条件

1. **D5 验收容差**：逐位不可达（§4.2）；建议噪声包络见 §4.2，需研究端批准后方可把 NC 十年升为 READY_FOR_PREP。
2. **METAR 2024–2025**：WB2/MADIS 布局止于 2024-01-01T00；桶不允许列表；替代源（MADIS 直连 / Iowa State）未评估——DA 评估阻断，解封后验证方法：候选源元数据（到报字段、报文族、站号一致性）→ 与 2023 WB2 重叠期逐报对账。
3. **ERA5 1.5° 2024–2025**：ARCO 一阶保守重网格（2023 法）未对 2024/2025 验证；或从本地 0.25° 帧推导的等价性未验证；2023 已按 2022 验证（2026-12-12）。
4. **2023 观测内容**：METAR / aircar / sfcshp 未下载、未解码；报文族、到报字段、产品换代、真实零报告 vs 源缺档未验证。
5. **aircar 2023 缺档 365 周期**（2024 139、2025 50）：S3 清单无对象；成因元数据不可判定（可能换代 / 迁移到其他前缀），需解封后核查替代前缀。
6. **NC 十年数据本体**：AIFS 帧 14,614、ERA5 1.5° 2008–2016 均未下载；全年持续吞吐与 HDD 冷缓存下的 I/O 未在月尺度实测（历史 869–999 输出/h 为同机参考）。
7. `/usr/bin/time -v` 的峰值 RSS 未能从日志解析（`peak_rss_GiB: null`）；峰值显存 50,677 MiB（nvidia-smi 采样）/ 34,177 MiB（torch 分配）已记。
8. V1 `freeze/v1.0/split_manifest.json` 与 `audit/availability.csv` 对 2018 aircar 缺档计数不一致（10+22 vs 9），成因未查；不影响本轮（本轮按逐周期清单 = availability.csv）。
9. AIFS 1.1 对 2008–2022 在训练窗内（外部预训练接触，已披露）；HealDA v2 仅 2025+ 样本外。

## 7. 代码、测试与提交

- 新增：`src/offgrid_da/dataset_v2/{__init__,common,split,access,manifest,audit,lineage,pilot,pilot_cli,cost,cost_cli,readiness,readiness_cli}.py`；`scripts/dataset_v2_cplus.py`（d0 / split / audit / pilot-* / cost / readiness / run-tests / run-manifest / export-tables）、`scripts/dataset_v2_cplus_stage_profile.py`、`scripts/dataset_v2_cplus_determinism.py`（后两者在 AIFS venv 运行）；`tests/test_dataset_v2_cplus.py`（35 项）；本报告；小表 `docs/experiment_logs/dataset_v2_cplus_tables/`；索引 / 注册表 / 依赖导航各一条。
- 旧链 `experiments/aifs-background/{run_aifs_background,prepare_aifs_inputs}.py` **未修改**，试点通过符号链接暂存 + `--data-root` 指向 HDD 运行目录调用。

## 8. 复算命令（服务器；`cd` 仓库根；长步骤在 tmux 中）

```
.venv/bin/python scripts/dataset_v2_cplus.py d0
.venv/bin/python scripts/dataset_v2_cplus.py split                       # 日历 + 签名 + 预报分母
tmux new-session -d -s dataset_v2_cplus_audit 'cd <仓库> && .venv/bin/python scripts/dataset_v2_cplus.py audit --threads 12 2>&1 | tee outputs/dataset_v2_cplus/20261220/logs/audit.log'
.venv/bin/python scripts/dataset_v2_cplus.py audit --remote-evidence outputs/dataset_v2_cplus/20261220/audit/remote_evidence.json   # 零流量重跑
.venv/bin/python scripts/dataset_v2_cplus.py pilot-replay --gpu 3          # 暂存 + 旧链（UUID 钉卡）+ 比对
.venv/bin/python scripts/dataset_v2_cplus.py pilot-profile --gpu 3         # 阶段剖析（AIFS venv）
CUDA_VISIBLE_DEVICES=GPU-7f325da3-4c4e-9abc-9b82-13bd9b7dac72 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  /home/user/ssd/jialiang/offgrid-da/venv-aifs-v1.1/bin/python scripts/dataset_v2_cplus_determinism.py --inputs outputs/dataset_v2_cplus/20261220/pilot/replay_2019/inputs/2019 \
  --out outputs/dataset_v2_cplus/20261220/pilot/determinism.json --stamps 2019011418 2019011500 \
  --replay-new outputs/dataset_v2_cplus/20261220/pilot/replay_2019/out/state_20190115T06.npz --replay-old experiments/aifs-background/data/bg_aifs_train_2019/state_20190115T06.npz -n 3
.venv/bin/python scripts/dataset_v2_cplus.py pilot-old-years --gpu 3 --workers 2   # 2008 / 2012 / 2017：下载 14 帧 + 链 + 结构检查
.venv/bin/python scripts/dataset_v2_cplus.py pilot-summary && .venv/bin/python scripts/dataset_v2_cplus.py cost
tmux new-session -d -s dataset_v2_cplus_tests 'cd <仓库> && .venv/bin/python scripts/dataset_v2_cplus.py run-tests'
.venv/bin/python scripts/dataset_v2_cplus.py readiness && .venv/bin/python scripts/dataset_v2_cplus.py run-manifest && .venv/bin/python scripts/dataset_v2_cplus.py export-tables
```

**到此停止。** 未执行 D5 及后续；未启动全量下载或正式训练；默认 NC、旧权重、V1.0.1 均未改动。
