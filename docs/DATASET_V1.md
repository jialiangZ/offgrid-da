# Dataset V1 — 数据使用说明

> 版本 `v1.0` ｜ 计划 [`OBSERVATION_SELECTION_PLAN.md`](OBSERVATION_SELECTION_PLAN.md) @ `03c1ccd` §D0–D8 ｜ 冻结清单 `outputs/dataset_v1/freeze/v1.0/dataset_v1.json`（服务器）｜ 实验记录 [`experiment_logs/2026-12-18_dataset_v1_数据整理与冻结报告.md`](experiment_logs/2026-12-18_dataset_v1_数据整理与冻结报告.md)

本页回答"怎么用"。所有路径相对仓库根目录；`outputs/` 与 HDD 数据目录不入库，清单中的 sha256 用于核对。

## 1. 一句话

Dataset V1 把 **METAR H6、ACARS（NNJA aircar）、漂流浮标（NNJA sfcshp）** 三类观测与 **AIFS-single-1.1 +6 h 背景 / ERA5 参考** 按 UTC 有效时刻配对，分成 `raw → canonical → derived` 三层：底层只有物理量、显式掩码与 QC 状态，不含归一化、邻居数、模型维度或任何 checkpoint 相关量；归一化、新息、抽稀、选邻都在派生层按签名计算。2018–2020 训练（4,384 周期）、2021 验证（1,460）、2022 锁定（1,460；其中 00Z 365 周期为原开发复评子集）、2023 封存（只做了完整性检查）。

## 2. 存储布局（v1.0.1 起：HDD 为权威副本，NVMe 只留被实测证明有收益的热集）

| 逻辑路径 | 实际位置 | 说明 |
|---|---|---|
| `outputs/dataset_v1` | `/home/user/hdd/jialiang/offgrid-da/data/dataset_v1/`（符号链接） | V1 全部产物（canonical、三源周期视图、静态场、统计、审计、冻结清单、账本） |
| `outputs/cache` | `/home/user/hdd/jialiang/offgrid-da/data/outputs_cold/cache/` | WB2/MADIS METAR 小时分区（43,848 文件） |
| `outputs/metar_multivar_cache`、`outputs/da_sample_cache`、`outputs/obs_time_pilot/*`、`outputs/obs_selection_h6/*` | `/home/user/hdd/jialiang/offgrid-da/data/outputs_cold/<原相对路径>` | 历史观测缓存与原始下载（冷缓存） |
| NNJA raw、AIFS 背景、ERA5 | 原 HDD 路径（未移动） | `/home/user/hdd/jialiang/offgrid-da/data/{nnja,aifs,arches}` |

- 切换方式：逐项把 NVMe 原目录改名到 `outputs/_rollback_<stamp>/`，再在原路径建立指向 HDD 副本的符号链接——**逻辑入口不变**，历史脚本（`outputs/cache`、`obs_time_lib.CACHE_DIR`、`MultivarMetarDataset`）无需修改即可继续工作。
- 运行时守卫：`outputs/dataset_v1/.storage_device` 记录权威副本所在设备；所有 V1 入口在启动时解析根目录并核对设备，**HDD 未挂载时立即报错**（不会把数据写回系统盘）。可用 `OFFGRID_DA_DATASET_V1_ROOT` 临时改根（测试与布局对比用）。
- 迁移账本（逐文件 SHA256、复制、校验、发布、切换、回收）在 `/home/user/hdd/jialiang/offgrid-da/data/{dataset_v1,outputs_cold}/_migration/`；路径映射见 `audit/storage_paths.csv`。

## 2b. 目录与分层

```
HDD  /home/user/hdd/jialiang/offgrid-da/data/nnja/{aircar,sfcshp}/YYYY/MM/gdas.YYYYMMDD.tHHz.<stream>.bufr_d.nr   raw（116.5 GiB，逐对象 sha256）
outputs/dataset_v1/
  raw/            inventory.json（S3 清单 2018–2022 + 2017-12 边界对象 + 2023 仅清单）、ledger.jsonl / ledger_summary.json（下载账本）、verify.json
  canonical/      <stream>/YYYY/MM/<object>.parquet（逐报记录，物理量，QC 位，变量掩码）+ 月 manifest + manifest.csv/summary.json
  cycles/metar/   YYYY/YYYYMMDDTHH.npz（每站×变量×小时槽最新合规报，物理量，含留出站与别名标记）+ manifest.json / stations.csv
  cycles/aircraft/, cycles/drifter/   YYYY/YYYYMMDDTHH.npz（严格窗口记录：时间窗 + 到报 + 去重，无抽稀）+ manifest.json / funnel.csv
  static/         static_1p5.npz（8 个候选通道 + 3 个评分掩码 + 0.25° 源场）+ manifest.json
  stats/<sig>/    state_stats.json / obs_stats.json / loss_weights.json；stats/current.json 指向当前版本
  audit/          availability.csv（2018–2023 每周期每组件）、validation_cycles.csv、coverage_*.csv、archive_*.csv、age_latency_*.csv、
                  acars_pressure_bands_*.csv、state_channels_subset.csv、innovation_and_orography_*.csv、legacy_*_check*.json/csv、
                  load_performance.json、assets.csv、tests_summary.json、figures/*.png
  freeze/v1.0/    dataset_v1.json（只读版本清单）、split_manifest.json、checksums.sha256
  logs/           download.log / decode.log / metar_view.log / views.log / stats.log / audit.log / pytest_regression_dataset_v1.log
```

| 层 | 内容 | 不包含 |
|---|---|---|
| raw | NNJA BUFR 对象（HDD，账本）；WB2/MADIS METAR 小时分区（`outputs/cache`，内容寻址）；AIFS 背景（2018–2021 组装集、2022 `bg_aifs_2022`）；ERA5 `era5_240` | — |
| canonical | 逐报/逐站变量记录：位置、时间（obs / received）、物理值、单位、QC 位、变量掩码、平台标识（含掩码标记）、原对象定位（file/msg/subset 或 file_idx/msg/subset） | 归一化、新息、抽稀、邻居、模型维度、任何权重 |
| derived | 每周期视图（时间窗 + 到报 + 去重；抽稀为可选参数）、背景等价值与新息（观测算子）、归一化副本、静态场取值、K 邻居 | 不落盘到底层；缓存键 = 全部输入的签名 |

## 3. 约定

- **时间窗** `t − 6 h < obs_time ≤ t`（下界开、上界闭；V1）。历史 C0/C0+ 审计两端都含等于，参数 `lower_bound="closed"` 可复现。
- **到报** `received ≤ t + 30 min`，必须有可核实的到报时刻才进严格输入；晚到修订报不替换当时可用的记录（去重保留最早到报）。
- **去重键** ACARS（平台, 观测分钟, 0.001° 位置）；浮标（平台, 观测分钟）；平台标识被掩码（MASKSTID / 缺失）时用内容键（0.01° 位置 + 分钟），匿名平台不合并为一个站。
- **单位** K、m/s、Pa、m、度、UTC；经度 [0, 360)。
- **网格** 1.5°：lat 90 → −90（121）、lon 0 → 358.5（240）；状态 82 通道 = 4 地面 + 6 变量 × 13 层（`offgrid_da.data.full_state_data.CHANNELS` 顺序）。
- **背景** AIFS-single-1.1 +6 h（起报 t − 6 h），N320 → 0.25° → 7×7 盒平均 → 1.5°；**参考** ERA5 1.5°。配对按 UTC 有效时刻，不按数组下标。
- **划分** 训练 2018–2020（4,384）、验证 2021（1,460）、测试 2022（1,460；`test_00z` = 00Z 365 周期开发复评子集，不重复计数）、2023 封存。
- **METAR 划分** 原 20 % 留出（`station_role`，seed 42）与 7 组别名隔离不变；留出实测只出现在 `evaluation["metar_heldout"]`。

## 4. 记录模式

### canonical（parquet，每个 NNJA 对象一个文件）

公共列：`source_id, file, msg, subset, report_id`（定位）；`platform_id, platform_masked`；`lat, lon`；`elev_m`（sfcshp SELV）；`obs_time, received, rcts`（UTC）；`receipt_verifiable`；`qc_flags`（位：1 无时间, 2 位置无效, 32 无可用高度, 64 质量码 ≥ 3, 128 类别排除, **256 无到报（注记）**, **512 平台掩码（注记）**；`REJECT = 1|2|32|64|128`）；`var_ok`（位 0 T，1 u/v，2 PMSL）；`T_k, wdir_deg, wspd_ms, u_ms, v_ms`（u = −s·sin dir, v = −s·cos dir）；`rsrd, exprsrd_h, bbb, corn`。
aircar 另有 `prlc_pa, ialt_m, flvl_m, flvlst_m, psal_m, hmsl_m, heit_m, p_hpa, p_source`（PRLC 直接气压优先；FLVL/FLVLST/PSAL/IALT 标准大气；HMSL/HEIT 不用）、`pof, dpof, qmat, qmwn, qmdd, td_k, mixr, rehu`。
sfcshp 另有 `s1_class`（仅 `drifting_buoy` 入库）、`td_k, pres_pa, pmsl_pa, sst_k`（SST 不作气温、站压不作 MSLP）、`tiwm, hsaws_m, pcat, itso, tost, qmat, qmwn, qmpr, qmdd, qmst, buhd, shpc, bpid`。

### cycles/metar（npz，每周期）

`station_id[S]`, `station_idx[N]`, `variable[N]`(0 T2M,1 U10,2 V10,3 Td,4 MSLP), `bin[N]`(1..6, bin k = (t−k h, t−(k−1) h]), `value[N]`(f64), `lat, lon, elev`(f32), `obs_s, recv_s`(2018-01-01Z 起秒), `age_min, latency_min`, `quality`, `role`(0 context / 1 heldout), `alias_excluded`(context 角色的别名站), `funnel`(json), `raw_sha256/raw_keys`（8 个小时分区）, `window_h`, `latency_cutoff_min`。

### cycles/aircraft、cycles/drifter（npz，每周期）

`lat, lon, elev_m, obs_s, recv_s, platform_idx, platform_key, platform_id[S], platform_masked[S], qc_flags, var_ok, T_k, u_ms, v_ms, wdir_deg, wspd_ms, rsrd, bbb_present, corn, file_idx, msg, subset`；aircar：`p_hpa, p_source, prlc_pa, ialt_m, pof, dpof, qmat, qmwn`；drifter：`pmsl_pa, pres_pa, sst_k, tiwm, hsaws_m, s1_class, qmat, qmwn, qmpr`；`funnel`（json：原始行数、QC 通过、窗口内、到报、去重、token 数、平台数、年龄/延迟分位、状态 `ok | partial_archive | archive_missing | decode_failed | empty`）。缺档周期只含 `status` 与 `funnel`（显式空块）。

### static（npz）

`land_fraction, orography_m, orography_std_m, sin_lat, cos_lat, sin_lon, cos_lon, coast_distance_km`（[121,240] f32）；评分掩码 `ocean_lt0.5, ocean_lt0.1, land_ge0.5`；0.25° 源 `lsm_0p25, orography_0p25_m, latitude_0p25, longitude_0p25`。

## 5. 读取接口（D6）

```python
from offgrid_da.dataset_v1.dataset import OffgridDataset, collate_offgrid, collate_packed

ds = OffgridDataset(split="val", sources=("metar", "aircraft", "drifter"), include_static=True, state_layout="flat")
s = ds[0]
# s["background"] [82,121,240] 物理量；s["background_normalized"]；s["target"]（ERA5，绝不作为模型输入）
# s["static"] [8,121,240]；s["observations"]["metar"|"aircraft"|"drifter"]：动态长度记录表 + 显式掩码
# s["evaluation"]["metar_heldout"]（仅 val/test）；s["metadata"]：sample_id、valid_time、各源可用性、派生签名
batch = collate_offgrid([ds[0], ds[1], ds[2]])       # 每源 padding 到批内最大长度，mask [B, n_max]
packed = collate_packed([ds[0], ds[1], ds[2]])       # 拼接 + segment [N_total]
ds2 = OffgridDataset(split="test_00z", state_layout="split")   # background = (surface [4,121,240], upper [13,6,121,240])
```

`state_layout="flat"|"split"` 可逐值互逆（`io.split_state / flatten_state`）。参数：`normalization="legacy_state"`（da_12 状态矩，复现 H6）或 `"obs_moments"`（V1 观测统计）；`interp_mode="logp"`（V1 算子）或 `"nearest"`（C0 约定，仅参考适配器）；`surface_clamp_hpa=1050`；`thinning=None`（不抽稀）或 `{"name": "c0_track_10min_50hpa_cap24"}`；`derived_cache=<dir>`（派生特征按签名缓存，签名不符即报错）；`strict_sources=True`（缺档周期抛错而非空块）。

观测算子（`offgrid_da.dataset_v1.operator`）：`bilinear`（周期经度）、`interp_logp`（气压对数插值，恰在层面取层面值，越界无效，可选地表钳制）、`state_equiv(background, source, lat, lon, p_hpa)`（露点无直接通道 → `supported=False`，实测保留不替代）、`StaticFields.at / orography_at / land_fraction_at`。

## 6. 旧视图兼容

- **H6**：`legacy_h6.legacy_h6_tokens(valid)` 从 V1 METAR 视图逐位重建生产 L6/H6 token 块（排序 (variable, station)、da_12 状态矩、float32 算术、6 槽历史）；`compare_with_cache` 与冻结缓存 `obs_time_pilot/metar_cache/befdbf86…` 逐张量相等；`forward_check` 用冻结 H6 权重（`runs/h6/seed42/best.pt`）比较分析场，最大差 0.0（见 `audit/legacy_h6_check.json`）。
- **C0+ 参考适配器**：`legacy_sources.legacy_source_tokens(source, valid, lower_bound="closed", thin=True)` 重建 C0 18 维 ACARS / 16 维浮标 token（历史约定：下界含等于、C0 抽稀、最近层归一化与新息）；`compare_with_c0plus` 在 C0+ 设计周期上逐 token 对账（`audit/legacy_source_adapter_vs_c0plus.csv`）。与 C0+ 的差异独立列账：下界开/闭、掩码平台内容键（浮标 token 增加）、变量级 QC、同到报分钟的并列次序、log-p 算子。
- 旧入口（`obs_time_lib.ExpData`、`h6_sources_lib.SourceExpData`、`obs_sources.cache`）未改动，历史实验照常可构造。

## 7. 统计与权重

`stats/<sig>/state_stats.json`：训练期 4,384 个背景场、全部格点的 82 通道均值/标准差（与 legacy `normalization.json` 的最大相对差见文件）；`obs_stats.json`：每源 × 变量（× 气压层带）的值 / 背景等价值 / 新息 / 年龄 / 延迟的 n、均值、标准差、分位数，仅训练期可输入记录（METAR 仅 context 站、别名排除；留出站从不进入）；`loss_weights.json` 引用冻结的 da_09 误差配权（路径 + sha256）。物理 RMSE = 归一化 RMSE × 状态标准差；风矢量 RMSE = u、v 平方误差池化后开方。

## 8. 已知限制

见冻结清单 `limitations` 与实验记录 §8：aircar 档案缺档（2021 年 7–10 月各 25/26 日、2022-03-22 00Z、2022 年 4 月整月；窗口级缺档 191/7,304 周期，显式空块或部分窗口，分母不变）；浮标风屏蔽；METAR 约 1.8 % 记录到报早于观测（时钟偏差）；2023 封存（ERA5 齐、AIFS 背景未备、aircar 清单 1100/1460）。

## 9. v1.0.1 修订（2026-12-18）

- **P1 派生缓存隔离**：签名加入规范化来源集合、严格模式、是否含留出记录与缓存格式版本；旧缓存（无这些字段）永不命中；命中路径与新建路径执行同一套严格模式检查；非法来源直接拒绝；来源顺序等价的集合共享签名。
- **P2 漂流浮标（2020-10-22 ≈ 06Z 起骤减 3.6 倍）**：NNJA 把大部分漂流浮标报文迁到 `IOB*` 报文族，其子集只带高精度位置描述符（005001/006001）且无 SHPC；历史解码器只读粗位置（005002/006002）、分类只认 BPID/呼号/`S[NMI]V` 模式 → 报文被解码成"无位置 + other_marine"而剔除。v1.0.1：解码器回退到高精度描述符（10-22 之前的行逐位不变），`IOB`/`IOW` 报文带平台标识时归为漂流浮标；canonical 模式升至 `/2`，浮标周期视图与统计随之重建（v1.0 分片归档在 `_versions/v1.0/`）。
- **P3 复核**：新增逐记录插值标志（log-p / 恰在层面 / 钳制到最低层 1000 hPa / 无效）与"低于模式地形"标志（IALT 高度 < 1.5° ERA5 地形）；METAR 负到报延迟按年/站/幅度分桶复核（不改时间戳，单独给出排除敏感性）；v1.0 运行期代码一致性标为"未知"（清单记录 HEAD 03c1ccd 而实现是运行后才提交的 5084c66）。

## 10. 不做的事

本轮不训练、不做 AIFS 预报、不扩充其他观测来源、不删除任何原始数据/缓存/权重。下一代网络结构的任务另立实验；派生层签名机制已为"按 NC 哈希缓存新息"留出位置。
