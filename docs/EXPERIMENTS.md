# Experiment Index

命名规范(2026-11-03 起生效):`<系列>_<更新范围>_<序号>_<目的>`。

- **系列**:`single_da`(单周期同化,每时刻独立从 ERA5 生成背景)/ `cycling`(循环同化,分析回传)/ `report`(总结报告)/ `bg`(背景场数据)。
- **更新范围**:`t2m` = 仅更新 T2M;`full82` = 更新全部 82 通道。指**更新**了什么,不是输入了什么(完整输入 ≠ 完整更新)。
- **序号**:实验在各自序列中的时间顺序,`ls` 即按时间线排列。

> **按日期浏览**（2026-12-02 起）：`experiment_logs/README.md`。本表保留目录/命名/权重依赖的导航职责；人工实验日志与报告已归档到 `experiment_logs/`（下表"文档"列为新路径）。

旧名 → 新名的机器可读映射见 `docs/renames.json`。**注意:各实验目录内部的历史
JSON(protocol/frozen/status)仍嵌有改名前的绝对路径,反查请用该映射表。**
配置文件名未改:`configs/da/single_cycle_v1.json` ↔ `single_da_02`,
`configs/da/full_state_input_v2.json` ↔ `single_da_05`。

> **归档（2026-12-06）**：single_da 全系列（00–11）、cycling 全系列、下方「背景场数据」中的
> ArchesWeather 家族，以及依赖它们的 traditional_da_v1，随 ArchesWeather 线一并归档；目录、权重与
> 依赖关系原样保留以便复现，但不再重生成其背景。见 `experiment_logs/2026-12-06_ArchesWeather线_归档记录.md`。
> 延续线只有 single_da_12（AIFS 背景）。

## Single DA 系列

| 目录(新名) | 旧名 | 内容 | 状态 | 文档 |
|---|---|---|---|---|
| `single_da_00_model_check_crossattn` | cross_attention_validation | 交叉注意力组件工程验证(entry/layered 注入、padding、无观测恒等) | 完成 | `experiment_logs/2026-10-31_single_da_00_交叉注意力模型检查_运行记录.md` |
| `single_da_01_preflight_smoke` | single_cycle_preflight | 训练链路 smoke、断点续训、Baseline 0 验收 | 完成,被 02 取代 | `experiment_logs/2026-10-31_single_da_01_预检与Baseline0全年化_运行记录.md` |
| `single_da_02_t2m_dim32_main` | single_cycle_v1 | T2M 主实验:DA vs Neural Correction,dim32,2018–2020 训练 / 2021 验证 | 完成 | `experiment_logs/2026-11-01_single_da_02_T2M主实验dim32_运行记录.md` |
| `single_da_03_t2m_test_2022` | single_cycle_test_2022 | 02 的选定模型在 2022 全年独立测试 | 完成 | — |
| `single_da_04_t2m_controls_ablation_oi` | single_cycle_controls_v2 | NC 对照(seed42/43/44)、观测屏蔽/打乱消融、局地 OI 基线;NC 权重被 t2m 系 Cycling 引用 | 完成 | `experiment_logs/2026-11-02_single_da_04_NC对照与消融与OI_运行记录.md` |
| `single_da_05_input82_ablation` | full_state_input_v2 | 82 通道输入 vs T2M 掩码输入(均只更新 T2M,参数匹配);DA 权重被 t2m 系 Cycling 引用 | 完成 | `experiment_logs/2026-11-02_single_da_05_82通道输入消融_运行记录.md` |
| `single_da_06_obs_metar5_prep` | metar_multivar_v1 | 五变量 METAR 观测接入(T/U/V/Td/MSLP,数据层,未训练) | 完成 | `experiment_logs/2026-11-02_single_da_06_五变量METAR接入_运行记录.md` |
| `single_da_07_full82_small_stopped` | full_update_v1 | 82 通道全状态更新训练·小模型(dim32),因模型放大中止 | 中止 | — |
| `single_da_08_full82_large` | full_update_large_v1 | 82 通道全状态更新训练·大模型(dim128/depth4/heads8,seed42/43);权重被 cycling_full82_02 冻结引用 | 完成 | — |
| `single_da_09_full82_loss_balanced` | error_balanced_v1 | 误差配权损失(10 组各占 0.1)重训 DA/NC + 旧冻结模型消融诊断 | 完成 | `experiment_logs/2026-11-02_single_da_09_full82误差配权损失_运行记录.md` |
| `report_single_da_20261102` | single_da_report_20261102 | Single DA 系列总结报告(图 + 证据包) | 完成 | 报告在目录内 |

## Cycling DA 系列

### t2m 线(仅更新 T2M;权重来自 single_da_04/05)

| 目录(新名) | 旧名 | 内容 | 状态 |
|---|---|---|---|
| `cycling_t2m_01_pilot_4win_5d` | cycling_pilot_v1 | 四季 4×5 天试点(free/NC/DA/masked_DA);结果分析已归档 `experiment_logs/2026-11-02_cycling_t2m_01_首轮循环结果分析.md` | 完成,结论被 03/04 扩展 |
| `cycling_t2m_02_alpha_scaling` | cycling_scaling_v1 | 增量 α=0/0.25/0.5/1 缩放:T2M 收益 vs 其他 81 通道退化权衡 | 完成 |
| `cycling_t2m_03_24win_raw` | cycling_24windows_v1 | 2021 年 24×5 天原始循环记录 | 完成 |
| `cycling_t2m_04_24win_eval` | cycling_evaluation_v1 | 24 窗口扩展评估(区域/留出站点/月份分组) | 完成 |
| `cycling_t2m_05_15day` | cycling_15days_v1 | 24×15 天(60 周期)长循环,延伸至 2022-01 | 完成 |
| `cycling_t2m_06_confirm_2023` | cycling_confirmation_2023_v1 | 2023 年 24 窗口×60 周期确认实验;数据=ARCO 重网格分片(与 WB2 口径验证至噪声级);DA 优于 free/NC(双种子、全球/留出站/区域一致) | 完成 | `evaluation_report.md` 在目录内 |

### full82 线(82 通道全状态更新;权重来自 single_da_08)

| 目录(新名) | 旧名 | 内容 | 状态 | 运行记录 |
|---|---|---|---|---|
| `cycling_full82_01_small_superseded` | full_update_cycling_v1 | 全状态循环·小模型 | 被大模型取代 | `experiment_logs/2026-11-02_cycling_full82_01_全状态循环小模型_运行记录.md` |
| `cycling_full82_02_large` | full_update_large_cycling_v1 | 全状态循环·大模型,24×5 天,十分组平衡 RMSE 主指标;当前多变量循环主结果 | 完成 | `experiment_logs/2026-11-02_cycling_full82_02_全状态循环大模型_运行记录.md` |

## 观测诊断系列（2026-11-08 起，合成观测方案）

目的：区分"网络不会用观测"(H1)与"观测与参考场不一致限制收益"(H2)。
完整动机/结论见 `EXPERIMENT_REGISTRY.md` 阶段 4；按日期浏览见 `experiment_logs/README.md`。

| 目录 | 内容 | 状态 |
|---|---|---|
| `obs_diagnostics_2021` | 第一步:创新量分解 d/r/相关性,分月/纬度/高程/时间偏移分组,日块 bootstrap | 完成 |
| `step2_local_baseline` | 第二步:局地高斯创新订正基线(真实/合成双臂,训练集调优半径×增益) | 完成 |
| `step2_synthetic_da` | 第二步:合成观测 DA 匹配训练(seed42/43)+ 四臂对照(结论已归档 `experiment_logs/2026-11-09_合成观测S2_四臂对照结论.md`) | 完成 |
| `step3_obs_content` | 第三步:观测内容替换诊断(零创新/打乱/注意力关,1460 周期)+ 归因 | 完成 |
| `step3_impulse` | 第三步:单站脉冲响应探针(稠密区 400km vs 稀疏区 1200km 足迹) | 完成 |
| `step3_spatial` | 第三步:空间分层评估(距观测距离分桶 + 留出站分层,收益集中 <300km 桶) | 完成 |
| `step4_noise_response` | 扩展①:噪声剂量-响应(k=0→1 收缩曲线,H2 由噪声量级充分解释) | 完成 |
| `step7_nc_gain_da12` | da_12 匹配 NC/DA 的跨年观测边际(2021/2022 各 365 × 00Z;Δ = RMSE(NC) − RMSE(DA);逐周期充分统计量 + 按日期移动块 bootstrap + 距离/站点/季节分层;2026-12-02) | 完成 |
| `step7_nc_gain_da12/channels82` | Step 7 补充:全部 82 通道的观测收益(纯后处理 Step 7 逐周期统计量;逐通道 RMSE/G/相对收益 + 7 日 bootstrap;6×13 热图;2022 主 / 2021 参照;2026-12-02) | 完成 |
| `step8_heldout_station_td_mask_da12` | 留出站实测验证 + 露点屏蔽消融(2022 365 × 00Z;参考 = 留出站自己的 METAR T2M;臂 背景/NC/DA/DA 屏蔽露点;距离/海拔/时间偏移分层;配对 bootstrap;2026-12-02;含 `PROTOCOL.md`) | 完成 |
| `step8_5_scaling_da12` | 强基线与模型规模(Tiny/Small/Base × NC/DA × s42/s43,30 epoch;D 阶段 NC-Wide/DA-Metadata;含 audit/profile/smoke/runs/evaluation/summary;2026-12-13)。**权重依赖**:各臂 `runs/<scale>/<arm>/seed<seed>/{best,last,epoch10}.pt` 可续跑但不得改写;`last.pt` 带签名校验;恢复命令见结果报告 §6 | ⏸ 已暂停(1/12 完成,Tiny DA s42 可续跑) |
| `phase1a_2_nc_fix_overfit/20261220` | Phase 1A.2 修复 NC 复核流程 + ArchesWeather 过拟合调查（R1–R4 / D1–D4；只读母实验与 1A.1；2026-12-20）。含 r1/r2/r3r4 JSON+MD、固定方向重算的 f4–f7 与影子决策、`d1_literature/`、`d2_curves.json`、`d2_analysis.json`、`d2_replay/`（8 权重 × 384 样本 npz、4 个 last.pt 全年逐周期 jsonl 46 MB、8 个平均代理 npz，共 108 MB，可删可由 `--stage d2_gpu --force` 重建）、d3、d4、`report_tables.md`、`figures/`。**权重依赖**：只读引用 `outputs/phase1a_nc_selection/20261219/runs/{A,S}/seed{42,43}/{best,last,step_*}.pt`；无新权重登记（checkpoint 平均代理权重未保存为候选）。恢复任一阶段 `scripts/run_phase1a_2_overfit.py --stage <d2_curves|d2_gpu|d2_analysis|d3|d4|report>` / `run_phase1a_1_audit.py --stage <r1_anchors|r2_rebuild|r3r4|f4|f5|f6|f7> --prior outputs/phase1a_1_nc_audit/20261220` | ✅ 完成（原决定不变；D4 预案待研究端决定） |
| `phase1a_1_nc_audit/20261220` | Phase 1A.1 复核与条件冻结（F1–F7；只读母实验；2026-12-20）。含 `f1`–`f7` JSON、`f5_ps/`（1,460 个 1.5° ps + 分数掩码，2.3 GiB，可删可由 `--stage ps` 重建）、`f5f6_per_cycle.jsonl`（153 MB 逐周期充分统计量，不含预测场）、`report_tables.md`、`logs/`。**权重依赖**：只读引用 `outputs/phase1a_nc_selection/20261219/runs/{A,S}/seed{42,43}/best.pt`（候选登记 `f7_candidate_registry.json`，SHA 封存；不复制、不改写）；恢复任一阶段 `scripts/run_phase1a_1_audit.py --stage <ps|f1|f2|f3|f4|f5f6|f5|f6|f7|report>`。默认 NC 未覆盖 | ✅ 完成（A 登记为研究候选，needs_manual_review 保留） |
| `phase1a_nc_selection/20261219` | Phase 1A 四种静态背景订正网络选择（T/S/A/P × s42，入围 A/S × s43；30 轮统一配方；2026-12-19 → 12-20）。含 `preflight/`、`cache/`（103.7 GiB，可删可重建）、`smoke/`、`profile/`、`runs/<ID>/seed<seed>/{best,last,epoch10}.pt`、`evaluation/`、`summary/`。**权重依赖**：候选 A `runs/A/seed{42,43}/best.pt`（sha `304862e8…` / `dbb27231…`）、S `runs/S/seed{42,43}/best.pt`（`2601d982…` / `059fea62…`），两种子均保留、不得改写；`last.pt` 带签名可续跑；恢复 `scripts/launch_phase1a_nc.sh queue 2 3`（已完成臂跳过）。默认 NC 未覆盖 | ✅ 完成评估（候选 A 待人工复核，未冻结） |
| `obs_time_pilot` | 多源观测与时间窗口 Phase A–C + D-METAR(`runs/{m1,l6,h6}/seed{42,43}/best.pt` 两种子,统一评估 `evaluation/`,汇总 `summary/`;训练脚本 `scripts/train_obs_time.py`、队列 `scripts/launch_obs_time.sh`;原始探空/解码 parquet 在 `radiosonde/`,git 忽略;统一基线表 `baseline_audit/`、METAR 逐小时历史审计 `metar_history/`、NNJA/IGRA 探空审计 `radiosonde/`(原始报文与解码 parquet 在 `raw_nnja/`、`igra/`、`decoded/`,git 忽略)、32 周期 L6/H6/R 样本 `samples/`、五臂冒烟 `smoke/`、汇总 `summary/summary.md`;2026-12-13)。**权重依赖**:只读引用 da_12 四臂与 Step 8.5 Tiny 四臂的 `best.pt`;自身 6 个 checkpoint 在 `runs/` | 完成(A–C 审计 + D-METAR 正式训练 M1/L6/H6 两种子;E 预报衔接与探空正式训练未立项) |

结论速览（首轮收官版，详见 `experiment_logs/2026-11-18_合成观测诊断Round1_最终报告.md`；其中 2026-11-15 复核已将噪声交点更正为 k≈0.78–0.83）：**H1 为主（增益幅度
不足而非结构错误）+ H2 由噪声量级充分解释（k≈0.95 剂量闭合）**——完美观测下
神经 DA(−2.7%)只有局地基线(−5.5%)的 50%，缺口定位在 300–1000km 中距离桥接，
延长训练只收回 5–9.5%；真实观测下 DA(−1.45%)>局地基线(~0%)，跨变量利用是
网络优势面；2023 独立确认通过（−1.3%）。

## 背景场数据

| 目录(新名) | 旧名 | 内容 |
|---|---|---|
| `bg_t2m_train_2018_2020` | arches_backgrounds_train_2018_2020 | ArchesWeather T2M 背景,训练期 |
| `bg_t2m_val_2021` | arches_backgrounds_val_2021 | 同上,2021 验证期 |
| `bg_t2m_test_2022` | arches_backgrounds_test_2022 | 同上,2022 测试期 |

82 通道完整状态背景(5844 个状态,45G)在 `single_da_05_input82_ablation/backgrounds/`。
归一化统计在 `outputs/normalization/`(被全部数据集引用,勿动)。

## 权重依赖(清理前必查)

- t2m 系 Cycling 的 DA 权重 ← `single_da_05_input82_ablation/seed42,43/full82/best.pt`
- t2m 系 Cycling 的 NC 权重 ← `single_da_04_t2m_controls_ablation_oi/seed42,43/full82/formal/best.pt`
- `cycling_full82_02_large` ← `single_da_08_full82_large/seed42,43/{da,neural_correction}/formal/{best.pt,config.json,result.json}`(frozen.json 哈希校验)
- `single_da_03_t2m_test_2022` ← `single_da_02_t2m_dim32_main` 等的 best.pt

## 2023 确认实验重启注记

改名时(2026-11-03)kill 了等待进程 `wait_and_run_confirmation_2023.py`(原 PID 528203,
最后状态 `waiting_for_2023_data`,缺 1224 个时次)。脚本路径已更新为新目录名。
**2026-11-10/11 已完成**:2023 ERA5 分片由 ARCO v3 经一阶保守重网格生成(WB2 桶
无 2023 全年;2022 口径验证至数值噪声级,见 `experiments/.../data/era5_240/prepare_2023_report.json`),
协议重冻结(路径更新+5 脚本新哈希+分片哈希)后由等待脚本自动执行。
执行注记:geoarches/.venv 需补装 pyarrow;双种子并发下载 METAR 有缓存竞态,
seed42 因竞态失败后单进程补跑成功。结果:`evaluation_report.md`——
DA 2.280/2.282 K 优于 free 2.311 与 NC 2.296/2.303(−1.3% vs free),留出站、
北半球温带/欧洲/北美区域一致改善,热带微小(观测少),预声明协议无重选。

## 可行性试点（2026-12-06）

| 目录 | 内容 | 备注 |
|---|---|---|
| `outputs/res025_pilot/` | `summary.json`（两臂汇总 + 控制组复现检查）、`per_cycle_15.csv` / `per_cycle_025.csv`（逐周期）、`run.log`、`model_probe.json` / `model_probe.log` | 由 `scripts/pilot_res025_innovation.py` / `pilot_res025_model_probe.py` 生成，约 6 分钟可再生；不含权重。记录：`experiment_logs/2026-12-06_res025_可行性调研与试点_记录.md` |

## 观测选择调查（2026-12-16）

| 目录 | 内容 | 备注 |
|---|---|---|
| `outputs/obs_selection_h6/` | `inventory/`（`source_inventory.csv`、`source_inventory_monthly.csv`、`nnja_inventory_2018_2022.json`、`coverage.csv`、`coverage_by_phase.csv`、`coverage_satwnd_d15.csv`、`field_inventory.csv`、`storage_budget.csv`、`ingest_profile.csv`、`prepbufr_d15t00_by_type.csv`、`metar_field_audit.csv`）、`proxy/`（`proxy_S.csv`、`proxy_V.csv`、`*_monthly.csv`）、`decoded*/`（parquet + 逐文件 sha256 manifest）、`raw/`（git 忽略）、`download_ledger.json`、`summary/shortlist.md`、`manifest.json` | 由 `scripts/obs_selection_h6.py` 生成（inventory / download-samples / download-proxy / decode / audit / budget / ingest / proxy / report）；解码在隔离 `venv-bufr`。小表副本提交于 `docs/experiment_logs/obs_selection_h6_tables/`。不含权重；记录 `experiment_logs/2026-12-16_obs_selection_h6_PhaseAB_审计与筛选报告.md` |

| `outputs/obs_selection_h6/b2/` | `sample_manifest.json`（冻结 36 日 + 对象清单）、`download_ledger.json`（B2 独立 4 GiB 账本，首轮对象硬链接复用）、`source_inventory_b2_streams*.csv`（sfcshp/adpsfc 清单）、`aircraft_qc.csv` / `aircraft_cross_stream_sensitivity.csv` / `aircraft_units.json`、`proxy_by_date*.csv` / `proxy_aircraft_manifest.json` / `proxy_single_stream.csv`、`coverage_s1.csv` / `coverage_s2.csv` / `surface_fields.json` / `proxy_surface*.csv`、`satwnd_thinning.*`、`ascat_receipt_evidence.json`、`s3_time_evidence.json`、`thinning.csv`、`smoke_merged_branch.json`、`cost.csv`、`shortlist.md`、`manifest.json`、`decoded/`、`raw/`（git 忽略） | 由 `scripts/obs_selection_h6_b2.py` 生成（sample-manifest / decode-surface / aircraft-qc / aircraft-proxy / surface / checks / thinning / smoke / shortlist）；下载驱动 `scripts/obs_selection_h6_b2_download.py`。小表副本 `docs/experiment_logs/obs_selection_h6_b2_tables/`。记录 `experiment_logs/2026-12-17_obs_selection_h6_B2_复核报告.md` |
| `outputs/obs_selection_h6/c0/` | `cache/{aircraft,drifter}/<signature>/{YYYYMMDDTHH}.pt, manifest.json}`（每周期源 token 块 + 漏斗 + 原始 sha；git 忽略）、`configs/`（9 臂 × seed 42/43 配置、`cycle_indices.json`、冒烟索引）、`runs/{a_full,d_full,ad_full}/seed42/`（256 步冒烟 checkpoint 与记录）、`runs/ad_full_resume/` 与 `*_run1/_rerun/_resume_run1`（恢复与确定性对照）、`smoke_results_s*.json`、`resume_determinism.json`、`profile/resource_table.{csv,json}`、`coverage_2020.csv`、`neighbours_2020*.csv`、`evaluation/per_cycle_2020_*.jsonl + summary_2020_*.json`、`tables.md`、`logs/` | 由 `python -m offgrid_da.obs_sources.cache <source>` 与 `scripts/run_h6_sources_c0.py`（configs / smoke / eval / profile / coverage / neighbours / tables / export）生成；训练入口 `scripts/train_h6_sources.py`，共享库 `scripts/h6_sources_lib.py`。小表副本 `docs/experiment_logs/obs_selection_h6_c0_tables/`。**权重依赖**：只读引用 H6 `outputs/obs_time_pilot/runs/h6/seed{42,43}/best.pt`（B0 复用）与 METAR 缓存 `befdbf86…`。记录 `experiment_logs/2026-12-17_obs_selection_h6_C0_工程验证报告.md` |
| `outputs/dataset_v1/`（**v1.0.1 起为指向 HDD 的符号链接**：`/home/user/hdd/jialiang/offgrid-da/data/dataset_v1/dataset_v1/`；`cache`、`metar_multivar_cache`、`da_sample_cache`、`obs_time_pilot/{metar_cache,samples,radiosonde,metar_fetch,metar_history}`、`obs_selection_h6/{raw,b2/*,decoded*,c0/cache,c0plus/*}` 同样链接到 `/home/user/hdd/jialiang/offgrid-da/data/outputs_cold/<原路径>`；迁移账本 `_migration/`；v1.0 分片 `_versions/v1.0/`；`audit/storage_paths.csv`） | `raw/`（NNJA S3 清单 `inventory.json`、下载账本 `ledger.jsonl`/`ledger_summary.json`、`verify.json`；原始 BUFR 在 HDD `/home/user/hdd/jialiang/offgrid-da/data/nnja/`，git 忽略）、`canonical/{aircar,sfcshp}/YYYY/MM/*.parquet`（逐报记录 + 月 manifest、`manifest.csv`、`summary.json`）、`cycles/metar/`（7,304 npz + `manifest.json` + `stations.csv`）、`cycles/{aircraft,drifter}/`（7,304 npz + `manifest.json` + `funnel.csv`）、`static/`（`static_1p5.npz` + `manifest.json`）、`stats/<sig>/`（`state_stats.json`、`obs_stats.json`、`loss_weights.json`；`current.json`）、`audit/`（`availability.csv`、`validation_cycles.csv`、覆盖/年龄/气压层/缺档/新息/地形差表、`legacy_h6_check.json`、`legacy_source_adapter_vs_c0plus.csv`、`order_check.json`、`load_performance.json`、`assets.csv`、`tests_summary.json`、`figures/`）、`freeze/v1.0/`（`dataset_v1.json`、`split_manifest.json`、`checksums.sha256`）、`logs/` | 由 `scripts/dataset_v1.py <step>`（inventory / download / verify / decode（venv-bufr）/ metar_view / static / views / availability / assets / stats / audit / checks / order / tests / freeze）生成；解码 `src/offgrid_da/dataset_v1/decode.py`（隔离 venv-bufr）。小表副本 `docs/experiment_logs/dataset_v1_tables/`。**权重依赖**：只读引用 H6 `best.pt`（兼容前向检查）与 legacy `normalization.json` / da_09 配权；自身不含权重。记录 `experiment_logs/2026-12-18_dataset_v1_数据整理与冻结报告.md`，使用说明 `docs/DATASET_V1.md` |
| `outputs/obs_selection_h6/c0plus/` | `download_ledger.json`（1 GiB 账本，96 对象 551 MiB）、`raw/`（相邻 BUFR，git 忽略）、`decoded/`（相邻文件 parquet + manifest）、`mask/`（`era5_lsm_1p5.npz` + `manifest.json` + `raw/`）、`audit/`（`neighbour_audit{,_by_cycle}.csv`、`*_samename_only.csv`、`missing_by_phase.csv`、`missing_2022_00Z.csv`、`missing_cycles.csv`、`missing_monthly_rates.csv`、`archive_audit.json`、`window_audit*.csv/json`、`window_fetch_plan.json`）、`profile/`（`profile.csv/json`、`io_cold_read.json`）、`configs/`（C1 8 臂 × 2 种子，邻居 A K48 / D K24）、`runs/`、`runs_serial/`、`smoke_results_s42.json`、`resume_ad_meta_s42.json`、`engineering_summary.json`、`evaluation/`、`tables.md`、`logs/` | 由 `scripts/c0plus_{mask,archive_audit,window_audit,neighbour_audit,profile,smoke,collect,export}.py` 与 `scripts/eval_h6_sources.py` 生成；缓存 `outputs/obs_selection_h6/c0/cache/{aircraft,drifter}/f5c9ecdd… / bdafd6c5…`（修正读档）。小表副本 `docs/experiment_logs/obs_selection_h6_c0plus_tables/`。**权重依赖**：只读引用 H6 `best.pt`；冒烟 checkpoint 在 `runs/`。记录 `experiment_logs/2026-12-18_obs_selection_h6_C0+_补充审计报告.md`、预注册 `2026-12-18_obs_selection_h6_PhaseC1_预注册协议.md` |

## Dataset V2 C+（2026-12-20）

| 目录 | 内容 | 备注 |
|---|---|---|
| `outputs/dataset_v2_cplus/`（**指向 HDD 的符号链接**：`/home/user/hdd/jialiang/offgrid-da/data/dataset_v2_cplus/`，`.storage_device` 设备标记，`ensure_run_root` 校验 realpath 与 st_dev） | `<run_id>/`（本轮 `20261220`）：`split_calendar.{json,csv,sha256}`（26,300 周期签名日历）、`forecast_batch_denominators.json`、`audit/{split_manifest.{json,csv}, availability{,_by_year}.csv, missing.csv, lineage.{json,csv}, availability_summary.json, remote_evidence.json}`、`pilot/{replay_2019,y2008,y2012,y2017}/{inputs,out,comparison.json}` + `stage_profile.json` + `determinism.json` + `pilot_summary.json` + `pilot_ledger.jsonl`、`cost/{cost.json,cost_by_batch.csv}`、`d4/{readiness,batches,tests_summary,run_manifest,acceptance_checks}.json`、`logs/` | 由 `scripts/dataset_v2_cplus.py <d0|split|audit|pilot-*|cost|readiness|run-tests|run-manifest|export-tables>` 生成；AIFS 链步骤在 `venv-aifs-v1.1` 运行 `scripts/dataset_v2_cplus_{stage_profile,determinism}.py`；代码 `src/offgrid_da/dataset_v2/`。小表副本 `docs/experiment_logs/dataset_v2_cplus_tables/`。**依赖**：只读引用 AIFS ckpt（sha `6acedcd2…`）、`experiments/aifs-background/data/aifs_inputs`（符号链接暂存，未修改）、V1 inventory / availability、`static_1p5.npz`；自身不含权重。记录 `experiment_logs/2026-12-20_dataset_v2_cplus_数据可用性与扩充成本审计报告.md`，计划 `docs/DATASET_V2_CPLUS_PLAN.md` |

## Dataset V2 方案 E（2026-12-21）

| 目录 | 内容 | 备注 |
|---|---|---|
| `outputs/dataset_v2_plan_e/`（**指向 HDD 的符号链接**：`/home/user/hdd/jialiang/offgrid-da/data/dataset_v2_plan_e/`，`.storage_device` 设备标记） | `<run_id>/`（本轮 `20261221`）：`d0_protocol_registration.json`、`d41/{coverage_classes_*,gap_categories.csv,v1_reconciliation_r5.json,resource_plan_r6.json}`、`calibration/{calibration.json,thresholds.json,thresholds_locked_v1.json,<sample_id>/{A0,A1,B0,R0}.npz,*_record.json,*.csv}`、`ledger/{events.jsonl,budget.json}`、`logs/`；冻结后：`frames/`（暂存帧，按月轮换）、`months/<Y-M>/{raw,backgrounds,manifest.json,PUBLISHED}`、`era5/`、`stats/`、`freeze/`、`prep2023/`、`quarantine/` | 由 `scripts/dataset_v2_plan_e.py <d0|d41|calibrate|d50|download-loop|process-loop|status|stats|freeze|prep2023|seal2023|ratify-thresholds|export-tables>` 生成；AIFS 前向在 `venv-aifs-v1.1` 运行 `scripts/dataset_v2_plan_e_forward.py`；看门狗 `scripts/dataset_v2_plan_e_watchdog.sh`（systemd --user）。代码 `src/offgrid_da/dataset_v2/plan_e/`。小表副本 `docs/experiment_logs/dataset_v2_plan_e_tables/`。**依赖**：只读引用 AIFS ckpt（sha `6acedcd2…`）、`experiments/aifs-background/{run_aifs_background,prepare_aifs_inputs}.py`（未修改）、`aifs_inputs`（2019 校准帧、2022-12-31 边界帧、2017-12-31 12Z 帧）、`bg_aifs_train_2019`（参考）、`arches/era5_240/full`（2017–2023）、C+ 签名日历与 `remote_evidence.json`、V1.0.1 代码（隔离子进程复用，源码未改）；自身不含权重。记录 `experiment_logs/2026-12-21_dataset_v2_cplus_方案E数据构建与冻结报告.md`，使用说明 `docs/DATASET_V2.md` |

## Research V2 R2（2026-12-27）

| 目录 | 内容 | 备注 |
|---|---|---|
| `outputs/research_v2_r2_forecast_value/`（**指向 HDD 的符号链接**：`/home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_forecast_value/`） | `<run_id>/`（本轮 `20261227T075200Z`）：`prereg/{protocol,input_lock,table48,preregistration,candidates,aifs_lock}.json|csv`、`diag/{da,aifs,score,diagnostic_summary,resource_bench,probe_response,selfcheck,ready}.json`、`formal/{da/s{42,43},aifs/cycle_*,score/records.jsonl+score_summary.json,analysis/decision.json+MANIFEST.json+小表+图,run_manifest.json,forecast_complete.json,pruned_delta_files.json}`、`ledger/events.jsonl`、`logs/`、`formal_attempt1_aborted_seamcheck/`（失败尝试小记录；大字段已删） | 由 `scripts/research_v2_r2_prereg.py`、`scripts/research_v2_r2_{da,aifs,score,selfcheck,analyze,run}.py` 生成；库 `src/offgrid_da/research_v2/r2/`；小表副本 `docs/experiment_logs/research_v2_r2_forecast_value_tables/{prereg,r2_1,r2_3}/`。**依赖（只读）**：冻结 R1b-fix 候选 `candidate_manifest.json`（s42/s43 A0/META/REAL）、AIFS checkpoint sha `6acedcd2…`、AIFS 2021 输入帧、V1.0.1 观测视图、ERA5 2021 分片、冻结静态/十年统计；自身不含权重/气象原件。记录 `experiment_logs/2026-12-27_research_v2_r2_forecast_value_48周期预报价值报告.md` / `_运行记录.md` |

## Research V2 R2-ext（2026-12-28）

| 目录 | 内容 | 备注 |
|---|---|---|
| `outputs/research_v2_r2_ext/`（**指向 HDD 的符号链接**：`/home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_ext/`） | `<run_id>/`（本轮 `20261227T145320Z`）：`prereg/{protocol,input_lock,targets_624,table48,r2_anchor_refs,target_coverage,data_flow_trace,preregistration,amendments}/`、`diag/{da,aifs/cycle_*,score,trajectory/restart/anchor,diagnostic_summary,resource_bench,selfcheck}/`、`formal/{da,aifs/cycle_*,score/records.jsonl+lead0_records.jsonl+mechanism.csv+fidelity.csv,analysis/decision.json+MANIFEST.json+小表+图,run_manifest.json,forecast_complete.json,selfcheck.json,cycles/}`、`formal_attempt1_anchorfail/`（q_100 锚点失败；大数组剔除，保留问题周期场+小记录/hash）、`ledger/events.jsonl`、`logs/` | 由 `scripts/research_v2_r2_ext_{prereg,da,aifs,score,selfcheck,run,analyze}.py` 生成；库 `src/offgrid_da/research_v2/r2_ext/`；小表副本 `docs/experiment_logs/research_v2_r2_ext_tables/{prereg,diag,formal,attempt1_anchorfail}/`。**依赖（只读）**：R2 冻结候选/AIFS ckpt `6acedcd2…`/2021 AIFS 帧/V1.0.1 观测视图/ERA5 2021 分片/静态与十年统计/旧 R2+S43 记录；自身不含权重/气象原件。记录 `experiment_logs/2026-12-28_research_v2_r2_ext_0-72h衰减探针报告.md` / `2026-12-28_research_v2_r2_ext_运行记录.md` |

## Research V2 R2.5（2026-12-30）

| 目录 | 内容 | 备注 |
|---|---|---|
| `outputs/research_v2_r2_5/`（**指向 HDD 的符号链接**：`/home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_5/`） | `<run_id>/`（本轮 `20261229T160106Z`）：`prereg/{protocol,input_lock,targets_240,table48,actions_table,channel_groups,folds,target_coverage,permission_checks,preregistration,data_flow_trace,decision_thresholds,diag_repeat_noise_by_action_lead,r2_anchor_refs,r2ext_da_refs}`、`diag/{da,aifs/cycle_*,score,trajectory/restart/anchor,diagnostic_summary,resource_bench,selfcheck,gpu_evidence,ready}`、`formal/{da/s{42,43},aifs/cycle_*,score/records.jsonl+lead0_records.jsonl+fidelity.csv,analysis/decision.json+MANIFEST.json+小表+图,run_manifest.json,final_state.json,selfcheck.json,cycles/}`、`ledger/events.jsonl`、`logs/` | 由 `scripts/research_v2_r2_5_{prereg,da,aifs,score,thresholds,selfcheck,run,analyze}.py` 生成；库 `src/offgrid_da/research_v2/r2_5/`；小表副本 `docs/experiment_logs/research_v2_r2_5_tables/{A_erratum_20261229,prereg,diag,formal}/`（MANIFEST `9dcdf185…`）。**依赖（只读）**：冻结 R2/R2-ext 候选与 A0/META/REAL 权重、AIFS ckpt `6acedcd2…`、2021 AIFS 帧、V1.0.1 观测视图、ERA5 2021 分片、冻结静态/十年统计、旧 R2/R2-ext formal 记录（仅经诊断验证后复用旧 7 臂）；自身不含权重/气象原件。记录 `experiment_logs/2026-12-30_research_v2_r2_5_运行记录.md` / `2026-12-30_research_v2_r2_5_增量动作决策报告.md`；A 复核 `experiment_logs/2026-12-30_research_v2_r2_ext_SSE勘误服务器复核记录.md` |

## Research V2 R3.0（2027-01-02）

| 目录 | 内容 | 备注 |
|---|---|---|
| `outputs/research_v2_r3_0/`（**指向 HDD 的符号链接**：`/home/user/hdd/jialiang/offgrid-da/data/research_v2_r3_0/`） | `<run_id>/`（本轮 `20270102T050931Z`；失败尝试 `20270102T045051Z`/`045733Z`/`050430Z` 仅含 marker 与部分阶段产物）：`prereg/{protocol,input_lock,permission_checks,folds,actions_table,preregistration}`、`features/{features.npz,features_checks.json,features_TD.csv,features_D.csv,manifest.json}`、`labels/{labels.npz,label_verification.json,reconciliation.json,per_cycle_labels_plus6.csv,manifest.json}`、`models/{models.json,manifest.json}`、`predictions/{predictions.npz,oof_decisions.csv,manifest.json}`、`score/{gains_by_lead,bootstrap_gains_by_lead,capture_by_lead,bootstrap_capture_by_lead,loco_refits,metrics_by_lead_strategy,metric_comparisons_by_lead,risk_vs_E6,inherited_risk_E6_vs_NC,protections_by_strategy.csv/json,new_protection_flags_vs_E6,switch_diagnostics,action_frequency,monthly_contribution}.csv,decision.json,manifest.json`、`ledger/events.jsonl`、`state.json` | 由 `scripts/research_v2_r3_0.py {prereg,features,labels,reconcile,fit,predict,score,run}` 生成（每阶段经 `require_pass_record`，stage manifest SHA 链）；库 `src/offgrid_da/research_v2/r3_0/`；小表副本 `docs/experiment_logs/research_v2_r3_0_tables/`（MANIFEST `4f5e1edd…`）；门禁 / 运行日志 `outputs/research_v2_r3_0_logs/`。**依赖（只读）**：R2.5 run `20261229T160106Z` 的 `formal/da/s{42,43}/candidates_*.npz`（96 候选增量）与 `formal/score/records.jsonl`、`fidelity.csv`（新旧）、prereg protocol/lock/thresholds；冻结十年统计 / 静态掩码；R2.5 已发布小表 8 张（折 / 对账 / 风险参考）。自身不含权重 / 气象原件。记录 `experiment_logs/2027-01-02_research_v2_r3_0_运行记录.md` / `2027-01-02_research_v2_r3_0_起报前增量价值可预测性报告.md` |
