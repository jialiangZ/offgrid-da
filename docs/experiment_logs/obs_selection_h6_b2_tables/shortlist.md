# obs_selection_h6 ｜ B2 补充筛选（B2.1–B2.4）：十一类候选综合评估、推荐名单与预算

生成 2026-12-17T03:53:16；代码 `git_head` e2ef36b930013c178703dd1c35ba0d2c6c577199（dirty=True）；计划 `e2ef36b`；B2 新增下载 2.676 GiB / 4 GiB（343 个对象，其中 14 个复用首轮硬链接，0 新字节）；累计（首轮 + B2）4.671 GiB。首轮 A–B 产物与账本只读，原文见 `docs/experiment_logs/2026-12-16_obs_selection_h6_PhaseAB_审计与筛选报告.md`。

所有数字由 `scripts/obs_selection_h6_b2.py` 从 `outputs/obs_selection_h6/b2/*.{csv,json}` 生成；无手工录入。

## B2.1 冻结样本与预算

- 2020 验证：36 个日期（每月 5/15/25 日，UTC 小时 = 6×[(月序号+日序号) mod 4]），每相位 9 个、每季 9 个；拟合：2018–2019 同设计 (月序号+日序号) mod 3 == 0 的 24 个周期（飞机）；工程核验：2021-01-15 四相位；2022 不参与筛选；2023 封存。首轮 15 日 00Z 日期中仅 2020-04-15/08-15/12-15 在表内，其余按计划单列复现（首轮 `proxy_S.csv`）。

- 账本：`b2/download_ledger.json` 逐对象记来源、Last-Modified 版本、字节、sha256、秒、复用与失败重试；B2 使用 2740.5 MiB / 4,096 MiB；分源：NNJA-AI_v1 2 MiB, NNJA-AI_v2 51 MiB, S1_sfcshp 235 MiB, S2_adpsfc 871 MiB, S4_aircar 1085 MiB, S4_aircft 489 MiB, S5_ascatw 7 MiB。

## B2.3.1–B2.3.2 飞机资料 QC（逐周期；验证 36 日中位）

| 指标 | ACARS (aircar) | AMDAR (aircft) |
|---|---:|---:|
| 窗口内报告 | 32576 | 10548 |
| 严格组（接收 ≤ t+30） | 32566 | 10434 |
| 去重后 | 32566 | 10236 |
| 高度来源可用（最终） | 32566 | 6404 |
| 仅 HMSL/HEIT（参考不明）剔除 | 0 | 3476 |
| 独立平台 | 932 | 454 |
| 巡航（<700 hPa）占比 | 68% | 61% |
| 订正版（BBB） | 0 | 424 |
| RSRD 受限标记 | 32566 | 4104 |
| 跨流重复对（阈值 60 s/1 km/5 hPa/0.5 m/s/10°/0.5 K） | 40（ACARS 与 AMDAR 之间） | |

- 描述符/单位核验：{'S4_aircar': {'ialt_std_atm': 55300}, 'S4_aircft': {'flvlst_std_atm': 6236, 'flvl_std_atm': 1338, 'psal_std_atm': 414}}；first-round 'u_ms/v_ms' were NCEP local 011031 DGOT (degree of turbulence) / 011032 (turbulence height) — not wind components; B2 derives wind only from WDIR/WSPD；风 = WDIR/WSPD → u=−s·sin(dir)、v=−s·cos(dir)；T 以 K 为单位并限 [180, 340]；PRLC 直接气压优先，FLVL/FLVLST/PSAL/IALT 为气压高度（标准大气折算并标记），HMSL/HEIT 参考不明剔除。

- 跨流判重阈值敏感性（对数中位）：×0.5: 18; ×2.0: 134。冲突处理：保留最早接收者（平局 ACARS），升降段不同高度永不合并。

## B2.3.3–B2.3.4 四臂代理（base / meta / wind / full；同容量；同一合并样本；2020 36 个独立日期；按日期池化 SSE；日期配对 bootstrap 5,000 次）

代理只用 H6 可见特征（背景 + 时间/地点 + 最近 METAR）与飞机报告的元数据/数值，未复现完整时序模型；改善 = 1 − RMSE(臂)/RMSE(参照)，正 = 改善。wind 臂关闭 T 及其新息；full 臂再加 T。

| proxy | target | n_fit | n_val | n_val_dates | base_rmse_val | meta_rmse_val | wind_rmse_val | full_rmse_val | wind_gain_vs_base_pct | wind_gain_vs_meta_pct | full_gain_vs_base_pct | full_gain_vs_meta_pct | wind_dates_improved_vs_base | wind_dates_improved_vs_meta | full_dates_improved_vs_meta | wind_gain_vs_meta_pct_ci95 | full_gain_vs_meta_pct_ci95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| obs_point | y_u | 2164699 | 1708972 | 36 | 0.7433 | 0.7428 | 0.7323 | 0.7324 | 1.484 | 1.418 | 1.472 | 1.406 | 29 | 25 | 27 | [0.93, 1.92] | [0.912, 1.908] |
| obs_point | y_v | 2164699 | 1708972 | 36 | 0.771 | 0.7709 | 0.7582 | 0.7579 | 1.655 | 1.647 | 1.699 | 1.691 | 27 | 27 | 27 | [1.087, 2.125] | [1.128, 2.207] |
| obs_point | y_T | 2164699 | 1708972 | 36 | 0.2632 | 0.2631 | 0.2633 | 0.2614 | -0.07042 | -0.1073 | 0.6587 | 0.6222 | 20 | 19 | 26 | [-0.262, 0.026] | [0.321, 0.898] |
| grid250 | y_u250 | 696960 | 1045440 | 36 | 1.613 | 1.612 | 1.614 | 1.617 | -0.08361 | -0.1357 | -0.2712 | -0.3234 | 21 | 24 | 22 | [-1.495, 1.453] | [-1.702, 1.26] |
| grid250 | y_v250 | 696960 | 1045440 | 36 | 1.371 | 1.372 | 1.381 | 1.375 | -0.694 | -0.6247 | -0.2802 | -0.2112 | 12 | 13 | 18 | [-1.336, 0.141] | [-0.975, 0.547] |
| grid250_covered | y_u250 | 112990 | 96847 | 36 | 1.052 | 1.051 | 1.04 | 1.038 | 1.154 | 1.008 | 1.395 | 1.25 | 23 | 23 | 24 | [0.489, 1.481] | [0.753, 1.698] |
| grid250_covered | y_v250 | 112990 | 96847 | 36 | 1.063 | 1.063 | 1.052 | 1.051 | 1.006 | 1.017 | 1.107 | 1.119 | 25 | 25 | 25 | [0.433, 1.6] | [0.512, 1.718] |

- y_u wind 臂 相对 meta：按季 {'DJF': 0.847, 'JJA': 2.109, 'MAM': 1.488, 'SON': 1.755}；按 UTC {'0': 1.94, '6': 0.165, '12': 2.456, '18': 0.024}；按来源 {'aircar': 1.444, 'aircft': 1.296}；改善日期（相对 meta）25/36。
- y_v wind 臂 相对 meta：按季 {'DJF': 1.316, 'JJA': 2.245, 'MAM': 1.816, 'SON': 1.527}；按 UTC {'0': 2.359, '6': -0.01, '12': 2.008, '18': 0.769}；按来源 {'aircar': 1.74, 'aircft': 1.188}；改善日期（相对 meta）27/36。
- y_T wind 臂 相对 meta：按季 {'DJF': -0.053, 'JJA': -0.364, 'MAM': 0.048, 'SON': -0.19}；按 UTC {'0': -0.153, '6': -0.121, '12': 0.129, '18': -0.209}；按来源 {'aircar': -0.098, 'aircft': -0.155}；改善日期（相对 meta）19/36。

- **固定 250 hPa 网格风矢量代理**（200–300 hPa 带内、150 km 内飞机聚合特征；目标 = 格点上 ERA5 − AIFS 的 u/v@250）：有覆盖格点（≥1 报告）上 wind 相对 meta 的改善 u +1.008% / v +1.017%；全球全部格点 u -0.136% / v -0.625%。只有前者可称为'有覆盖区域的 250 hPa 风矢量信息'，巡航混合高度的观测点残差不是 250 hPa 技巧。

### 单流独立代理（同设计、同臂；判断合并是否有增量）

| proxy | target | n_fit | n_val | base_rmse_val | meta_rmse_val | wind_rmse_val | wind_gain_vs_base_pct | wind_gain_vs_meta_pct | wind_dates_improved_vs_meta | wind_gain_vs_meta_pct_ci95 |
|---|---|---|---|---|---|---|---|---|---|---|
| obs_point_single_S4_aircar | y_u | 1680395 | 1409445 | 0.7439 | 0.7431 | 0.7331 | 1.452 | 1.34 | 28 | [0.883, 1.859] |
| obs_point_single_S4_aircar | y_v | 1680395 | 1409445 | 0.7746 | 0.7749 | 0.7624 | 1.577 | 1.613 | 27 | [1.113, 2.182] |
| obs_point_single_S4_aircft | y_u | 489674 | 302236 | 0.7443 | 0.7435 | 0.734 | 1.383 | 1.275 | 22 | [0.683, 1.738] |
| obs_point_single_S4_aircft | y_v | 489674 | 302236 | 0.7539 | 0.7537 | 0.745 | 1.191 | 1.16 | 22 | [0.41, 1.852] |

单流独立代理：ACARS 单独 u +1.34% / v +1.61%（28/27 of 36 日，四季同向）；AMDAR 单独 u +1.28% / v +1.16%（22/22 of 36 日，四季同向）。合并相对 ACARS 单独的增量 u +0.08% / v +0.03%（在 bootstrap 区间宽度内，**无显著增量**）→ 按计划「合并收益无增量则不合并」：默认 **ACARS 单流**（证据最强的单流；77 GiB），AMDAR 单流为低成本备选（29 GiB，证据较弱但门槛亦满足）；合并仅在 Phase C 预算允许时作为可选臂。

## B2.3.5 抽稀与分桶（验证 36 日每 3 日 + 2021-01-15 00Z；中位）

| mode | n | retention | n_platforms | neighbours_1000km_p50_all_cells | neighbours_1000km_p95 | frac_cells_truncated_cap12 | frac_cells_any | area_100km | area_300km | new_area_300km_vs_H6 | thin_cpu_seconds | compact_64B_GiB_5y |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cell_1deg | 2.225e+04 | 0.4612 | 1598 | 0 | 318 | 0.2784 | 0.394 | 0.08871 | 0.2186 | 0.09163 | 0.019 | 9.69 |
| full | 4.475e+04 | 0.9736 | 1633 | 0 | 642 | 0.2948 | 0.394 | 0.08958 | 0.219 | 0.09243 | 0.001 | 19.48 |
| track_10min | 2.255e+04 | 0.468 | 1633 | 0 | 298 | 0.2617 | 0.3934 | 0.08696 | 0.2176 | 0.09201 | 0.022 | 9.82 |

### 合并支路冒烟（2021-01-15 00Z，Tiny，未训练）

token 55993（ACARS 55300 + AMDAR 1732，跨流重复 20）；检查：`{"init_analysis_equals_background_H6_only": true, "init_analysis_equals_background_with_branch": true, "grad_value_dims_at_init_blocked_by_zero_head": true, "empty_source_increment_exactly_zero": true, "h6_query_tensor_identical_with_branch": true, "h6_base_calls_recorded": 0, "branch_changes_analysis": true, "active_grid_fraction": 1.0, "meta_output_identical_regardless_of_perturbed_measurements": true, "meta_vs_real_outputs_differ": true, "grad_abs_sum_value_dims": 3.476647592037807e-08, "grad_abs_sum_meta_dims": 1.6205765973609232e-07, "grad_nonzero_value_dims": true, "forward_reproducible_bitwise": true}`；单步 H6 335.4 ms → 合并支路 413.1 ms；显存 15370 → 16579 MiB。

## B2.2 S1 浮标与船舶（NNJA sfcshp；2020 36 日中位）

- 定位报告 17026/周期（另 0 条 NCEP 内部小时浮标公报无位置，需站表 → 排除）；窗口内 9443；严格组 7464；延迟 p50 32 / p95 58 min（t+30 min 截止损失约 21%）。
  - NDBC 固定浮标：严格组 2247 报 / 273 平台；风 704、T 842、气压 928、SST 880；300 km 面积 1.72%，相对 H6 新增 0.03%，与 ASCAT 100 km 内 NA（2020 无同周期 ASCAT 解码）。
  - 美国海洋固定站（SXUS）：严格组 2466 报 / 174 平台；风 2271、T 2132、气压 2016、SST 681；300 km 面积 1.82%，相对 H6 新增 0.04%，与 ASCAT 100 km 内 NA（2020 无同周期 ASCAT 解码）。
  - 漂流浮标：严格组 2762 报 / 444 平台；风 1913、T 1726、气压 1896、SST 1812；300 km 面积 6.43%，相对 H6 新增 3.57%，与 ASCAT 100 km 内 NA（2020 无同周期 ASCAT 解码）。
  - 移动船舶（有呼号）：严格组 0 报 / 0 平台；风 0、T 0、气压 0、SST 0；300 km 面积 0.06%，相对 H6 新增 0.05%，与 ASCAT 100 km 内 NA（2020 无同周期 ASCAT 解码）。
  - 屏蔽平台 (MASKSTID)：严格组 4 报 / 1 平台；风 4、T 4、气压 4、SST 3；300 km 面积 0.17%，相对 H6 新增 0.05%，与 ASCAT 100 km 内 NA（2020 无同周期 ASCAT 解码）。
- 合计：300 km 面积 7.3%，相对 H6 新增 3.66%；与 H6 站 100 km 内 80%；与 ASCAT 100 km 内 nan%。风仪器类型 TIWM（011002）：漂流浮标以 8/12（风速计）为主；真实风/相对风无标志位，船舶风的平台运动订正由报告方完成，文件不提供；传感器高度 HSAWS 仅出现在无位置的 IOB 公报中；海陆掩码未单独套用（以与 H6/ASCAT 的距离代之）。

## B2.2 S2 SYNOP（NNJA adpsfc；2020 36 日中位）

- 定位报告 75538/周期，其中 METAR 副本（ICAO，与 WB2 同源）严格组 26030；SYNOP（WMO 号 + 位置，严格组）18581，其中**新增物理站** 17892 报 / 7608 站，**同站补报（H6 别名）** 678（其中留出站孪生 122，须从输入隔离）；延迟 p50 17 / p95 65 min。
- 新增站 T2M 17326 报；覆盖 100/300 km 面积 16.6% / 37.5%，相对 H6 新增 9.8% / 12.5%；别名站 100% 在 H6 站 50 km 内（无空间新增）。单位：T K、PRES/PMSL Pa、风 m/s、站高 m（`surface_fields.json`）。另 30927 条无位置行（IS… 公报）需站表 → 排除。

### S1/S2 代理（2018–2019 拟合、2020 36 日验证；real_wind 开放 u/v，real_full 再开放 T/MSLP）

| source | target | n_fit | n_val | n_val_dates | base_rmse_val | meta_rmse_val | real_wind_rmse_val | real_full_rmse_val | real_full_gain_vs_base_pct | real_full_gain_vs_meta_pct | real_wind_gain_vs_meta_pct | real_full_dates_improved_vs_meta | real_full_gain_vs_meta_pct_ci95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1_all | y_u10 | 113007 | 168805 | 36 | 0.3515 | 0.3508 | 0.3496 | 0.3502 | 0.3802 | 0.1716 | 0.3375 | 19 | [-0.273, 0.594] |
| S1_all | y_v10 | 113007 | 168805 | 36 | 0.3594 | 0.3596 | 0.357 | 0.3566 | 0.7888 | 0.8387 | 0.7154 | 24 | [0.086, 1.541] |
| S1_all | y_T2M | 113007 | 168805 | 36 | 0.3414 | 0.3383 | 0.338 | 0.3355 | 1.705 | 0.8289 | 0.1103 | 20 | [-0.274, 1.974] |
| S1_ndbc_fixed_buoy | y_u10 | 18929 | 26392 | 36 | 0.3565 | 0.3574 | 0.3526 | 0.3555 | 0.3006 | 0.543 | 1.337 | 18 | [-0.505, 1.515] |
| S1_ndbc_fixed_buoy | y_v10 | 18929 | 26392 | 36 | 0.3347 | 0.3348 | 0.332 | 0.3348 | -0.05169 | -0.01426 | 0.8275 | 17 | [-0.592, 0.571] |
| S1_ndbc_fixed_buoy | y_T2M | 18929 | 26392 | 36 | 0.3497 | 0.3497 | 0.352 | 0.3521 | -0.6973 | -0.6973 | -0.6621 | 15 | [-1.985, 0.603] |
| S1_drifting_buoy | y_u10 | 42951 | 64413 | 36 | 0.359 | 0.3592 | 0.3562 | 0.3567 | 0.6242 | 0.6972 | 0.8265 | 20 | [-0.126, 1.498] |
| S1_drifting_buoy | y_v10 | 42951 | 64413 | 36 | 0.3821 | 0.3833 | 0.3798 | 0.3798 | 0.6158 | 0.9292 | 0.9248 | 22 | [-0.01, 1.841] |
| S1_drifting_buoy | y_T2M | 42951 | 64413 | 36 | 0.2528 | 0.2524 | 0.2539 | 0.2488 | 1.609 | 1.439 | -0.5953 | 28 | [0.603, 2.307] |
| S1_us_marine_fixed_station | y_u10 | 51012 | 77887 | 36 | 0.3433 | 0.3458 | 0.3451 | 0.3454 | -0.596 | 0.1391 | 0.2219 | 22 | [-0.756, 0.995] |
| S1_us_marine_fixed_station | y_v10 | 51012 | 77887 | 36 | 0.3586 | 0.3571 | 0.3564 | 0.3569 | 0.4597 | 0.03168 | 0.1966 | 20 | [-0.865, 0.877] |
| S1_us_marine_fixed_station | y_T2M | 51012 | 77887 | 36 | 0.3894 | 0.39 | 0.3915 | 0.3903 | -0.2459 | -0.08786 | -0.3885 | 21 | [-2.373, 1.809] |
| S2_new_stations | y_T2M | 409385 | 554187 | 36 | 0.4734 | 0.4724 | 0.4724 | 0.4667 | 1.425 | 1.216 | 0 | 32 | [0.86, 1.601] |
| S2_new_stations | y_MSLP | 409385 | 554187 | 36 | 25.18 | 25.16 | 25.16 | 25.08 | 0.3987 | 0.3171 | 0 | 23 | [-0.155, 0.754] |
| S2_all_incl_alias | y_T2M | 425968 | 575004 | 36 | 0.4725 | 0.4723 | 0.4723 | 0.4661 | 1.369 | 1.316 | 0 | 34 | [0.901, 1.806] |
| S2_all_incl_alias | y_MSLP | 425968 | 575004 | 36 | 25.49 | 25.26 | 25.26 | 25.12 | 1.478 | 0.5585 | 0 | 22 | [0.191, 0.902] |

## B2.2 S5 ASCAT 到报时间核查

- ascatw 原始 BUFR 无接收字段；同周期文件内其他类型接收时刻：ACARS p50 -0.2 h（相对周期）、AMDAR 0.13 h、AMV 0.77 h，最大到 t+5.75 h，观测跨 (t−3h, t+3h]，与 GDAS dump（earth2studio 记载约 t+6 h 发布；GFS 早期 dump 约 t+3 h）一致 → 文件名/上传时刻不是可用时间上界。NNJA-AI v2 ASCATW parquet 仅自 2025-07-10 起且只有 DHR 无 RCT。结论：保持 t+30 min 截止，严格组不可证明，仍列回顾组；最早可用于下一周期（12 h 窗口）。

## B2.2 S6 AMV 低成本 Parquet 核查与稀疏化

- NNJA-AI：v2 `amv/satwnd/NC0050xx` 与 `conv/prepbufr/*` 首个 OBS_DATE=2025-07-10（近实时流，**无 2018–2022**）；v1 仅有 adpsfc/adpupa 的日 parquet（1.6–5 MB/日）。2018–2022 的 AMV 只有原始 BUFR（238 MiB/周期，71.0 B/矢量，pybufrkit 852 CPU·s/周期；解码 parquet 10.18 B/行）。

| cell_km | n_strict | n_thinned | retention | area_100km_full | area_100km_thinned | area_100km_lost_frac_of_full | new_area_300km_vs_H6_thinned | compact_64B_GiB_5y_thinned |
|---|---|---|---|---|---|---|---|---|
| 25 | 313739 | 220721 | 0.7035 | 0.5828 | 0.5828 | 9.04e-05 | 0.423 | 96.09 |
| 50 | 313739 | 189062 | 0.6026 | 0.5828 | 0.5826 | 0.0002875 | 0.423 | 82.31 |
| 100 | 313739 | 125767 | 0.4009 | 0.5828 | 0.5815 | 0.002216 | 0.4229 | 54.75 |

- 稀疏化（cos-lat 网格 × 25 hPa 层，按 PCCF 优先）后 100 km 覆盖几乎无损（100 km 格 −0.2%），紧凑缓存 159 → 55 GiB，但**原始下载与解码 CPU 不变**（稀疏只能在解码后进行）→ 成本阻塞未解除。

## B2.2 S3/S3q 逐层时间复核

- adpupa：逐部分接收时刻 True（100% 部分有），逐层实测时间 False；IGRA ETIME <0.1 % (2026-12-13 audit)；present in the operational prepbufr format (acft_profiles sample carries HRDR per level) but the NNJA prepbufr subset has no RAOB reports (first-round §5.5) → not available for S3/S3q from NNJA。结论：Only per-part receipt is provable; whether an individual level was observed before t cannot be shown from NNJA adpupa. S3/S3q keep the whole-profile receipt bound (strict group = TEMP parts received ≤ t+30 min) and the retrospective group; no change to the first-round conclusion.

## B2.4 五年增量存储与计算（合并首轮预算；`cost.csv`）

| stream | candidate | raw_5y_GiB | decoded_parquet_5y_GiB | cpu_decode_h_5y | compact_cache_64B_GiB | compact_cache_76B_GiB | download_h | source |
|---|---|---|---|---|---|---|---|---|
| S3q_adpupa | S3q | 6.08 | 1.59 | 3.9 | 0 | 0 | 1.5 | round-1 inventory/budget |
| S4_aircar | S4 | 76.9 | 9.6 | 37.1 | 16.8 | 19.9 | 19.1 | round-1 inventory/budget |
| S4_aircft | S4 | 28.9 | 3.18 | 10 | 4.14 | 4.91 | 7.2 | round-1 inventory/budget |
| S4_acftprof | S4 | 89.8 | 24.2 | 70 |  |  | 22.3 | round-1 inventory/budget |
| S5_ascatw | S5 | 47.8 | 23.2 | 44.4 | 57.3 | 68.1 | 11.9 | round-1 inventory/budget |
| S5_ascatt | S5 | 223 | 12.8 | 475 |  |  | 55.6 | round-1 inventory/budget |
| S6_satwnd | S6 | 1.75e+03 | 198 | 1.71e+03 | 159 | 189 | 435 | round-1 inventory/budget |
| S6_merged | S6 | 191 |  |  |  |  | 47.6 | round-1 inventory/budget |
| prepbufr | shared | 528 | 80.6 | 766 |  |  | 132 | round-1 inventory/budget |
| S1_sfcshp | S1 | 39.7 | 1.67 | 45.5 |  |  | 9.4 | B2 inventory (listing) + decode timing |
| S2_adpsfc | S2 | 107 | 11 | 191 |  |  | 25.3 | B2 inventory (listing) + decode timing |

## B2.4 十一类候选最终状态（首轮 + B2）

| 候选 | 主指标 | 可用性 / 时刻 | 2020 代理（相对 meta） | 五年成本 | 状态 | 理由 |
|---|---|---|---|---|---|---|
| V1 云底/云量 | 全球 T2M | **源中缺失**（WB2 43 列无云层） | NA | — | 剔除（源缺） | 需换源；B2 adpsfc SYNOP 副本含 TOCC/HBLCS 但属 S2 |
| V2 能见度 | 全球 T2M | 严格可用（本地） | 首轮 +0.30% T2M（相对 base） | 零下载 | 待定（弱） | 首轮结论不变 |
| V3 阵风 | 全球 10 m 风 | 严格可用（8–21% 站有值，天气触发） | 首轮 ≈0 | 零下载 | 剔除（无信息） | 首轮结论不变 |
| V4 实测站压 / QNH | 全球 MSLP | 站压**源中缺失**，仅 QNH | 首轮 MSLP +0.45%（风为负） | 零下载 | 剔除 | 首轮结论不变 |
| S1 浮标/船舶 | 海洋 10 m 风 | 严格可用（逐报接收，延迟 p50 32 min，t+30 损失明显）；移动船舶几乎不可定位 | uv10 real_full +0.17% / +0.84%（全类）；固定浮标 +0.54%；漂流浮标 +0.70% | sfcshp 39.7 GiB | **入围（S 类第 2）** | 时刻可验证、覆盖为 H6 未覆盖海洋（新增 3.7%）；平台运动/相对风无标志，船舶几乎全为屏蔽/固定站 |
| S2 SYNOP（新站） | 陆地 T2M | 严格可用（逐报接收，p50 17 min）；别名/留出站已识别 | 新站 T2M real_full +1.22%；MSLP +0.32% | adpsfc 107 GiB（含 METAR 副本） | **入围（S 类第 3，条件：仅新站）** | 新增物理站 17892/周期，相对 H6 新增面积 12.5%（300 km）；去重后同站补报无独立信息 |
| S3 探空 T/u/v | 全球 T500 | 严格可用但稀疏（逐部分接收；逐层时间不可证） | 首轮 NA（严格组 3–16 廓线/周期） | adpupa 6.1 GiB | 待定（时刻证据同首轮） | B2 复核：仅逐部分到报可证，HRDR 仅存在于业务 prepbufr，NNJA 子集无探空 |
| S3q 探空湿度 | 全球 q@700 | 同 S3 | 首轮回顾组 +6.3% | 新增 0 | 条件入围（随 S3） | 首轮结论不变；时刻证据不足→仅回顾 |
| **S4 Aircraft** | 全球 250 hPa 风矢量 | **严格可用**：逐报接收；RSRD 48 h 已过期；QC 去重 + 高度核验通过（AMDAR HMSL/HEIT 参考不明剔除）；跨流重复 40/周期（验证日中位） | 观测点 wind vs meta：u +1.42% / v +1.65%（25/27 of 36 日同向，≥3 季：是）；250 hPa 网格（有覆盖）u +1.01% / v +1.02%；按来源 {'aircar': 1.444, 'aircft': 1.296} | 原始 106 GiB；解码 47 CPU·h；缓存 21 GiB（抽稀后更小） | **推荐（通过 B2.4 门槛）** | 许可与时刻可核实、四季各有独立验证日期（36 日）；风矢量相对 meta 全年改善且 ≥3 季同向 |
| S5 ASCAT | 海洋 10 m 风 | **仅回顾**（无接收时刻；文件名非上界；NNJA-AI 无 2018–2022） | 首轮回顾 +5.3–6.6% | ascatw 48 GiB | 探索候选（12 h 窗口/回顾） | B2 核查未找到逐报接收时间或有文档支持的历史上界 |
| S6 AMV | 全球 250 hPa 风 | 严格可用（接收 + 最后影像） | NA | 原始 1.75 TiB；解码 1,715 CPU·h | 待定（成本阻塞） | NNJA-AI v2 无 2018–2022；稀疏化只减缓存不减下载/解码 |

### 正式训练建议（Phase C 预注册草案，未执行）

- **S4**：单流独立代理：ACARS 单独 u +1.34% / v +1.61%（28/27 of 36 日，四季同向）；AMDAR 单独 u +1.28% / v +1.16%（22/22 of 36 日，四季同向）。合并相对 ACARS 单独的增量 u +0.08% / v +0.03%（在 bootstrap 区间宽度内，**无显著增量**）→ 按计划「合并收益无增量则不合并」：默认 **ACARS 单流**（证据最强的单流；77 GiB），AMDAR 单流为低成本备选（29 GiB，证据较弱但门槛亦满足）；合并仅在 Phase C 预算允许时作为可选臂。 按计划「S4 入围后的专用设计」进入 Phase C：B0 = H6（复用 `runs/H6/seed{42,43}/best.pt`，输入哈希一致时），A-Meta / A-Wind / A-Full 各 s42/s43 共 6 次；Tiny 128×4、8 头、30 epoch、batch 1、AdamW 3e−4、200 步预热、余弦、da_09 冻结损失、2021 最低 82 通道 score 选模；主终点全球 250 hPa 风矢量 RMSE；D 检验 B0−Full、Meta−Full，探索 Meta−Wind、Wind−Full。单次 ≈13.9 h × (1 + 单步增量 23%) ≈ 17.1 h → 6 次 ≈ 103 GPU·h（不含 B0 重训）。
- 数据准备（获准后）：下载 aircar+aircft 2018–2022（106 GiB ≈ 26 h @1.2 MiB/s），按 B2 QC 规则解码为 parquet（≈47 CPU·h），跨流去重、高度规则（直接气压优先，标准大气折算标记，HMSL/HEIT 剔除）、航迹抽稀（track_10min 或 cell_1deg，见 `thinning.csv`）后建紧凑缓存；归一化只拟合 2018–2020；禁用 prepbufr *FC/*PC/*RC 与任何背景/订正字段。
- S1/S2：按各自主指标（海洋风矢量 / 陆地 T2M）在 Phase C 单独臂评估，不与 S4 按百分比横向排序；S2 只加入新物理站并隔离别名/留出站；S1 风定义（真实/相对、高度）需在预注册中声明不可验证项。
- 本轮到此停止：不启动 Phase C 重训、模型扩容、AIFS 预报或其他实验。

