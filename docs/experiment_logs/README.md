# 实验日志索引（按日期倒序）

**用途**：本仓库全部实验记录的**唯一按日期浏览入口**。每条给出：日期、实验 ID/主题、记录类型、状态、核心结果、日志或证据链接。
**职责划分**：本索引只做导航与一句话结论；动机/做法/结论的完整叙事在 [`../EXPERIMENT_REGISTRY.md`](../EXPERIMENT_REGISTRY.md)（按阶段），目录/命名/权重依赖在 [`../EXPERIMENTS.md`](../EXPERIMENTS.md)。三者不互相复制全文。
**规则**：目录、命名、最低字段的长期规定见根目录 [`AGENTS.md`](../../AGENTS.md)「实验日志与归档」。
**整理日期**：2026-12-02（本次只迁移/建立索引，未启动任何训练或推理）。

## 怎么读这张表

- **位置**：`迁入` = 日志/人工报告已移到本目录（文件名 `YYYY-MM-DD_<实验ID或主题>_<记录类型>.md`）；`原位` = 脚本固定生成的报告、冻结协议、接口文档、运行目录 README 等，留在原路径，由本索引直接链接（避免两份会漂移的副本）。
- **日期依据**：`E` = 文档正文明确写出的报告/记录日期；`D` = 由运行 manifest/逐次记录/outputs 目录时间/git 提交推定的实际运行日期（证据写在"核心结果/证据"列）。数据年份（2018/2021/2022/2023）另在"数据"列。
- **状态**：✅ 已完成评估 ｜ ✅* 已完成、结论被后续取代/修正 ｜ ⏳ 已启动 / 进行中（未完成） ｜ ⛔ 中止或被取代 ｜ 🔒 冻结协议/契约 ｜ 📝 整理/复核记录
- **2026-12-06 起**：ArchesWeather 线整线归档（见主表首行）。该线各行的状态词保持原样、不再更新；AIFS 线（da_12、step6–8）为唯一延续线。。
- **记录类型**：运行记录（训练/评估日志与指标）｜ 最终报告 ｜ 汇总报告 ｜ 原始日志 ｜ 复核/事故记录 ｜ 脚本报告（固定路径生成）。

## 主表（日期倒序）

| 日期 | 实验 ID / 主题 | 记录类型 | 状态 | 数据 | 核心结果（一句话） | 日志 / 证据 | 位置 |
|---|---|---|---|---|---|---|---|---|
| 2026-12-17 `E` | **obs_selection_h6 B2 补充筛选（B2.1–B2.4）：飞机资料专项复核（跨流去重、高度/单位核验、四臂代理、固定 250 hPa 网格代理、抽稀、合并支路冒烟）、S1 浮标/船舶与 S2 SYNOP 补查、S5 到报时间与 S6 NNJA-AI Parquet 核查、S3/S3q 逐层时间复核、十一类候选综合评估与推荐名单**（计划 `docs/OBSERVATION_SELECTION_PLAN.md` @ `e2ef36b`；B2 独立账本 4 GiB；首轮产物只读；Phase C 未启动） | 复核报告 | ✅ 已完成评估（**无训练、无 AIFS 起报**；B2 新增下载 2,740.5 MiB / 4 GiB，含首轮累计 4,783 MiB） | 冻结 2020 验证 36 日（每相位 9、每季 9）；拟合 2018–2019 同设计 24 周期；工程核验 2021-01-15；2022 不参与；2023 封存 | **S4 Aircraft 通过 B2.4 门槛**：QC（ACARS 32.6k / AMDAR 6.4k 可用报告每周期；AMDAR 约 1/3 仅 HMSL/HEIT 参考不明剔除；跨流重复 40 对/周期）；四臂代理（36 日配对 bootstrap）风矢量相对 meta u +1.42% [0.93, 1.92] / v +1.65% [1.09, 2.13]，四季全同向；单流独立代理 ACARS u +1.34% / v +1.61%、AMDAR u +1.28% / v +1.16%（均 4/4 季同向），合并相对 ACARS 无显著增量 → 默认 ACARS 单流、AMDAR 低成本备选；固定 250 hPa 网格有覆盖格点 u +1.01% / v +1.02%（全球全部格点 ≈0）；温度给定风后 +0.62%；抽稀保留 47%、覆盖 −3%、缓存 19.5 → 9.7 GiB；冒烟 10 项全过（空源 ≡ H6、邻居不变、元数据臂不敏感、梯度非零）。**S1**（NNJA sfcshp：NDBC 固定浮标、美国海洋固定站、漂流浮标；移动船舶几乎不存在）漂流浮标风代理 +0.7–0.9%；**S2**（adpsfc 新增物理站 17.9k 报 / 7.6k 站每周期，别名/留出站已识别）新站 T2M +1.22% [0.86, 1.60]（32/36 日）→ 第 2/3 顺位条件入围；**S5** 仍无接收时刻（文件名为事后汇总，非可用上界）→ 仅回顾；**S6** NNJA-AI v2 仅自 2025-07-10、无 2018–2022，稀疏化只减缓存（159 → 55 GiB）不减下载/解码 → 待定；**S3/S3q** 逐层时间不可证，同首轮。首轮解码误标更正：011031 DGOT 为颠簸度非风分量。测试 9 项新增 | [复核报告](2026-12-17_obs_selection_h6_B2_复核报告.md)；小表副本 `obs_selection_h6_b2_tables/`；`outputs/obs_selection_h6/b2/`；`scripts/obs_selection_h6_b2{,_download}.py`、`src/offgrid_da/obs_selection/b2*.py`、`tests/test_obs_selection_h6_b2.py` | 迁入 |
| 2026-12-16 `E` | **obs_selection_h6：H6 之后增加哪些观测——Phase A–B 首轮（S3q 探空湿度 / S4 Aircraft / S5 ASCAT / S6 AMV 资源审计与名单冻结；原七类候选保留，V1–V4 同站字段一并审计）**（计划 `docs/OBSERVATION_SELECTION_PLAN.md` @ `e888f20`；清单 + 真实小样本解码 + 预算 + 单步成本 + 残差代理；C–D 未启动） | 审计 + 筛选报告 | ✅ 已完成评估（A–B 首轮；**无训练、无 AIFS 起报**；新增下载 2,042.8 MiB / 2 GiB 账本硬约束） | NNJA 清单 2018–2022（9 条流）；样本 2021-01-15 四相位；代理集 2018-01→2020-06 每月 15 日；V 类 2018–2020 每月 15 日 | 五年原始：S3q 6.1 GiB（复用 S3，新增 0）、S4 ACARS 77 + AMDAR 29 GiB、S5 ascatw 48 GiB（`ascatt` 为土壤湿度产品，非风源）、**S6 satwnd 1.75 TiB**（`merged` 仅到 2019）、prepbufr 528 GiB（仅飞机+GOES 子集，含 GSI *FC）。可用性：飞机逐报接收时刻可验证（ACARS 延迟 p50 6 min），RSRD 48 h 限制早已过期→公开；ASCAT 原始 BUFR **无接收时刻**→仅回顾组（300 km 覆盖的 84–87% 为 H6 未覆盖海洋）；AMV 接收时刻 + TSIG 最后影像可验证（严格组 299k–426k 矢量/周期，300 km 新增面积 42%）。代理（2020，同容量树模型）：飞机风 +1.0–2.6%、ASCAT 海面风 +5.3–6.6%、探空 q@700 +6.3%（回顾组），全部月同向；V2/V3/V4 ≤0.45% → V 类空缺。**名单**：S4 Aircraft 入围（S 类第 1）；S3q 条件入围（随 S3）；S5 探索候选（12 h 窗口/回顾）；S6 待定（pybufrkit 解码 1,715 CPU·h/五年）。单步成本（Tiny，独立支路）：ACARS +22%、AMDAR +16%、ASCAT/AMV(20k 封顶) +14–18%。测试 13 项新增，全套 199 过 | [报告](2026-12-16_obs_selection_h6_PhaseAB_审计与筛选报告.md)；小表副本 `obs_selection_h6_tables/`；`outputs/obs_selection_h6/{inventory,proxy,decoded*,summary}/`；`scripts/obs_selection_h6.py`、`src/offgrid_da/obs_selection/`、`tests/test_obs_selection_h6.py` | 迁入 |
| 2026-12-13 `E` | **obs_time_pilot：多源观测（METAR 逐小时历史、探空）与时间窗口，Phase A–C**（计划 `docs/offgrid-da_Multisource_Temporal_Plan.md`；统一基线表、数据审计、L6/H6/探空模块、冒烟；D–E 未启动） | 审计 + 实现记录 | ✅ 已完成评估（A–C 验收；**无训练**，Step 8.5 保持暂停） | 评估 2021 全相位/2021-00Z/2022-00Z；审计 32 个 2021 试点周期；NNJA 清单 2018–2022 | 统一表：NC30 s42 在 2021-00Z 子集 T2M 0.347165 已优于 DA10 0.347864（G10 在 00Z 子集 0.0025 K ≈ 全相位 1.4 倍），DA30 = NA；§7.1b "组内归一化 MSE" 列为未加权均值聚合（与 loss 加权口径不同）。METAR：1–24 h 窗口均可支持，W=6 最新对 +9%（风 +10.5%），延迟 p50 7 min，t 截止敏感性丢 17–31%；线性代理显示历史对风有增量（v10 R² +0.072）、对 T2M/MSLP ≈0。探空：NNJA adpupa 带逐部分到报时间，TEMP AA 中位 96 min 到达，严格组每周期 6–24 条廓线（6–8% 面积，不看到报则 58%）；IGRA 仅回顾性。五臂冒烟通过（Tiny H6R 单步 +15.5%），新测试 17 项、全套 179 过 | [记录](2026-12-13_obs_time_pilot_多源观测与时间窗口_审计与实现记录.md)；`outputs/obs_time_pilot/{baseline_audit,metar_history,radiosonde,samples,smoke,summary}/`；`scripts/obs_time_pilot.py`、`scripts/nnja_bufr_decode.py`；`src/offgrid_da/obs_time/`、`src/offgrid_da/models/{temporal_encoder,radiosonde_encoder,multisource_analysis}.py`；`tests/test_obs_time_pilot.py` | 迁入 |
| 2026-12-16 `E` | **obs_time_pilot Phase D-METAR：M1（1 h 最新）/ L6（6 h 最新）/ H6（6 h 逐小时序列）× Tiny × s42/s43，30 epoch 匹配重训**（预注册协议 d4774ea；METAR 逐小时数据补齐 43,848 分区、新版本缓存、7 组别名剔除；统一逐周期评估 2021 全相位 + 2022 00Z + 留出站；H6 推理诊断；并行：历史探空 6/12/24 h 审计、AIFS 原生写回检查） | 预注册协议 + 运行记录 + 结果报告 | ✅ **已完成评估**（训练 2026-12-13 19:58 → 12-16 03:38，6/6 臂完成；未启动 Small/Base、探空正式训练、全年 AIFS 推报） | 2018–2020 训 / 2021 全 1,460（四相位）/ 2022 每日 00Z 365 / 留出站 | 2021 两种子 score M1 0.808836 → L6 0.806665 → H6 0.805628（T2M 0.373669 → 0.370366 → 0.368781 K；风矢量 0.48893 → 0.48773 → 0.48736 m/s）。T2M：G_coverage +0.00330 K（0.89%）、G_history +0.00159 K（0.43%）、G_total +0.00489 K（1.33%，≈ DA−NC 边际 G30 的 3.5 倍，区间不含零）；**历史收益由温度承载而非风**（G_history T2M 0.43% > MSLP 0.27% > U10 0.10% > V10 0.05%；去掉温度历史使 T2M 变差 5.6%、U10 2.1%，去掉风历史仅 0.1%）；历史对 Z 全层 0.2–0.5%、T@850 0.16% 有间接改善，高空风 ≤0.04%；覆盖收益集中在报告稀疏周期并延伸到 1000 km，历史收益集中在 <300 km 且随密度增加。留出站 H6−M1 2021 +0.0023 / 2022 +0.0073 K | [预注册](2026-12-13_obs_time_pilot_M1L6H6_预注册协议.md)；[运行记录](2026-12-13_obs_time_pilot_PhaseD-METAR_运行记录.md)；[结果报告](2026-12-16_obs_time_pilot_PhaseD-METAR_结果报告.md)；`outputs/obs_time_pilot/{runs,evaluation,summary,metar_fetch,metar_cache,radiosonde,aifs_writeback}/`；`scripts/run_obs_time.py`、`eval_obs_time.py`、`summarize_obs_time.py`、`figures_obs_time.py` | 迁入 |
| 2026-12-14 `E` | **step8_5_scaling_da12：强基线与模型规模**（Tiny 128×4 / Small 192×6 / Base 256×8 × NC/DA × s42/s43，30 epoch；D 阶段 NC-Wide + DA-Metadata） | 预注册协议 + 结果报告（Tiny 完成版） | ✅ **Tiny 四臂完成评估**（2026-12-13 18:20 以 `--phase tiny` 恢复，12-14 09:39 完成；Small/Base/D 按用户指令未启动，`start all/main` 会启动它们，勿误用） | 2018–2020 训 / 2021 全 1460 验 / 2022 每日 00Z 锁定后复评 | 历史审计：da_12 四臂最佳步均为末步 43,840 且末 3 轮仍在改善（支持测试延长预算，非延长必胜证据）；参数表逐位复现；NC-Wide 宽度 144/215/286；预算 DA 每次 13.2/28.3/47.0 h。**Tiny 结果（两种子）**：NC30 2021 score 0.811526 / T2M 0.374796，DA30 0.808628 / 0.373393（10 ep：NC 0.817142 / 0.377722，DA 0.813989 / 0.375962）；30 ep 末 3 轮仅 −0.02～−0.06%（近平台）。延长训练后 DA 相对 NC 的额外收益在**地面收缩**（T2M G10 0.00176 → G30 0.00140 K，−20%；U10/V10 −15～−18%；风矢量 −16%；2022 00Z T2M −25%），**高空不收缩**（u/v@850、500 略增但 <0.001 m/s）；留出站实测 ΔG 2021 +25%、2022 −19%（区间重叠）。统一逐周期评估与 bootstrap 见 `obs_time_pilot/evaluation/`、`summary/` | [预注册](2026-12-13_step8_5_scaling_da12_预注册协议.md)；[结果报告](2026-12-13_step8_5_scaling_da12_结果报告.md)；`outputs/step8_5_scaling_da12/`（`audit/audit.md`、`profile/README.md`、`runs/`、`logs/`）；git `909298c`→`ab221dc` | 迁入 + 原位 |
| 2026-12-11 `E` | **1.5° 数据重备（新机）**：era5_240、ArchesWeather T2M 两族、AIFS 输入/背景、legacy 采样缓存、METAR token | 运行记录 | ✅ 已完成评估（2026-12-12 21:24 验收通过） | 六项数据齐：era5_240 2017–2023（28 片，字节数等于入库快照）；AIFS 输入与背景 2018–2022（组装集 5844）；缓存 train 2018–2020 / val 2021 / 2022 1460 周期；全部 6 h 时次、全站点。验收：对账 6/6；T2M 数值锚点 0.441409 K 与旧机一致；用随迁权重复算的 2021/2022 评估，T2M、U10 与综合评分 4 位小数复现 | 驱动 `scripts/prepare_data_1p5.sh`（systemd 用户服务）。两次把机器拖死后加了资源硬上限：下载经限速代理、内存与 CPU 设上限、禁 swap、数据落 HDD 阵列（现为 50 MiB/s、109 GiB、64 核）。根因：ARCO 抽取脚本原写法每进程 24.5 GiB（dask 任务图）→ 系统级 OOM；era5 的 dask 读取占满 1 Gbps 出口（并发数不是节流手段）。抽取改为 `chunks=None` + 子集并发后 2.2 GiB、快 5 倍、分片逐字节不变。实际经代理下行 5.86 TiB，12-11 05:01 → 12-12 21:24 约 40 小时；期间修了驱动与脚本的三处错误（跨年尾片链入时机、2023 分片重复下载、验收脚本的方法调用），均记在运行记录 §4。**未启动训练**，下一个实验待定 | [记录](2026-12-11_1p5数据重备_运行记录.md)；`outputs/data_rebuild_1p5/` | 迁入 |
| 2026-12-11 `E` | **ArchesWeather 归档范围更正：da_12 对 T2M 背景两族的活依赖** | 复核记录 | ✅ | 未运行（只读复核 + 不写数据的构造实测） | 12-06 归档记录的"§5.2 不再做、da_12 缓存自建"对 da_12 的**数据集**不成立：`MultivarMetarDataset → FullStateInputDataset → LazyArchesDataset` 以 T2M 两族清单为索引，缺它们时训练与 2021/2022 评估都构造失败（实测）；迁移必做数据加回 T2M 两族、legacy 采样缓存、METAR token | [记录](2026-12-11_ArchesWeather归档范围更正_da12活依赖_复核记录.md)；`outputs/data_rebuild_1p5/review_2026-12-11_dataset_construction.txt` | 迁入 |
| 2026-12-09 `E` | **res025 文献调研（续）：DA 网格全景、ML-DA 方法、观测数据、HealDA v2 / WeatherNext 3 输入输出** | 调研记录 | ✅ | 未运行；Semantic Scholar 引文图（10 个种子 → 153 篇被引 → 59 篇相关），8 篇全文核对 | 修正两处早先说法：业务 DA 在 9–13 km（非 1.5°），1.4–1.5° 只是 ML-DA 基准/常规观测一支的网格，**卫星观测驱动的 ML-DA 在 0.25°**（FuXi Weather/2、HealDA v2、Appa，WeatherNext 3 到 0.1°/0.05°）；"真实站点观测 + 0.25° 全球网格"仍是空位。给出方法全景（端到端 / 变分替代 / 生成式后验 / ML 嵌入传统 DA / 基准）、19 项观测与数据推荐列表（GDAS prepbufr、NNJA、HadISD、IGRA 2、GNSS-RO、卫星亮温、IMERG…）、两个 0.25° 系统的逐项输入输出；HealDA v2 输出含本项目的 82 通道但输入含 METAR（评估须用留出站） | [记录](2026-12-09_res025_DA网格全景与ML-DA方法与观测数据_调研记录.md) | 迁入 |
| 2026-12-06 `E` | **res025：0.25° 可行性调研 + 试点**（Pangu 1.5° vs 0.25° 孪生存档；2020-01 62 周期；T2M；模型探针） | 调研 + 试点记录 | ✅ | 2020-01-01~31，06/18Z，固定 6 h 时效，62 周期；METAR 同一份（上下文 4397 / 留出 1060 站） | 控制组逐项复现 DATA_SPEC §4（创新 std 2.493 K）；0.25° 创新合并 std/RMSE **2.493 → 2.264 K（−9.2%）**，obs−ERA5 2.444 → 2.215，62/62 周期下降，块平均回 1.5° 后回到 2.50（归因于分辨率）；背景−ERA5 网格 RMSE 0.463 → 0.630（口径差异）；探针：0.25° 单步 ×45–80、显存 ×29–32、B=16 OOM，注意力半径 333 → 55 km；数据侧 ERA5 / Pangu / HRES 的 0.25° 均现成，ArchesWeather 无；结论：新实验线而非迁移，启动待定，1.5° 数据重备暂缓 | [记录](2026-12-06_res025_可行性调研与试点_记录.md)；`outputs/res025_pilot/`；`scripts/pilot_res025_{innovation,model_probe}.py` | 迁入 + 原位 |
| 2026-12-06 `E` | **ArchesWeather 线归档**（复现 F1–F7、背景家族、single_da_00–11、cycling 全系列、step2–5、S1–S4、traditional_da_v1） | 归档记录 | 📝 | —（未运行；只读盘点与指引） | 用户决定：P2 配对 2021 全年 T2M 0.42977 vs 0.44139（81/82 通道 AIFS 胜）、da_12 vs da_09 0.3759 vs 0.4349，后续只在 AIFS 线展开。证据与权重原位保留，不再重生成其背景；三项依赖测试标记 skip（181 过 / 3 跳过）；AIFS 链唯一的数据耦合（`run_aifs_background.py` 的 `REF_NPZ` 网格参照）已同日解耦并验证逐位等价，P2 验收门只读归档数字、无需改动 | [记录](2026-12-06_ArchesWeather线_归档记录.md) | 迁入 |
| 2026-12-03 `E` | 迁移前复核（第二轮）+ 指南重写 + 搬运集私有 Release | 复核 / 整理记录 | 📝 | —（只读盘点 + 隔离克隆演练；未运行训练或评估）| 迁移层面就绪：实验文档为最新（184 项测试全绿，3 个未推送提交已推送）；11 处缺口已处置，其中"背景清单留在原位会使再生失败"会直接卡住新机；搬运集 16,798 项 / 7.64 GB，待删 51 项 / 2.05 TB、零交集（**用户决定暂不删除**，搬运后再清）；演练克隆 181 过 3 败（缺 T2M 背景数据，属预期）、文档引用的 85,102 个路径 LOST = 0；搬运集已发布为私有 Release `jialiangZ/offgrid-da-keep-set@keep-set-96798ed9d588`（5 卷 6.11 GB），从 GitHub 下载并解包后与源端逐文件一致；12-05 补充不依赖 root / gh 的取法（令牌 + curl），同样端到端验证；同日核实 era5 只需 2017–2023（28 片、91 GB）即可复现 DA 结果，准备脚本加 `--years`；新机（同日）：搬运集取回校验后删除，环境 / 数据 / 权重经符号链接落 SSD，21 个脚本的绝对路径改为相对路径（指南 §3 改写），GPU 为 Blackwell、三个冻结环境需重新选型（环境与数据重备未开始）；同日三个环境建成并冻结（`docs/env_freeze/2026-12-05_blackwell/`：torch 2.13.0 / 2.13.0 / 2.8.0+cu128 + 官方 flash-attn，只有 torch 一族偏离旧机），pytest 181 过 3 败（预期），AIFS 真实 checkpoint 在 sm_120 上前向验证通过；数据重备未开始 | [记录](2026-12-03_迁移前复核与清理_记录.md)；`docs/MIGRATION_GUIDE.md`；`scripts/migration_{keep_set.sh,keep.rules,check_evidence.py,check_backgrounds.py,env_freeze.sh,release.sh}` | 迁入 + 原位 |
| 2026-12-02 `E` | step7 补充：AIFS 全部 82 通道的观测收益 | 结果报告（纯后处理） | ✅ | 2022（365 × 00Z；2021 参照） | T2M 锚点 0.002337 K 复现；76/82 通道 G>0、72 两种子同正、69 区间在零上；四个地面变量全改善（T2M +0.67%、MSLP +0.52%、u10 +0.37%、v10 +0.34%）；位势/温度/u 风 13 层全改善；退化仅限 50–100 hPa 的 v@50、w@50、w@100（≤0.04%，无延伸到对流层的连续退化）；2021 同号 77/82。**口径提示**：历史 `physical_rmse_by_channel` 非 T2M 通道用 da_09 尺度（偏差 ≤ 9.6%） | [结果报告](2026-12-02_step7补充_82通道观测收益_结果报告.md)；`outputs/step7_nc_gain_da12/channels82/{summary.json,table82.md,heatmap_upper_air.png,surface.png}` | 迁入 + 原位 |
| 2026-12-02 `E` | step8_heldout_station_td_mask_da12：留出站实测验证 + 露点屏蔽消融 | 结果报告（预注册协议） | ✅ | 2022（365 × 00Z；322,194 条留出站 T2M 报告 / 1,022 站） | 以站测为参考：完整 DA 优于 NC **G = 0.00953 K**（NC 的 0.41%，7 日块 95% [0.00775, 0.01142]，两种子均正）；屏蔽露点后 DA 劣于 NC（C = 0.01554 K；格点 −0.0131）——推理期依赖露点；92% 收益来自 <100 km；两种参考方向一致 | [结果报告](2026-12-02_step8_留出站实测验证与露点屏蔽消融_结果报告.md)；`outputs/step8_heldout_station_td_mask_da12/{PROTOCOL.md,summary.json,per_cycle_2022_o0.jsonl,run_manifest.json}` | 迁入 + 原位 |
| 2026-12-02 `E` | step7_nc_gain_da12：da_12 匹配 NC 与跨年观测增益 | 结果报告 | ✅ | 2021/2022（各 365 × 00Z） | Δ = RMSE(NC) − RMSE(DA)：2022 **0.002337 K**（NC 的 0.665%，7 日块 95% [0.00204, 0.00268]）、2021 0.002419 K（0.691%，[0.00210, 0.00277]）；两种子各自为正、区间在零上；收益 86%/79% 来自 <300 km 桶；背景/DA 锚点逐位复现 | [结果报告](2026-12-02_single_da_12_NC匹配与跨年观测增益_结果报告.md)；`outputs/step7_nc_gain_da12/{summary.json,cross_year_table.md,per_cycle_*_o0.jsonl,run_manifest.json}` | 迁入 + 原位 |
| 2026-12-02 `E` | single_da_12 AIFS 单周期同化结果复盘 | 复盘（服务器核验） | 📝 | 2021/2022 | 背景 0.42981 / NC 0.37772 / DA 0.37596 K（2021，1460 周期，2 种子）；NC 占总降幅 96.7%；观测边际 NC−DA 0.00176 K（0.47%）；2022 仅 00Z/365 且无 NC；无 AIFS 循环 | [复盘](2026-12-02_single_da_12_AIFS单周期同化结果复盘.md) | 迁入 |
| 2026-11-19 `E` | single_da_12 / AIFS 背景替换线 P0–P4 | 最终报告 | ✅ | 2018–2022 | DA 0.3759/0.3761 vs da_09 0.4349/0.4352（+12.5%）；NC 0.3777/0.3777；2022 DA 0.3490/0.3492 vs 背景 0.4082 | [最终报告](2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md)；契约 `configs/forecast/aifs_single_1_1_6h_contract.json`；git `cbfb75e` | 迁入 |
| 2026-11-19 `D` | da_12 2022 独立时段确认 | 运行记录（指标 JSON + 日志） | ✅ | 2022 | stride-4 offset 0（每日 00Z，365 周期）：背景 0.408175，da_12 s42/s43 0.348967/0.349200；**未评估 NC** | `outputs/step6_independent_2022_da12/results_{2021,2022}_o0.json`、`run202{1,2}.log`（11-19 15:28–15:34）；git `b089945` | 原位 |
| 2026-11-18 `E` | 合成观测诊断 Round 1（S1–S4 + 2023 确认） | 最终报告 | ✅ | 2021/2023 | H1 为主（增益幅度不足而非结构错）+ H2 噪声量级主导（剂量闭合 67–75%，11-15 更正）；独立 2023 确认通过 | [最终报告](2026-11-18_合成观测诊断Round1_最终报告.md) | 迁入 |
| 2026-11-18 `D` | da_12 线 2021 锚点复验 | 运行记录 | ✅ | 2021 | Arches 背景 0.4207 / da_09 s42 0.4122 四位小数复现（采信 AIFS 臂数字的前提） | `outputs/step6_anchor_recheck_da12_line/`（11-18 12:39） | 原位 |
| 2026-11-17 `D` | single_da_12 P3 formal 4 臂 | 运行记录（指标） | ✅ | 2018–2020 训 / 2021 验 | DA s42/s43 0.375869/0.376055，NC 0.377711/0.377732；1460 周期；43,840 步；20:26:45 ALL FORMAL ARMS DONE fail=0 | `outputs/single_da_12_aifs_background/seed{42,43}/{da,neural_correction}/formal/{config.json,result.json,validation.jsonl,best.pt}`；`formal_driver.status` | 原位 |
| 2026-11-17 `D` | single_da_12 P3 trial 4 臂 | 运行记录 | ✅ | 同上 | 256 步 × 4 臂全过（rc=0），配对初始化 sha 与 da_09 一致 | `outputs/single_da_12_aifs_background/seed*/…/trial/`；`trial_driver.status` | 原位 |
| 2026-11-16~17 `D` | AIFS P3 数据准备（2018–2020 抽取 → 背景 → 组装） | 运行记录 | ✅ | 2018–2021 | 组装 5844 唯一时次 / complete / train 4384；normalization.json 落盘 | `experiments/aifs-background/{prepare_inputs_2018,2019,2020.log, bg_gen_2018,2019,2020.log, train_year_prep.log, train_year_prep.sh, gen_train_backgrounds_B.sh}`；`outputs/single_da_12_aifs_background/{preparation*.json, backgrounds/manifest.json}` | 原位 |
| 2026-11-16 `E` | traditional_da_v1（神经 DA vs 静态 3D-Var vs LETKF） | 汇总报告（人工）+ 技术报告（脚本生成） | ✅ | 2021 调参+验证 / 2022 非盲确认 | 2021 T2M：da_11 0.42842 < letkf 0.43905 ≈ var3d 0.43979 < 背景 0.44141；**屏蔽露点后神经优势消失**（0.44194） | [汇总报告](2026-11-16_traditional_da_v1_传统DA对比_汇总报告.md)；`docs/TRADITIONAL_DA_V1.md`（`scripts/traditional_da/make_report.py` 固定生成）；`outputs/traditional_da_v1/`（含 `README.md`、`protocol/`） | 迁入 + 原位 |
| 2026-11-15 `E` | P3 协议冻结（single_da_12） | 冻结协议 | 🔒 | — | 唯一差异 = 背景来源；预算/损失/种子与 da_09 逐字段同；预注册判读含 0.004 K 阈值（口径核对见 12-02 复盘 §3.3） | `docs/P3_PROTOCOL_FREEZE.md` | 原位 |
| 2026-11-15 `D` | AIFS P2 全年终章（配对 82 通道） | 脚本报告 + 日志 | ✅ | 2021 | **1458 配对时次**：T2M 0.42977 vs Arches 0.44139（ratio 0.974，PARTIAL）；81/82 通道 AIFS 胜 | `experiments/aifs-background/p2_paired82/{report.md,results.json}`；`p2_final.log`（21:44–21:54）；git `98c4633` | 原位 |
| 2026-11-15 `D` | AIFS P2 判决修正（eval_p2 权重规约 bug） | 复核记录 | ✅* | 2021 | 0.3513"强通过"撤回（分母 N·M vs Σcosφ·M）；902 共同时次 0.4333 vs 0.4462（后被 1458 终章取代） | `experiments/aifs-background/P0_NOTES.md` §2026-11-15；git `9fa682b` | 原位 |
| 2026-11-15 `D` | S6：single_da_11 vs single_da_09 2022 独立时段确认 | 报告（人工） | ✅ | 2022 | 全年四相位：da_11 −2.8/−3.0%，da_09 −1.6%；四相位配对差全同向；中距离无桥接 | [报告](2026-11-15_single_da_11_S6_2022独立时段确认_报告.md)；`outputs/step6_independent_2022/results_2022_{o0..o3,fullyear}.json`；git `2d040bf` | 迁入 |
| 2026-11-15 `D` | 合成观测 Round 1 归因复核更正 | 复核 | ✅* | — | 噪声交点 k≈0.95 → 0.78–0.83；"充分解释"降级为"量级主导 + 结构残差 ≤0.5%" | 见 11-18 最终报告内 11-15 更正段；git `b65c0ef` | 迁入 |
| 2026-11-15 `E` | 归一化 v2-regen 重钉记录 | 记录 | ✅ | 2018–2020 | 原 json 字节本机不可恢复；幸存副本数值差在浮点尾数；守卫 sha 重钉并披露 | `docs/NORMS_V2_REPIN_NOTE.md` | 原位 |
| 2026-11-14 `D` | AIFS-1.1 ckpt 迁移重下与 sha 重钉 | 记录 | ✅ | — | sha `6acedcd2…`；加载通过 | `experiments/aifs-background/P0_NOTES.md` §2026-11-14；git `d5a79c4` | 原位 |
| 2026-11-13 `E` | 迁移前整理 + 迁移指南 | 指南 | ✅* | — | 只带代码+文档+不可再生产物；数据按指南重建（指南的验收锚点与搬运清单已由 2026-12-03 第二轮复核更正，见主表首行） | `docs/MIGRATION_GUIDE.md`；git `3de54b6` | 原位 |
| 2026-11-12 `D` | single_da_11 s43 双种子闭环 + step5 空间分层 | 运行记录 + 脚本报告 | ✅ | 2021 | s43 0.428385；<300km −5.6%；300–1000km 无桥接确认 | `outputs/single_da_11_multiscale/seed43/da/formal/result.json`；`outputs/step5_multiscale_spatial/report.md`、`outputs/step5_multiscale_spatial_s43/report.md`；git `7c58406` | 原位 |
| 2026-11-12 `E` | step5 评估错载事故与修复 | 事故记录 | ✅ | — | `load_state_dict` 不含非参数超参 → 评估错载；修复 + 长期方案 | [记录](2026-11-12_single_da_11_step5评估错载事故与修复.md) | 迁入 |
| 2026-11-12 `D` | AIFS P1 管线 / P2 中期 STOP → 反转 / 存储压缩基准 | 运行记录（工程） | ✅* | 2021 | 522 时次 0.5318 触发 STOP → 证实为降尺度约定伪影 → 改盒平均 0.3513（后又撤回，见 11-15）；zstd-7 选定 | `experiments/aifs-background/P0_NOTES.md` §P1/§P2 中期/§判决反转/§压缩基准；git `3eb59ad 6b01a4e af15981 cd27736 aca0671` | 原位 |
| 2026-11-11 `D` | single_da_11 s42 多尺度邻居调度 formal | 运行记录（指标） | ✅ | 2021 | T2M 0.428423；<300km −3.2%→−5.4%（近场兑现 57%→96%） | `outputs/single_da_11_multiscale/seed42/da/formal/result.json`；`outputs/single_da_11_formal_s42.log`；git `7ebb5f8` | 原位 |
| 2026-11-11 `E` | AIFS P0 环境 / 冒烟 + wave 填充预实验 | 运行记录 | ✅ | — | AIFS-2.0 弃用（wave 零填充使 2t +0.072 K）→ 改 single-1.1；单步 6h 推理 0.9 s | `experiments/aifs-background/P0_NOTES.md` §环境/§冒烟/§Wave；`wave_fill_probe.json` | 原位 |
| 2026-11-11 `D` | S4 噪声剂量-响应 | 脚本报告 + 指标 | ✅* | 2021 | k 0→1：0.4074→0.4146 K（交点 11-15 更正为 k≈0.78–0.83） | `outputs/step4_noise_response/{report.md,results.json}`；git `dc0c7c7` | 原位 |
| 2026-11-11 `D` | F7 ArchesWeather 320k 10-day 复评 | 记录（注册表 F7 节） | ✅ | 2020 | ≥12h 一致改善 −1~−3.3%，6h 无收益 → DA 契约保持 250k | `docs/EXPERIMENT_REGISTRY.md` F7；git `7211e26` | 原位 |
| 2026-11-10~11 `D` | single_da_10 预算延长检查 | 指标 | ✅ | 2021 | real 收回缺口 5% / syn 9.5%；best 仍停末步 → 步数非主因 | `outputs/single_da_10_budget_extension/`；git `dc0c7c7` | 原位 |
| 2026-11-10~11 `D` | cycling_t2m_06 2023 独立时段确认 | 脚本报告 + 指标 | ✅ | 2023 | 15 天循环：DA 2.280/2.282 vs free 2.311（−1.3%），留出站/区域一致 | `outputs/cycling_t2m_06_confirm_2023/evaluation_report.md`；git `35be4df` | 原位 |
| 2026-11-10 `D` | S3 观测内容替换诊断 / 脉冲响应 / 空间分层 | 脚本报告 + 指标 | ✅ | 2021 | 收益 100% 走注意力通路；位置净贡献 ≈0；集中 <300km 桶（−3.1%/−5.6%） | `outputs/step3_obs_content/report.md`、`outputs/step3_impulse/{impulse.json,fields.npz}`、`outputs/step3_spatial/report.md` | 原位 |
| 2026-11-10 `D` | 文档改名 / 注册表 / 索引建立 | 整理 | ✅ | — | outputs 目录按 `<系列>_<范围>_<序号>_<目的>` 改名；三份总册分工确立 | `docs/renames.json`；git `35521e6` | 原位 |
| 2026-11-09 `D` | S2 合成观测四臂对照结论 | 报告（人工） | ✅ | 2021 | 合成 DA −2.7%；合成+局地 −5.5%；真实 DA −1.45%；H1、H2 同时成立 | [报告](2026-11-09_合成观测S2_四臂对照结论.md)；`outputs/step2_synthetic_da/` | 迁入 |
| 2026-11-08~09 `D` | step2 局地高斯基线（半径×增益调优） | 脚本报告 + 指标 | ✅ | 2021 | 真实观测最优增益 → 0（≈0%）；合成观测 0.4172（−5.5%） | `outputs/step2_local_baseline/{report.md,results.json,tuning.json}` | 原位 |
| 2026-11-08 `D` | S1 观测修正信号直接检查 | 脚本报告 + 指标 | ✅* | 2021 | 创新量方差 d 占 95.6%（原记 94.8%，11-15 更正）；corr(d,r)≈0 | `outputs/obs_diagnostics_2021/{report.md,summary.json}` | 原位 |
| 2026-11-02~03 `D` | single_da_09 full82 + 误差配权损失 | 运行记录 + 指标 | ✅ | 2018–2020 / 2021 | DA 0.434938/0.435161，NC 0.438341/0.439058，背景 0.441409；NC−DA 0.00365 K | [运行记录](2026-11-02_single_da_09_full82误差配权损失_运行记录.md)；`outputs/single_da_09_full82_loss_balanced/` | 迁入 |
| 2026-11-02 `E` | single_da 系列综合分析报告 | 报告（人工） | ✅ | 2021 | T2M 单周期世代小结：观测收益小而可重复；full82 收益大部分可由 NC 实现 | [报告](2026-11-02_single_da系列_综合分析报告.md)；图表 `outputs/report_single_da_20261102/*.png` | 迁入 |
| 2026-11-02 `D` | cycling_full82_02 全状态循环（大模型） | 运行记录 + 脚本报告 | ✅ | 2021 | 24×5 天：NC≈DA，订正量级 ~0.3%；十分组平衡 RMSE 主指标 | [运行记录](2026-11-02_cycling_full82_02_全状态循环大模型_运行记录.md)；`outputs/cycling_full82_02_large/formal_report.md` | 迁入 + 原位 |
| 2026-11-02 `D` | cycling_full82_01 全状态循环（小模型） | 运行记录 | ⛔ | 2021 | 因模型放大中止，被 02 取代 | [运行记录](2026-11-02_cycling_full82_01_全状态循环小模型_运行记录.md) | 迁入 |
| 2026-11-02 `E` | cycling_t2m_01 首轮循环结果分析 | 报告（人工） | ✅* | 2021 | 开发期 4×5 天试点；结论被 03/04 扩展 | [报告](2026-11-02_cycling_t2m_01_首轮循环结果分析.md)；图表 `outputs/cycling_t2m_01_pilot_4win_5d/*.png` | 迁入 |
| 2026-11-02 `D` | cycling_t2m_01–05（t2m 线试点/α 缩放/24 窗/15 天） | 脚本报告 + 指标 | ✅ | 2021→2022-01 | free 循环 T2M 涨至 0.989 K（预报误差主导）；DA 循环仅回收 ~0.005 K | `outputs/cycling_t2m_02_alpha_scaling/scaling_report.md`、`cycling_t2m_04_24win_eval/evaluation_report.md`、`cycling_t2m_05_15day/evaluation_report.md`、`cycling_t2m_03_24win_raw/summary.json` | 原位 |
| 2026-11-02 `D` | single_da_04 NC 对照 / 消融 / 首个 OI | 运行记录 + 指标 | ✅ | 2021 | 真实观测优于打乱；屏蔽严格回到背景；固定参数 OI 差于背景 | [运行记录](2026-11-02_single_da_04_NC对照与消融与OI_运行记录.md)；`outputs/single_da_04_t2m_controls_ablation_oi/` | 迁入 |
| 2026-11-02 `D` | single_da_05 82 通道输入消融 | 运行记录 | ✅ | 2018–2020 / 2021 | full82 输入 vs T2M 掩码输入（只更新 T2M，参数匹配） | [运行记录](2026-11-02_single_da_05_82通道输入消融_运行记录.md)；`outputs/single_da_05_input82_ablation/` | 迁入 |
| 2026-11-02 `D` | single_da_06 五变量 METAR 接入 | 运行记录 | ✅ | — | T/U/V/Td/MSLP 观测数据层（未训练） | [运行记录](2026-11-02_single_da_06_五变量METAR接入_运行记录.md)；`outputs/single_da_06_obs_metar5_prep/`（迁移后 11-15 重生成） | 迁入 |
| 2026-11-02 `D` | single_da_07 / 08 full82 全状态更新（小→大） | 无独立文档（注册表条目） | 07 ⛔ / 08 ✅ | 2018–2020 / 2021 | 07 提前停止；08 完成正式训练（dim128/depth4/heads8，s42/s43），权重被 cycling_full82_02 冻结引用 | `docs/EXPERIMENT_REGISTRY.md` 阶段 2；`outputs/single_da_07_full82_small_stopped/status.json`、`outputs/single_da_08_full82_large/status.json` | 原位 |
| 2026-11-01 `D` | single_da_02 T2M 主实验（dim32） | 运行记录 + 指标 | ✅ | 2018–2020 / 2021 | 最小神经 DA：DA vs NC，3 种子 | [运行记录](2026-11-01_single_da_02_T2M主实验dim32_运行记录.md)；`outputs/single_da_02_t2m_dim32_main/` | 迁入 |
| 2026-11-01 `D` | single_da_03 2022 测试 | 指标（无独立文档） | ✅ | 2022 | 02 的选定模型 2022 全年：收益保持（+0.29%） | `outputs/single_da_03_t2m_test_2022/{protocol.json,summary.json}` | 原位 |
| 2026-10-31 `D` | single_da_00 交叉注意力模型检查 | 运行记录 | ✅ | — | 组件工程验证（entry/layered 注入、padding、无观测恒等）；管线连通 | [运行记录](2026-10-31_single_da_00_交叉注意力模型检查_运行记录.md) | 迁入 |
| 2026-10-31 `D` | single_da_01 预检 + Baseline 0 全年化 | 运行记录 | ✅* | 2021 | **2021 背景锚点 T2M RMSE 0.441409 K**；归一化一致性通过 | [运行记录](2026-10-31_single_da_01_预检与Baseline0全年化_运行记录.md)；`outputs/single_da_01_preflight_smoke/` | 迁入 |
| 2026-10-30 `D` | ArchesWeather 预报契约（接口） | 接口文档 | 🔒 | — | DA 管线消费 6h 预报的方式；机器记录 `configs/forecast/archesweather_6h_contract.json` | `docs/FORECAST_INTERFACE.md`；git `782df22` | 原位 |
| 2026-10-27~11-04 `D` | ArchesWeather 复现 F1–F7（数据/归一化/训练 0→320k/冻结/10-day 评估） | 注册表叙事 + 工作区文档 + 训练遥测归档 | ✅ | 1998–2020 | F2 10-27；F3 启动 10-28 03:23；F4 启动 10-30 07:42；F5 冻结 10-31；F7 启动 11-03 17:07/23:44。T2m@6h 反超 Pangu（0.448 vs 0.460）；DA 契约冻结 250k | `docs/EXPERIMENT_REGISTRY.md` 阶段 1；`experiments/archesweather-reproduction/swanlogs_archive.tar.gz`（run 目录名含启动时间）；`outputs/forecast_freeze/archesweather_250k_20261031/manifest.json`（created 10-30T16:03Z）；`{README.md,LOCAL_REPRO_NOTES.md,stats/}` | 原位 |
| 2026-10-26/27 `E` | Round 1 E1–E4 数据审计 + 最小管线 + Baseline 0 | 原始日志 | ✅* | 2020-01 窗口 | 站点创新量 std 2.49 K ≫ 网格误差 0.46 K（表征误差主导）；面积加权 bug 修复 7.16→0.46 K | [原始日志](2026-10-26_round1_E1-E4_数据审计与最小管线_原始日志.md)；`docs/DATA_AUDIT.md`、`docs/DATA_SPEC.md` | 迁入 |

## 已立项/已备数据但未启动（无脚本或无运行记录，不计入上表）

| 主题 | 来源 | 状态 |
|---|---|---|
| ~~da_12 的 2022 **NC** 评估（观测边际跨年复核）~~ | 12-02 复盘 §6 | **已完成**（2026-12-02）：主表首行 `step7_nc_gain_da12` |
| ~~近站独立验证 / 露点输入消融~~ | Step 7 判读 | **已完成**（2026-12-02）：`step8_heldout_station_td_mask_da12`（主表首行） |
| 匹配 NC/DA 的 AIFS +6 h 起报实验（单次起报） | Step 8 判读；12-02 复盘 §6 | 待立项；需先验证 1.5° 分析增量写回 AIFS 原生状态的零增量往返误差 |
| 训练期露点消融（四变量 vs 五变量匹配重训） | Step 8 判读；TRADITIONAL_DA_V1 §7 | 待立项；Step 8 只做了推理期屏蔽 |
| AIFS 版分析场写回 AIFS 再预报（单次起报 / 循环） | 12-02 复盘 §6；注册表待办 | 零证据；所有 cycling 脚本绑定 ArchesWeather-250k |
| AIFS 背景 × da_11 结构交叉 | 注册表待办 | 待立项 |
| 背景×噪声二维收缩曲面 | 注册表待办 | AIFS 端数据已备，无脚本 |
| 环形邻域（两级 token）v2 | 注册表待办 | 设计假设，未启动 |
| 合成观测方案扩展②（大气柱观测） | Round1 报告 §4 | 未启动（需变量编码/邻居筛选适配） |

## 日期待核实

| 记录 | 已采用日期 | 已查证据 | 说明 |
|---|---|---|---|
| single_da_00 交叉注意力模型检查 | 2026-10-31（推定） | 文档无日期；git 首次入库 2026-11-10（批量）；注册表"阶段 2 … 2026-10-31 ~ 11-02"；da_01 原件 `outputs/single_da_01_preflight_smoke/{smoke,baseline0,summary}.json` 10-31 13:31–13:37（da_00 在其之前完成） | 实际日期 ≤ 10-31，可能为 10-30；原 outputs 目录已不存在，无法进一步定日 |
| ArchesWeather F1–F7 各子步骤 | 已补证（2026-12-02） | 遥测归档 `swanlogs_archive.tar.gz` 的 run 目录名：F3 `run-20261028_032338`、F4 `run-20261030_074252…continue150k`、F7 `run-20261103_170736…continue300k` / `run-20261103_234447…arft20k`；F2 `stats/*.pt` 10-27；F5 冻结清单 created_utc 2026-10-30T16:03Z（= 10-31 00:03 HKT，目录名 20261031） | 启动日期已核实；F6 10-day 评估与 F7 320k 复评（11-11，git `7211e26`）之间的逐日未核实（`logs/`、`evalstore/` 未入库） |
| single_da_05 | 2026-11-02 ✅（2026-12-02 补证） | 原件 `outputs/single_da_05_input82_ablation/{config,implementation}.json` 11-01 16:08–16:10；`{comparison,partial_comparison,status}.json` 11-02 02:02；`completion_audit.json` 11-02 02:19（目录内仅 `normalization.json` 为 11-15 重生成） | 运行区间 11-01 ~ 11-02，记录日期 11-02 成立 |
| single_da_06 | 2026-11-02（推定） | 文档无日期；注册表阶段 2；outputs 目录迁移后 11-15 整体重生成（`prepare_multivar_metar.log`），无原件时间 | 仅注册表 + 11-02 综合报告覆盖范围为据 |
| single_da_07 / 08 | 2026-11-02 ✅（2026-12-02 补证） | 无独立文档；原件 `outputs/single_da_07_full82_small_stopped/status.json` 11-02 05:41（stopped_for_model_resize）；`outputs/single_da_08_full82_large/status.json` 11-02 16:11、`preparation.json` 11-02 05:41 | 成立 |

## 迁移清单（旧路径 → 本目录；旧路径留 3 行指引）

| 旧路径 | 新路径（本目录） | 日期依据 |
|---|---|---|
| `docs/EXPERIMENT_LOG.md` | `2026-10-26_round1_E1-E4_数据审计与最小管线_原始日志.md` | E |
| `docs/single_da_00_model_check_crossattn.md` | `2026-10-31_single_da_00_交叉注意力模型检查_运行记录.md` | D |
| `docs/single_da_01_preflight_smoke.md` | `2026-10-31_single_da_01_预检与Baseline0全年化_运行记录.md` | D |
| `docs/single_da_02_t2m_dim32_main.md` | `2026-11-01_single_da_02_T2M主实验dim32_运行记录.md` | D |
| `docs/single_da_04_t2m_controls_ablation_oi.md` | `2026-11-02_single_da_04_NC对照与消融与OI_运行记录.md` | D |
| `docs/single_da_05_input82_ablation.md` | `2026-11-02_single_da_05_82通道输入消融_运行记录.md` | D |
| `docs/single_da_06_obs_metar5_prep.md` | `2026-11-02_single_da_06_五变量METAR接入_运行记录.md` | D |
| `docs/single_da_09_full82_loss_balanced.md` | `2026-11-02_single_da_09_full82误差配权损失_运行记录.md` | D（目录 11-03 02:45；综合报告 11-02） |
| `docs/cycling_full82_01_small_superseded.md` | `2026-11-02_cycling_full82_01_全状态循环小模型_运行记录.md` | D |
| `docs/cycling_full82_02_large.md` | `2026-11-02_cycling_full82_02_全状态循环大模型_运行记录.md` | D |
| `docs/SYNTH_OBS_ROUND1_FINAL.md` | `2026-11-18_合成观测诊断Round1_最终报告.md` | E |
| `docs/TRADITIONAL_DA_V1_SUMMARY.md` | `2026-11-16_traditional_da_v1_传统DA对比_汇总报告.md` | E |
| `docs/AIFS_BACKGROUND_REPLACEMENT_FINAL.md` | `2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md` | E |
| `outputs/report_single_da_20261102/Single_DA实验分析报告.md`（未跟踪） | `2026-11-02_single_da系列_综合分析报告.md` | E；图片链接已改指原目录 |
| `outputs/cycling_t2m_01_pilot_4win_5d/Cycling_DA结果分析.md`（未跟踪） | `2026-11-02_cycling_t2m_01_首轮循环结果分析.md` | E；图片链接已改指原目录 |
| `outputs/step2_synthetic_da/four_arm_summary.md`（未跟踪） | `2026-11-09_合成观测S2_四臂对照结论.md` | D（目录 11-09 00:13） |
| `outputs/step5_multiscale_spatial/EVAL_BUG_NOTE.md`（未跟踪） | `2026-11-12_single_da_11_step5评估错载事故与修复.md` | E |
| `outputs/step6_independent_2022/report.md`（未跟踪，人工撰写） | `2026-11-15_single_da_11_S6_2022独立时段确认_报告.md` | D（文件 11-15 14:24；git `2d040bf`） |

新增（非迁移）：`2026-12-02_single_da_12_AIFS单周期同化结果复盘.md`。

## 留在原位、由本索引管理的记录（按类别）

- **脚本固定生成的报告**（改路径会破坏调用方，链接到原位）：`docs/TRADITIONAL_DA_V1.md`（`scripts/traditional_da/make_report.py`）；`outputs/{obs_diagnostics_2021,step2_local_baseline,step3_obs_content,step3_spatial,step4_noise_response,step5_multiscale_spatial,step5_multiscale_spatial_s43}/report.md`；`outputs/cycling_t2m_02_alpha_scaling/scaling_report.md`、`cycling_t2m_0{4,5,6}*/evaluation_report.md`、`cycling_full82_02_large/{pilot,formal}_report.md`；`experiments/aifs-background/p2_paired82/report.md`。
- **冻结协议 / 契约 / 接口 / 规范**：`docs/P3_PROTOCOL_FREEZE.md`、`docs/BASELINE_PROTOCOL.md`、`docs/FORECAST_INTERFACE.md`、`docs/DATA_AUDIT.md`、`docs/DATA_SPEC.md`、`docs/VARIABLE_MAPPING.md`、`docs/MIGRATION_GUIDE.md`、`docs/NORMS_V2_REPIN_NOTE.md`、`outputs/traditional_da_v1/protocol/`、`configs/forecast/*.json`。
- **运行目录 README / 工程记录**：`outputs/traditional_da_v1/README.md`、`experiments/aifs-background/P0_NOTES.md`（被 `eval_p2_paired82.py` 与最终报告引用）、`experiments/archesweather-reproduction/{README.md,LOCAL_REPRO_NOTES.md}`（工作区说明，含相对路径；第三方 geoarches 目录内日志不纳入）。
- **叙事总册**：`docs/EXPERIMENT_REGISTRY.md`（按阶段：动机/做法/结论/产物 + 待办）；**目录索引**：`docs/EXPERIMENTS.md`。
- **运行产物**：metrics JSON、训练日志、checkpoint、npz、图表、逐时次记录全部留在 `outputs/` 与 `experiments/*/data/`（`.gitignore` 排除整个 `outputs/`）。

## 三份旧总册的处理（2026-12-02）

| 文件 | 原职责 | 处理 |
|---|---|---|
| `docs/EXPERIMENT_REGISTRY.md` | 混合：编号注册 + 动机/做法/结论叙事 + 待办状态（按阶段，非按日期） | **保留原位**。它是"为什么做/怎么做/结论"的唯一叙事，不复制到本索引；文首加指向本索引的说明；内部对已迁移文件的引用改为新路径 |
| `docs/EXPERIMENT_LOG.md` | 单日时间线日志（Round 1，2026-10-26/27），仅一条 | **迁入**本目录（E 日期明确）；旧路径留指引；`IMPLEMENTATION_STATUS.md` / `docs/README.md` / 注册表的引用已更新 |
| `docs/EXPERIMENTS.md` | 导航：目录新旧名、权重依赖、命名规范 | **保留原位**。与日期索引职责不同（按目录非按日期）；文首加指向本索引的说明；文档列改为新路径 |

## 维护

新增实验时：在本目录新建 `YYYY-MM-DD_<实验ID或主题>_<记录类型>.md`（最低字段见 `AGENTS.md`），然后在**主表顶部**加一行；脚本生成的报告不要搬动，直接链接原位。不要把注册表的叙事复制到这里，也不要在注册表里重复本表的日期行。
