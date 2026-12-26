# docs 索引

更新：2026-12-18（dataset_v1 冻结 + obs_selection_h6 C0+ 与 C1 预注册；原 2026-11-10）。命名规范：**实验文档与其 outputs 目录同名**（`single_da_NN_*` /
`cycling_NN_*` 系列，2026-11-03 起）；**主题文档 UPPER_SNAKE**；历史对照映射见
`renames.json`（outputs 目录）与各文档头部的历史口径注记。
**2026-12-02 起**：人工撰写的实验日志、最终/汇总报告、复核记录统一归档在 `experiment_logs/`，按日期倒序浏览见 `experiment_logs/README.md`。

## 入口（按需取用）

| 想知道… | 看这里 |
|---|---|
| **某天/某个实验做了什么、状态如何、证据在哪** | `experiment_logs/README.md`（按日期倒序的唯一入口）|
| **Dataset V1.0.1 修订、复核与 HDD 迁移**（缓存隔离、浮标解码修复、负延迟/插值边界复核、迁移账本、布局实测与保留决定） | [修订与存储迁移复核报告](experiment_logs/2026-12-18_dataset_v1_修订与存储迁移复核报告.md)（小表 `experiment_logs/dataset_v1_tables/v1.0.1/`；清单 `outputs/dataset_v1/freeze/v1.0.1/dataset_v1_0_1.json`） |
| **Dataset V1 怎么用**（三层 raw → canonical → derived、记录模式、窗口/到报/去重约定、`OffgridDataset` 与 collate、旧 H6 兼容视图、C0+ 参考适配器、统计与限制） | [DATASET_V1.md](DATASET_V1.md) → 冻结报告 `experiment_logs/2026-12-18_dataset_v1_数据整理与冻结报告.md`（小表 `experiment_logs/dataset_v1_tables/`；服务器产物 `outputs/dataset_v1/`，清单 `freeze/v1.0/dataset_v1.json`） |
| **Dataset V2 怎么用**（C+ 分区与角色、可信日历 + 用途白名单的权限绑定、月构建产物布局、NC 统计与签名加载器、命令与恢复；**状态**：D4.1 完成，R2 校准门禁停止，D5.0–D5.3 未启动） | [DATASET_V2.md](DATASET_V2.md) → 方案 [E](DATASET_V2_PLAN_E.md) / [C+](DATASET_V2_CPLUS_PLAN.md)，报告 [`experiment_logs/2026-12-21_dataset_v2_cplus_方案E数据构建与冻结报告.md`](experiment_logs/2026-12-21_dataset_v2_cplus_方案E数据构建与冻结报告.md)、[`2026-12-20_…审计报告.md`](experiment_logs/2026-12-20_dataset_v2_cplus_数据可用性与扩充成本审计报告.md)（小表 `experiment_logs/dataset_v2_plan_e_tables/`、`dataset_v2_cplus_tables/`；服务器产物 `outputs/dataset_v2_plan_e/`、`outputs/dataset_v2_cplus/`） |
| H6 新增观测选择：A–B 首轮与 B2 补充筛选；Phase C0 双源接入工程验证；Phase C0+ 补充审计（邻居选型、缺档/时间窗、海陆掩码、Meta/Wind 冒烟）与 C1 预注册 | [OBSERVATION_SELECTION_PLAN.md](OBSERVATION_SELECTION_PLAN.md)（研究端计划，e888f20 → B2 @ e2ef36b → C0 @ 2b027a6 → C0+ @ c8f69b1）→ 首轮 `experiment_logs/2026-12-16_obs_selection_h6_PhaseAB_审计与筛选报告.md`、B2 `…_B2_复核报告.md`、C0 `…_C0_工程验证报告.md`（含勘误）、C0+ `…_C0+_补充审计报告.md`、C1 预注册 `…_PhaseC1_预注册协议.md`（小表 `obs_selection_h6_tables/`、`…_b2_tables/`、`…_c0_tables/`、`…_c0plus_tables/`） |
| 时间窗口 / 历史 METAR（M1/L6/H6）的正式结果与下一步 | `experiment_logs/2026-12-16_obs_time_pilot_PhaseD-METAR_结果报告.md`（预注册 `2026-12-13_obs_time_pilot_M1L6H6_预注册协议.md`） |
| 多源观测（METAR 逐小时历史、探空）与时间窗口的数据审计、小样本实现与下一步 | `experiment_logs/2026-12-13_obs_time_pilot_多源观测与时间窗口_审计与实现记录.md`（计划 `offgrid-da_Multisource_Temporal_Plan.md`；汇总 `outputs/obs_time_pilot/summary/summary.md`） |
| 合成观测诊断的最终结论是什么 | `experiment_logs/2026-11-18_合成观测诊断Round1_最终报告.md` |
| AIFS 背景替换线的结论与核验 | `experiment_logs/2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md`；逐项核验 `experiment_logs/2026-12-02_single_da_12_AIFS单周期同化结果复盘.md` |
| 做了哪些实验、为什么做、结论是什么 | `EXPERIMENT_REGISTRY.md`（叙事总册，按阶段）|
| 实验目录/命名/权重依赖速查 | `EXPERIMENTS.md`（表格索引）|
| 当前实现到哪一步了 | `IMPLEMENTATION_STATUS.md`（能力地图 + 核心数字）|
| 已知的坑 | `KNOWN_ISSUES.md`（含观测 ID 映射、MSLP 长尾等新条目）|
| **AI4DA 核心分析/预报评估指标** | [AI4DA_EVALUATION_METRICS.md](AI4DA_EVALUATION_METRICS.md)（WeatherBench 2 风格七类物理 RMSE、WS10/WV850 公式、REAL/META/NC 归因及预报价值；J 保留作内部/原预注册指标） |
| **调试设备规则（GPU 代码只在 GPU 2/3 调试，不在 CPU）、科学一致性检查与正式实验门禁** | [SCIENTIFIC_CONSISTENCY_CHECK.md](SCIENTIFIC_CONSISTENCY_CHECK.md)（Skill `.opencode/skills/scientific-consistency-check/`；账本 `configs/consistency_ledger.yaml`；门禁 `scripts/consistency_check.py`；规则见 `AGENTS.md`） |
| 仓库长期规则（日志归档、最低记录字段） | 根目录 `AGENTS.md` |

## 主题文档（规范 / 协议 / 接口，留在本目录）

| 文档 | 内容 | 状态 |
|---|---|---|
| `DATA_AUDIT.md` | 三数据源结构/网格/QC 审计（2026-10-26）| 有效（含历史口径注记）|
| `DATA_SPEC.md` | 样本管线规范、网格与指标约定 | 部分历史（有效部分已标注）|
| `VARIABLE_MAPPING.md` | 变量/网格映射 | 有效 |
| `BASELINE_PROTOCOL.md` | Baseline 0 定义与指标口径 | 已更新（背景=冻结 ArchesWeather）|
| `FORECAST_INTERFACE.md` | 预报契约接口（DA 管线消费预报的方式）| 有效 |
| `P3_PROTOCOL_FREEZE.md` | single_da_12（AIFS 背景）冻结协议（2026-11-15）| 冻结 |
| `TRADITIONAL_DA_V1.md` | 传统 DA 对比技术报告（**脚本生成**，`scripts/traditional_da/make_report.py` 固定写入此路径，勿搬动）| 有效 |
| `MIGRATION_GUIDE.md` | 新机重建流程 | 有效 |
| `NORMS_V2_REPIN_NOTE.md` | 归一化统计 v2-regen 版本记录 | 有效 |
| `SCIENTIFIC_CONSISTENCY_CHECK.md` | 科学一致性检查：Skill 程序、账本、门禁脚本、记录与约束力（规则在 `AGENTS.md`）| 持续维护 |
| `IMPLEMENTATION_STATUS.md` / `KNOWN_ISSUES.md` | 能力地图 / 已知问题 | 持续维护 |
| `EXPERIMENT_REGISTRY.md` / `EXPERIMENTS.md` | 叙事总册 / 目录索引 | 持续维护 |
| `renames.json` | outputs 目录新旧名映射（2026-11-03）| 有效 |

## 实验日志与报告（`experiment_logs/`）

全部条目见 `experiment_logs/README.md`。要点：文件名 `YYYY-MM-DD_<实验ID或主题>_<记录类型>.md`；原 `single_da_*.md`、`cycling_full82_*.md`、`EXPERIMENT_LOG.md`、`SYNTH_OBS_ROUND1_FINAL.md`、`TRADITIONAL_DA_V1_SUMMARY.md`、`AIFS_BACKGROUND_REPLACEMENT_FINAL.md` 以及 outputs 内的人工报告（Single_DA 综合报告、Cycling_DA 首轮分析、S2 四臂结论、EVAL_BUG_NOTE、S6 2022 报告）已迁入；旧路径留有指引。脚本生成的 `outputs/**/report.md` 留在运行目录，由索引链接。
