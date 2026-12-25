# OffGrid-DA

Background-Aware Off-Grid Observation Assimilation with WeatherBench 2
(Pangu forecasts + ERA5 analyses + MADIS METAR station observations).

Residual single-cycle DA: `analysis = background + Δθ(background, off-grid observations)`.

## Status (2026-12-20 更新：Phase 1A 完成 + 1A.1 复核 + 1A.2 过拟合调查完成；原为 2026-12-18 Dataset V1 冻结快照)

- ✅ **Phase 1A 四种静态背景订正网络选择完成（2026-12-19 启动 → 2026-12-20 03:19；停止于 Phase 1A，未进入观测更新网络）**：按预注册计划 `2a3af4b`（预注册提交 `ccc056c`）实现 T（Tiny CNN+静态）/ S（Small CNN+静态）/ A（ArchesWeather-style）/ P（Aurora-style），Dataset V1 只读适配器 + 逐位校验缓存，历史 Tiny NC30 锚点经新路径复现 0.811382 / 0.374729 K。**s42（2021 全年）：A 0.799623 / 0.371725 K < S 0.801752 / 0.373383 < T 0.806702 / 0.372563 < P 0.809030 / 0.374919，四臂均优于历史 Tiny NC30（0.811382）**；入围 A、S；s43 A 0.799923 / S 0.802232；两种子 r = +0.277 %（7 日循环块 bootstrap 95 % [+0.233, +0.323] %）→ 规则推荐 **A 为候选**，但 10 m u/v 风组 A 劣于 S 1.08–1.09 % 触发复核标记，**暂不冻结、默认 NC 未覆盖**。A/P 在统一 30 轮配方下早期最佳、后期过拟合（A 末轮比最佳差 1.7 %）。≈ 13.0 GPU·h，只用 GPU 2/3。见 `docs/experiment_logs/2026-12-20_phase1a_nc_selection_结果报告.md`、`…_运行记录.md`、`…_预注册记录.md`。
- ✅ **Phase 1A.1 复核完成（2026-12-20；计划 `ce9b9ac`；停止，未进入 Phase 1B）**：F1 复算与原决策逐位相同、配对安全与签名链一致；F2 勘误（A s42 末轮 T2M 0.396178 K、S s43 末轮 0.803546、历史 NC30 s43 最佳轮 29、组指标语义为贡献平方根）；F3 四个 best.pt 两次重载 48 周期逐位相同且与历史 SSE 逐位相同；F4 1,460 周期时间对齐 0 失败、1,460 背景 sha 全匹配、00Z+12Z 占净改善 99.29 %；F5 地下层掩码（0.25° ps 经数据集自身重映射）后 r = +0.267 % [+0.226, +0.310]，A 优势 95.9 % 与地下格点无关；F6 风退化 U10 +1.078 % / V10 +1.089 % 主要来自 06Z/18Z 海上（84–86 % 海洋、72 % 06Z/18Z），A 两分量仍优于背景 11 %。**F7 条件全部满足 → A 两种子登记为研究候选（SHA 封存）、S 为对照；`needs_manual_review` 永久保留，默认 NC 未覆盖。** 310 测试通过。见 `docs/experiment_logs/2026-12-20_phase1a_1_nc_audit_修复与复核报告.md`。
- ✅ **Phase 1A.2 完成（2026-12-20；计划 `e9c8985`；停止，未训练、未进入 Phase 1B）**：R1–R4 修复并验证——比较方向按模型名固定（锚点与未舍入值差 0.0，S 获胜时禁止登记 A 已证），F5/F6 恢复与正常结束共用统计函数且去元数据后一致，分层与风场归因自动生成（海洋×06Z+18Z 矢量 62.43 %），**原决定不变**。D1 核实 10 篇文献；D2 排除实现异常，同 checkpoint 重放显示 A 的泛化差距增长 ≈ 4× S（训练误差同样下降），全年退化集中于 T2M/MSLP/Z、地面层、陆地/高地、00Z/12Z（即 A 优势所在），权重 L2 +8–10 %；D3 patience-3 早停恢复登记权重且无过早停止；D4 推荐 EMA + 15 轮余弦（2.2 GPU·h）与 DropPath（4.4 GPU·h）单因素 s42 筛选，零训练的 checkpoint 平均代理已显示 A −0.30 … −0.36 % 潜力。见 `docs/experiment_logs/2026-12-20_phase1a_2_nc_fix_overfit_修复与过拟合调查报告.md`。
- ✅ **Dataset V1.0.1 修订与 HDD 迁移（2026-12-18，P0–P5）**：修复派生缓存跨配置复用（单源/三源/严格模式签名隔离）；查明 2020-10-22 起漂流浮标骤减为 NNJA 报文族变更 + 解码器缺陷（只读粗位置、不认 `IOB*`），修复并全量重建后浮标记录 ×9；负到报延迟与 1000–1050 hPa 钳制显式标注；19 项 102.9 GiB 数据逐文件校验迁入 HDD、逻辑入口不变、运行时设备守卫，布局实测后**全部留 HDD**，NVMe 净释放 103.0 GiB；v1.0 分片归档于 `_versions/v1.0/`。`v1.0.1` **FROZEN**。见 `docs/experiment_logs/2026-12-18_dataset_v1_修订与存储迁移复核报告.md`。
- ✅ **Dataset V1 冻结（2026-12-18，Phase 0 Final D0–D8）**：按计划 `03c1ccd` 把 METAR H6 + ACARS + 漂流浮标 2018–2022 全量整理为模型无关的三层数据集（raw NNJA 116.48 GiB → canonical 21.1 GiB → 每周期视图），统一 `t−6h < obs ≤ t` / 到报 `≤ t+30 min` / 稳定键去重；静态 8 通道、观测算子、版本化统计、`OffgridDataset` 加载接口；**H6 生产 token 逐位复现、冻结权重前向差 0.0**；修正 C0/C0+ 掩码浮标平台合并的数据损失（浮标 token +17.6 %）；239 测试过；aircar 档案缺档显式标记（191/7,304 周期）；2023 封存只做完整性检查。`v1.0` **FROZEN**，未训练、未做预报。见 `docs/DATASET_V1.md`、`docs/experiment_logs/2026-12-18_dataset_v1_数据整理与冻结报告.md`。
- ✅ **obs_selection_h6 Phase C0+ 补充审计完成、C1 预注册冻结（2026-12-18）**：按计划 `c8f69b1` §C0+ 完成正式训练前的最后审计（只用 GPU 2/3、tmux；外部下载 551 MiB / 1 GiB；未训练）。**修正 C0 数据问题**：NNJA 同名文件只覆盖 obs ≈ t−3h15…t，读取范围改为 t−6h + t 后 token 中位 A 11,907 → 19,304、D 2,136 → 4,179（C0 报告已加勘误，含作废的 250 hPa 风 RMSE 列）。**邻居策略**：A 最近邻 **K48**（层保留率 +11.3 pt、200–300 hPa 风覆盖 +3.1 pt、单步 +3–4%）、D 最近邻 **K24**（未入选 token 40.6% → 13.7%、覆盖不降、+0.8%）；气压分层超成本限未采用。**缺档**：aircar 2021 年 32 周期（7–10 月各 25/26 日）、2022 00Z 31 天（3/22 + 4 月整月），相邻文件仅部分恢复 2 周期，两个月 > 5% 待决。掩码 ERA5 lsm<0.5（71.3% 面积）。8 臂冒烟全过、恢复 1.9e-6、双卡互不拖慢、227 测试过。预算：14 次 ≈239 GPU·h，两卡 ≈ 5.0 天。**C1 未启动**，待研究端裁决缺档月处理与窗口下界约定。见 `docs/experiment_logs/2026-12-18_obs_selection_h6_C0+_补充审计报告.md`、`…_PhaseC1_预注册协议.md`。
- ✅ **obs_selection_h6 Phase C0 工程验证完成（2026-12-17）**：按计划 `2b027a6` §C 把 **ACARS（A）与漂流浮标（D）** 接入 H6（SYNOP 暂停）。两源各为 H6 上独立半径/邻居配额（1000 km / 12）、独立开关、可数值屏蔽（Meta / Wind）的支路，METAR 80 邻居、骨干、损失与配方不变；**全关时 H6 checkpoint 严格加载并在真实样本逐位复现**；A / D / AD 在真实批次完成 256 步冒烟、保存恢复与逐周期评估，各源梯度非零、数值扰动改变分析场、Meta 对原值逐位不敏感；新增测试 16 项、全套 224 过（12-18 补验档案缺档/解码失败加载、非有限 token、H6 s43 复现）。漏斗（2020 中位）：A 84,497 报 → 11,907 token（IALT 标准大气，73% 巡航）；D 17,608 → 2,136 token（T / MSLP；**风默认屏蔽**——TIWM 8/12 未文档化）；有邻居面积 34% / 33%，预算 12 的截断率 55% / 33%。单步 vs H6：A +15.1% / D +11.1% / AD +27.1%；30 epoch ≈ 15–17 h/次；**C1 14 次 ≈ 225 GPU·h，2 卡 ≈ 4.7 天**；全量下载 116.55 GiB。C1 预注册草案待研究端冻结海陆掩码 / ACARS 覆盖定义 / 缺档规则。无新下载、无正式训练。两次 GPU 越界（瞬时 3 卡、占用 GPU 0）已记录；"最多 2 卡、GPU 0/1 留给他用户"与"长作业必须在 tmux 中运行"已写入 `AGENTS.md`；并行冒烟路径已在 tmux 中以 GPU 2+3 补验。见 `docs/experiment_logs/2026-12-17_obs_selection_h6_C0_工程验证报告.md`。
- ✅ **obs_selection_h6 B2 补充筛选完成（2026-12-17）**：按计划 e2ef36b §B2 复核飞机资料并补齐 S1/S2/S5/S6/S3 调查。**S4 Aircraft 通过 B2.4 门槛**（时刻/许可可核实、去重与高度核验、四季 36 个独立验证日期、风矢量相对 meta 全年改善 u +1.42% / v +1.65% 且四季同向；固定 250 hPa 网格有覆盖格点 +1.0%；温度给定风后 +0.6%）→ 推荐进入 Phase C（6 次训练 ≈ 100 GPU·h，未启动）；单流独立代理显示 ACARS 单独已给出几乎全部增益（合并无显著增量），默认 ACARS 单流、AMDAR 低成本备选。S1 浮标（漂流浮标风 +0.7–0.9%）与 S2 SYNOP 新站（T2M +1.2%，新增 7.6k 站/周期）列为第 2/3 顺位条件入围；S5 仍无接收时刻证据（仅回顾）；S6 的 NNJA-AI 低成本 Parquet 不覆盖 2018–2022（待定）；S3/S3q 逐层时间不可证。B2 新增下载 2.74 GiB / 4 GiB（独立账本，首轮只读）。无训练/无 AIFS 起报；9 项新测试。见 `docs/experiment_logs/2026-12-17_obs_selection_h6_B2_复核报告.md`。
- ✅ **obs_selection_h6 Phase A–B 首轮完成（2026-12-16）**：按研究端计划 `docs/OBSERVATION_SELECTION_PLAN.md`（e888f20）审计四类新增观测并冻结名单。NNJA 清单 2018–2022（仅列表）+ 真实小样本解码（新增下载 2,042.8 MiB / 2 GiB）。结论：**S4 Aircraft 入围**（逐报接收时刻可验证、公开、五年原始 106 GiB；代理风 +1.0–2.6%）；S3q 探空湿度零新增下载、随 S3 条件入围（q@700 代理 +6.3%，严格组每周期 3–16 条）；**S5 ASCAT 原始 BUFR 无接收时刻→仅回顾组**（300 km 覆盖 84–87% 为 H6 未覆盖海洋，探索候选）；**S6 AMV 可用性/最后影像可验证、覆盖最广（新增面积 42%）但五年原始 1.75 TiB + 解码 1,715 CPU·h → 待定**；V 类（V2/V3/V4 ≤0.45%）空缺。`ascatt` 为土壤湿度产品、`amv/merged` 仅到 2019、NNJA prepbufr 仅含飞机+GOES 子集。无训练/无 AIFS 起报；13 项新测试、全套 199 过。见 `docs/experiment_logs/2026-12-16_obs_selection_h6_PhaseAB_审计与筛选报告.md`。
- ✅ **obs_time_pilot Phase D-METAR 完成（2026-12-16）**：M1（1 h）/ L6（6 h 最新）/ H6（6 h 逐小时序列）× Tiny × 两种子匹配重训。2021 score 0.808836 → 0.806665 → 0.805628；T2M G_coverage +0.0033 K、G_history +0.0016 K、G_total +0.0049 K（≈ DA−NC 边际的 3.5 倍）；历史收益由温度序列承载而非风（预注册假设被否定）；高空 Z/T 有间接改善。METAR 逐小时数据 2018–2022 补齐并建新缓存；历史探空审计与 AIFS 写回检查并行完成。见 `docs/experiment_logs/2026-12-16_obs_time_pilot_PhaseD-METAR_结果报告.md`。
- ✅ **Step 8.5 Tiny 四臂完成（2026-12-14）**：NC30 0.811526 / DA30 0.808628（两种子，2021）；延长训练使 DA 相对 NC 的地面边际收益收缩 15–25%、高空不收缩；Small/Base/D 未启动。见 Step 8.5 结果报告 §7.3–7.4。

- 🔬 **多源观测与时间窗口 pilot（obs_time_pilot，Phase A–C 审计，2026-12-13）**：统一基线表证实 NC 30 epoch 的收益遍及 82 通道，且在 2021-00Z 子集 T2M 已超历史 DA（0.347165 vs 0.347864）；METAR 逐小时历史支持 1–24 h 窗口（W=6 最新对 +9%，延迟 p50 7 min）；NNJA adpupa 探空带可验证到报时间但严格组每周期仅 6–24 条廓线；L6/H6/探空模块与五臂冒烟通过（Tiny H6R 单步 +15.5%）。D 阶段重训待立项。见 `docs/experiment_logs/2026-12-13_obs_time_pilot_多源观测与时间窗口_审计与实现记录.md`。

- ✅ **留在 1.5°，数据重备完成并通过验收（2026-12-12 21:24）**：用户决定后续实验继续在 1.5°（res025 另立一线、暂不启动），
  先备齐数据、**不启动训练**（下一个实验待用户决定）。`scripts/prepare_data_1p5.sh`（systemd 用户服务）重备了六项：
  era5_240 2017–2023、ArchesWeather T2M 两族、AIFS 输入与背景 2018–2022、legacy 采样缓存、METAR token。
  这台机器是共用的，重备带资源硬上限：下载经限速代理 ≤ 50 MiB/s、内存 ≤ 109 GiB（全机一半）且禁 swap、
  CPU 绑在 64 个核上、数据落 HDD 阵列；实际经代理下行 5.86 TiB，约 40 小时。
  验收：对账 6/6（era5_240 28 片字节数等于入库快照、T2M 数值锚点 0.441409 K 与旧机一致、AIFS 输入/背景/组装集 5844、
  legacy 采样缓存、token 7304）；用随迁权重复算的 2021/2022 评估，T2M、U10 与综合评分 4 位小数复现。
  注意：旧机的训练臂不能 `--resume`（T2M 两族不逐位一致，数据集签名变了）；用随迁权重做评估不受影响。
  见 `docs/experiment_logs/2026-12-11_1p5数据重备_运行记录.md`。

- 📦 **ArchesWeather 线整线归档（2026-12-06）**：AIFS 已验证更优（P2 配对 2021 全年 T2M 0.4298 vs 0.4414，81/82 通道），
  后续只在 AIFS 线展开。复现工作区、冻结包、背景家族、single_da_00–11、cycling 全系列、step2–5、traditional_da_v1
  的证据与权重原位保留，不再重生成其背景；三项依赖测试标记 skip（套件 181 过 / 3 跳过）。
  见 `docs/experiment_logs/2026-12-06_ArchesWeather线_归档记录.md`。AIFS 链对它的唯一数据耦合（`run_aifs_background.py`
  的网格参照 `REF_NPZ`）已同日解耦并验证逐位等价。**2026-12-11 更正**：`bg_t2m_train_2018_2020`、`bg_t2m_val_2021`
  两族仍须重生成——da_12 的数据集以它们为索引并据此建采样缓存；见
  `docs/experiment_logs/2026-12-11_ArchesWeather归档范围更正_da12活依赖_复核记录.md`。
- 🔬 **0.25° 可行性调研 + 试点 res025（2026-12-06）**：数据侧 ERA5 / Pangu / IFS HRES 的 0.25° 均现成（ArchesWeather 无）；
  试点复刻 2020-01 审计（62 周期），控制组逐项复现归档，0.25° 使站点创新 std **2.493 → 2.264 K（−9.2%）**、62/62 周期下降、
  块平均对照确认归因；但当前模型在 721×1440 上单步 ×45–80、显存 ×29–32。定性为新实验线而非迁移，启动待定；在此之前
  1.5° 数据重备暂缓。见 `docs/experiment_logs/2026-12-06_res025_可行性调研与试点_记录.md`。
  （2026-12-11：用户决定留在 1.5°；数据重备已于 2026-12-12 完成并通过验收，见上一条。）
- ✅ Round 1 合成观测诊断收官：`docs/experiment_logs/2026-11-18_合成观测诊断Round1_最终报告.md`（注：README 原记"k≈0.95 闭合"已由该报告 2026-11-15 更正为 k≈0.78–0.83）
- ✅ 结构实验 single_da_11 双种子闭环：近场增益兑现率 57%→96–100%
- ✅ AIFS 背景替换线 **P0–P4 全链完成（2026-11-19）**：P2 全年终章 1458 配对时次 T2M 0.4298 vs Arches 0.4414（ratio 0.974，81/82 通道 AIFS 胜）；P3 formal 4 臂（DA/NC × s42/s43）完成，DA 0.3759/0.3761、NC 0.3777/0.3777（2021，1460 周期），观测边际 DA−NC 0.0018 K；2022 独立确认（仅 00Z/365）DA 0.3490/0.3492。原记"2021 抽取暂停于 58%"已过时（抽取 2026-11-15 完成）。最终报告 `docs/experiment_logs/2026-11-19_single_da_12_AIFS背景替换线P0-P4_最终报告.md`；逐项核验 `docs/experiment_logs/2026-12-02_single_da_12_AIFS单周期同化结果复盘.md`
- ✅ da_12 观测边际跨年复核 **step7_nc_gain_da12（2026-12-02）**：每日 00Z/365 匹配 NC，Δ = RMSE(NC) − RMSE(DA) 2022 **0.00234 K**（NC 的 0.665%，95% [0.00204, 0.00268]）、2021 0.00242 K（0.691%，[0.00210, 0.00277]）；两种子各自为正；收益 86%/79% 来自 <300 km 桶。报告 `docs/experiment_logs/2026-12-02_single_da_12_NC匹配与跨年观测增益_结果报告.md`。82 通道补充（同日）：76/82 通道改善、退化仅限 50–100 hPa 的 v@50/w@50/w@100（≤0.04%），报告 `docs/experiment_logs/2026-12-02_step7补充_82通道观测收益_结果报告.md`
- ✅ 留出站实测验证 + 露点屏蔽消融 **step8_heldout_station_td_mask_da12（2026-12-02）**：以留出站自己的 METAR 为参考（2022 365 × 00Z，322,194 条），DA 优于 NC **G = 0.0095 K**（NC 的 0.41%，95% [0.0077, 0.0114]）；屏蔽露点后 DA 劣于 NC（C = 0.0155 K；格点 −0.0131）→ 推理期依赖露点；92% 收益来自 <100 km。报告 `docs/experiment_logs/2026-12-02_step8_留出站实测验证与露点屏蔽消融_结果报告.md`
- ✅ 传统 DA 对比 traditional_da_v1 完成（2026-11-16）：`docs/experiment_logs/2026-11-16_traditional_da_v1_传统DA对比_汇总报告.md`
- ⏳ 未做：匹配 NC/DA 的 AIFS +6 h 起报实验（Step 8 判读指向）、训练期露点消融（四变量 vs 五变量匹配重训）、AIFS 版分析场写回预报/循环、AIFS × da_11 交叉、2022 四相位全年（见注册表待办）
- 按日期浏览全部实验：`docs/experiment_logs/README.md`｜叙事总册：`docs/EXPERIMENT_REGISTRY.md`｜迁移：`docs/MIGRATION_GUIDE.md`（2026-12-03 第二版；迁移就绪状态见日志索引首行）｜仓库规则：`AGENTS.md`

## Setup

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
# or with the existing environment:
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -e ".[dev]"
```

## Usage

**Working rules (2026-12-26)** — see `AGENTS.md`: debug GPU code **only on an idle GPU 2/3, never on the CPU** (a CPU run of GPU code is not a debugging step and not evidence); before a **formal** training / evaluation / data build, run the scientific-consistency gate `python scripts/consistency_check.py` and launch through `scripts/launch_guarded.py` (GPU debugging itself needs no record); long jobs run in tmux; GPU 0/1 are reserved for other users.

```bash
# Phase 0: audit the three WeatherBench2 sources (live reads, cached)
python scripts/audit_data.py

# Phase 1: build minimal-window samples, statistics and normalization
python scripts/prepare_data.py

# Phase 1: figures (6 panels for 3 random cycles, station split, histograms)
python scripts/visualize.py 3

# Train-only normalization and the identity baseline
python scripts/prepare_train_norms.py
python scripts/evaluate_baseline0.py --split minimal

# Tests (network required for real-data tests)
pytest tests/
```

```python
from offgrid_da.data.dataset import SingleCycleDADataset
from offgrid_da.data.collate import single_cycle_collate

dataset = SingleCycleDADataset(split="train", require_normalization=True)
sample = dataset[0]      # physical and normalized grids [1,121,240], sparse station records
batch = single_cycle_collate([dataset[0], dataset[1]])
```

## Layout

```
configs/     data / model / train / experiment YAML
src/offgrid_da/
  data/      forecast, analysis, metar, qc, observations, alignment,
             stations, dataset, collate, variables
  models/    (Phase 2) encoders, sparse cross-attention, decoder
  evaluation/ Baseline 0 and fixed area-weighted grid metrics
  ...        baselines / losses / evaluation / utils
scripts/     audit_data, prepare_data, visualize, train (Phase 3), evaluate
tests/       74 tests incl. real-data schema, time alignment, QC, leakage
docs/        DATA_AUDIT, DATA_SPEC, VARIABLE_MAPPING, status & logs
outputs/     data_audit figures & CSVs, cache
```

## Data

All public GCS (anonymous): `gs://weatherbench2/datasets/{pangu,era5,metar}/…`
— exact paths in `configs/data/wb2_metar.yaml`.


## Training sample pipeline

The configured 2018-2020 interval yields 4,383 samples, one at every available six-hour ERA5 valid time. For each valid time, the index selects the shortest available Pangu forecast from a 00/12 UTC initialization (6h or 12h lead). The dataset indexes cycles and reads each sample on demand; it does not copy all source grids into a second serialized store. Each sample keeps physical-unit background and ERA5 reference fields, and adds normalized copies using the frozen training statistics. Context METAR records are model inputs; held-out records are collated separately for station-space checks. The effective T2M observation error combines the 1.0 K instrument assumption and 2.5 K representativeness floor in quadrature (2.69 K total).
