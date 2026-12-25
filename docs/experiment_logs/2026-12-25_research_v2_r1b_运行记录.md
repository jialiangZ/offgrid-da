# research_v2_r1b ｜ 运行记录（三源真实观测增量学习与归因，R1b）

| 项 | 值 |
|---|---|
| 实验 ID | `research_v2_r1b`（续接 `research_v2_r0_r1a` 的 R0 / R1a / R1a.4；本轮独立根） |
| 执行计划 | [`docs/RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md`](../RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md) @ `94ed52b67bdb85b8fefbc8419f8f0ae580491420`（内容 sha `ec4f0795…`）；研究端基准 `a193915`；交付 SHA `a1d839ec43aa885f2e2f286ef7d598ffc8479fe2`（索引提交） |
| 记录日期 / 运行区间 | **2026-12-25**（CST 02:15 起）；UTC 运行 ID `20261225T182136Z` |
| 同步 | `git status -sb` 干净、HEAD `a193915` 落后 2 → `git pull --ff-only` → `a1d839e`（= 用户给定交付 SHA；AGENTS.md 无变化；无 tmux、无 STOP/BLOCKED、GPU 0/1 为他人占用、GPU 2/3 空闲） |
| 运行根 | HDD `/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b/20261225T182136Z/`（逻辑 `outputs/research_v2_r1b/20261225T182136Z/`；realpath / 设备守卫通过；独立于 D5 与前轮根 `20261223T144428Z` / `20261224T131854Z`，二者只读） |
| 固定底座 | A0 EMA best：s42 `8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3` / s43 `5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990`（4,209,880 参数、255 张量 float32、step 73,060；base-state sha `15e45e39…` / `537ec672…`；加载 EMA 而非 RAW；eval/no_grad、参数与 buffer SHA 不变） |
| 数据 | da_train 2018–2020 4,384（U 训练 + 观测标准化）；validation 2021 1,460（校验/选模/评价；留出 METAR 1,137 站独立评分）；2008–2017 仅已发布 NC 统计只读；2022/2023 仅元数据；2024–2025 不访问。背景 AIFS-single-1.1 +6h（ckpt `6acedcd2…`，N320→0.25°→7×7 box→1.5°），V1.0.1 组装清单 5,844 周期；参考 ERA5 1.5°（WB2 分片）；十年冻结 state_stats `f5c5902a…` / loss_weights `78468c70…`；静态 8 字段 `42db6378…`（Phase1A 标准化） |
| 观测 | 仅 V1.0.1 三源：METAR H6（context 站×变量，6 小时槽，别名 7 组剔除）、ACARS（`c0_track_10min_50hpa_cap24` 抽稀，T/u/v，p_hpa 与气压来源标记）、Drifter（T/MSLP，风屏蔽）；窗口 t−6h < obs ≤ t、到报 ≤ t+30 min、V1 去重；缺档状态 ok / partial_archive / archive_missing / empty / decode_failed 保留，显式空块 |
| 设备 / 并行 | 仅 GPU 2/3（UUID 钉卡、进程内 cuda:0、确定性核）；B1/B2 两卡各一任务；B3 同 seed REAL/META 配对并行于 GPU 2/3，s42 对 → s43 对 |
| 预算 | 独立 R1b ≤ 36 GPU·h（B0/B1/B2 审计、冒烟、profile、验证、失败重试均计入）；CPU ≤ 4 worker/任务（≤ 8）；MemoryHigh ≤ 48 GiB；HDD 新增峰值 ≤ 35 GiB（LRU 缓存 ≤ 12 GiB 计入）；NVMe 0；外部下载 0；HDD 共享基准 ≈ 50 MiB/s（并行时每进程 25 MiB/s） |
| 状态 | 见 §8（按阶段更新） |

## 1. B0 ｜ 同步、预注册与硬门槛（02:15 → 02:24 CST，无数值读取，GPU 0 h）

- 同步：仅快进 `a193915 → a1d839e`；远端可读；AGENTS.md / index / 计划核对一致。
- 版本审计（复用 R0.0 `version_audit`，数值打开守卫 0 次）：READY_FOR_D5 `1b6ffde3…`、流水线 `772b4ae0…`、NC_READY `c4674374…`、120 月清单 sha 与 14,612 ID 一致、state_stats / loss_weights 冻结 sha 一致、2023 封存链（SEALED `bbdf609c…`、后继证书 `c6e501d6…`、CURRENT、OPEN 不存在、permit sealed）全部不变，无 D5 进程。
- 底座：A0 s42/s43 best.pt sha 与计划一致，合同逐项通过（见上表）。
- R1b 用途门禁（真实根、opener 守卫，`scripts/research_v2_r1b_prereg.py`）：**294/294 通过、opener 0**——2022/2023/2024+/2030 在任何日历/路径/IO 前拒绝（137 SealedYearError）；旧用途（`research_nc_fit` 等 13 个）PurposeError（14）；2008–2017 在三个数值用途下 RoleError；2021 不得进 fit、2018–2020 不得进 eval（129 RoleError 含跨用途 kind、held-out 用途只放 METAR 视图、frame/constants/aifs_checkpoint/derived 伪 kind、伪造 Bound 的 purpose/role/2022 id）；畸形/非日历/错相位/越界 id PathError（9）；held Bound 的清单变更 → StaleCacheError 先于打开；无发布 sha → StaleCacheError；训练批次守卫（验证项、eval_only 标记、held-out 块、eval 绑定）EvalOnlyError（4）。
- 签名 join（仅 stat）：da_train 4,384（ids sha `33eac405f50d14a82acdd3fe12ce7019f39343e5e7d69ceb505af3665fae89c3`）与 validation 1,460（`c1332b305e318d2528b76ee7bcdddc516479e1e12f5c80b1d115dbfb67cd6cc3`）= 5,844；V1.0.1 冻结 split sha（`v1:` 格式）一致；背景 5,844 件 sha 齐全且在盘；ERA5 分片 16 件在盘（2018–2021 × 4 相位）；三源视图 5,844 × 3 件在盘且 sha 齐全；V1.0.1 FROZEN 签名（METAR `52f9c834…`、cycle_view `7c9ddd23…`、静态 `42db6378…`）、别名 7 组、站划分 4,748 context / 1,137 held-out、2021 aircraft 1,424 ok / 8 partial / 28 missing 与计划逐项一致。
- 统计 ID：288（2018–2020 各月 5/20 日 × 4 相位，sha `b2cb39d87de381bccb592b08e825917a267858ea12a10aecf0374cc0391ed9f7`）。
- 资源快照：loadavg（他人）、可用内存 201 GiB、HDD 可用 22.6 TiB、NVMe 2.5 TiB、GPU 2/3 空闲（0/1 各 ~90 GiB 占用为他人任务）。
- `prereg/protocol.json`（sha `c2ba6a80266a535f03d514a5bf58b3152c50dce79df4e7988e7088e5c52b09a7`）、`version_scope.json` 先于任何新增数值写入；状态 `B0_PREREGISTERED`；提交 `0bf788f`（推送）。
- 工程记录：预注册脚本在通过前有 5 处实现级修正（statvfs 属性名、`C.OUT` 引用、`v1_manifest` 默认值、两项测试期望写法），均在数值读取前、不改科学合同；state.json 历史中保留 2 次 `B0_BLOCKED`。

## 2. B1 ｜ 三源共同数据合同与读取门禁（02:41 → 03:08 CST，GPU 0.063 h）

**读取接口**（`src/offgrid_da/research_v2/r1b/{binding,obs,data}.py`）：新用途 `r1b_fit`（da_train：background + era5 + 三源 context 视图）、`r1b_eval_context`（validation，同五类，eval_only）、`r1b_eval_heldout`（validation 仅 METAR 视图、仅 role=1 记录，评分进程专用）、`r1b_metadata`；拒绝顺序：年份封存门（仅凭 id）→ 用途 → kind → 日历角色/年份 → 规范路径 → 发布 sha → 打开前（常规文件、realpath 在授权根、非符号链接）→ 守卫打开 → 打开后（内容 sha、嵌入有效时刻、视图规则签名/窗口/到报、ERA5 时间轴 + 分片 sha 每运行一次）。每件背景/视图每次打开均校验内容 sha；ERA5 分片 sha 绑定 (bytes, mtime)。旧 `ResearchBinding` 白名单/签名代码未改动；r1b 源码不导入 `OffgridDataset`、无 2022/2023 路径字面量（静态扫描）。

**门禁负测试**（真实根、opener 守卫）：**36/36**（构造/用途/年份/跨用途 kind/held-out 伪 kind/批次守卫/伪造 Bound/过期清单/篡改 sha 一次打开后拒绝/V1 根符号链接/无 sha）+ 合成根 pytest 14 项（正例 2 周期 5 次受守卫读取、封存年/NC 年/跨角色/伪造/过期/篡改/符号链接逃逸/根外/metadata 用途）。

**锁定冒烟正例**：8 个 DA train（2018-01-05 / 2020-07-20 各四相位，2.0 s）+ 8 个 2021（2021-01-05 / 2021-07-20 各四相位，1.9 s）全部经签名入口读取（背景 / ERA5 / 三源视图，opener 调用数 = 5×16），背景与目标有限；首个缺档周期 `20180812T12Z`（archive_missing，ACARS 0 token，METAR 17,602 / drifter 5,252）、首个部分缺档 `20180812T06Z`（partial_archive，t−6h 对象 719 行均不在窗内 → 0 token）、2021 `20210725T06Z`（archive_missing）、`20210725T00Z`（partial_archive，t−6h 对象贡献 23,087 token）——状态保留、显式空块、不删周期、不插值。

**留出隔离**：8 个 2021 冒烟周期中 context 站集合与 held-out 站集合**每周期交集为 ∅**（context 3,931–4,087 站、held-out 884–956 站；stations.csv 4,748 / 1,137 全部角色正确）；held-out 项在任何训练/评估批次守卫与 collate 中被拒；held-out 数值读取仅经 `r1b_eval_heldout`。

**ERA5 分片**：16/16 sha 记录——2021 四片复用 R0/R1a.4 验证账本（stat 绑定），2018–2020 十二片**本轮首次记录**（每片 73.7 s ≈ 47 MiB/s；与 availability.csv 的文件名/时间数 365/366、时间轴、网格、层级交叉核对；不作为历史 provenance 证明）。

**2018–2021 源可用率**（发布清单元数据，`source_availability_2018_2021.csv`）：METAR 与 drifter 5,844/5,844 ok；aircraft 2018 1,451 ok / 6 partial / 3 missing、2019 1,460 / 0 / 0、2020 1,441 / 16 / 7、2021 1,424 / 8 / 28；> 5 % 缺档月 20 个（train 2018–2020 多数 + 2021-07～10）；2021 ACARS 共同完整子集 1,460 全部 METAR+drifter 可用，分层仅作敏感性，主比较为完整 1,460。严格视图记录中位数（抽稀前）：METAR ≈ 17.5–17.8K context 站×变量、aircraft 2018 148K / 2019 159K / 2020 63K / 2021 90K、drifter 4.9–10.8K。

**观测统计**（GPU 3，288 固定周期 × 2 seed，136 s / 次）：A0 前向 → V1 `state_equiv`（logp、1050 hPa 钳制）→ d = y − H(xc)；float64 按源×变量累计；sha **s42 `f17ca2d67040a1139deb91faf9b4ec93f1911cf5d866cfdf75b41ce8fb89f7f2` / s43 `6e33609d350dfd62138074503ee2a0b56f01293791c6e1cbde39b7571246e17b`**（锁定后训练合同绑定）。y 统计两种子**逐位相同**，d 仅经各自 A0 微小不同。

| 源/变量 | n | y mean | y std | d mean (s42) | d std (s42) | 支持算子 | 平均年龄 h | 负到报 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| metar/T2M | 6,508,494 | 286.021 K | 12.848 | +0.179 | 3.454 K | 是 | 2.58 | 133,180 |
| metar/U10 | 6,270,385 | 0.265 m/s | 3.137 | −0.009 | 2.195 | 是 | 2.58 | 128,804 |
| metar/V10 | 6,270,385 | 0.070 m/s | 3.120 | −0.053 | 2.179 | 是 | 2.58 | 128,804 |
| metar/Td | 6,470,175 | 279.624 K | 11.827 | — | — | **否** | 2.58 | 133,020 |
| metar/MSLP | 2,546,234 | 101,612.4 Pa | 823.8 | +2.11 | 211.4 Pa | 是 | 2.57 | 85 |
| aircraft/T | 10,228,268 | 251.484 K | 26.728 | +0.054 | 1.570 K | 是 | 3.40 | 473 |
| aircraft/U | 10,168,776 | 13.734 m/s | 16.258 | +0.086 | 3.915 | 是 | 3.41 | 474 |
| aircraft/V | 10,168,776 | 0.869 m/s | 12.490 | −0.033 | 4.678 | 是 | 3.41 | 474 |
| drifter/T2M | 1,136,619 | 290.083 K | 8.972 | +0.207 | 2.303 K | 是 | 2.89 | 11,591 |
| drifter/MSLP | 1,322,897 | 101,568.1 Pa | 894.2 | −0.958 | 353.6 Pa | 是 | 2.88 | 11,509 |

零方差 0、空变量仅 `metar/Td/d`（协议规定无算子）、必需支持变量齐全。METAR 历史 6 槽全部计入（年龄 > 0 为异时新息，由年龄显式输入）。Td 数值维两臂置零（仅元数据）。

**状态**：`b1/data_gate.json` → **`B1_DATA_PASS`**（03:08）；提交 `3866b4e`（推送）。工程记录：gates 阶段经 4 次重跑通过（gap 文件后校字段、partial 判据、分片小时解析、`C.OUT` 引用）；stats 阶段一次在产物写毕后因打印语句退出 1 并干净重跑（GPU 计入 2 × 136 s）。

## 3. B2 ｜ 唯一模型方案、工程验收与成本预检（03:10 → 05:30 CST）

**结构**（`src/offgrid_da/research_v2/r1b/model.py`，锁定、本轮不赛架构）：冻结 A0 EMA 的解码特征 F [B,14,61,120,96]（detach）+ xc；每 2×2 patch 一 query（真实格点中心；末纬度行仅真实格点 −90°）= Linear(192→96)(concat(F_surface, mean F₁₄))；K 邻仅由位置决定（球面单位向量点积、分块 ≤256 query、float64、稳定 ID 并列规则，1,000 km 独立半径），METAR K80 / ACARS K48 / Drifter K24；METAR 6 槽 masked 时序编码（槽内 y/d/年龄/延迟/有效 + 槽 one-hot + 变量 one-hot + 位置/地形/有效高度标记，25 维 → 192 → 96，4 头掩码自注意力 + 残差 LN + MLP，有效槽均值）；ACARS（T/u/v 的 y/d/背景等价 + 变量 mask + p 比例 + 气压来源 one-hot + 钳制/地形标记 + 时间/位置，30 维）与 Drifter（18 维）各自 192 → 96；每源 4 头局部交叉注意力 + 每头可学习 r/1000 km 加性偏置（零初始化）、key padding mask、无邻域精确零；三源 concat → Linear(288→96)+GELU × has_any；各地面/压力 token 的共享上下文与 F_l（附加 log-p 位置比例，surface 为 0）concat → surface / upper 各 2 层 MLP 193→192→(4×4 或 6×4)，upper 在 13 层共享；输出 patch 布局严格同 `OutputHeads`；末层零初始化；无邻域 patch 写 delta=0 并逐位返回 NC；全空周期 `where` 逐位返回 NC（含 −0.0）。**参数 385,204**（query 18,528 / metar 98,112 / acars 24,480 / drifter 22,176 / cross 111,756 / fuse 27,744 / heads 82,216）。固定物理比例（年龄/6h、延迟/60min、高度与地形/1000m、冻结 13 层 log-p、单位向量、海陆份额）不拟合；归一化仅用十年 state scale 与 B1 观测统计；H(xc) 以十年尺度归一后作为两臂共同条件输入；Td 数值维两臂置零。

**REAL/META 隔离**：同 seed 两臂参数、初值 SHA、token、邻居索引/mask/距离逐位相同；META 在进编码器前把 y、d、槽历史值全部置零，其余字段（位置、变量、槽、年龄、延迟、有效 mask、平台类别、气压/地形标记、H(xc)）完全相同。

**工程验收**（`scripts/research_v2_r1b_smoke.py`，GPU 2/3 各一 seed，tmux `r1b_b2_s42k` / `r1b_b2_s43k`）：

| 项 | 结果 |
|---|---|
| 零头恒等（16 个锁定冒烟周期 + 2 缺档周期 × 2 seed） | REAL 与 META 的 analysis 逐位 = NC，增量逐位 0 ✓ |
| REAL ≠ META（3 步 SGD 后同权重） | ✓；REAL 对测量数值扰动响应 ✓ |
| META 不变性 | 对任意有限扰动（值 ×7+123、槽历史）**逐位相同** ✓；对 NaN 数值：两臂均在编码器前拒绝（ValueError，数据 STOP）✓ |
| 空周期（已训练头） | 两臂逐位 = NC ✓；共同背景等价 H(xc) 改变则两臂同变（共同条件，非测量）✓ |
| 梯度流 | 步 1–3 后 metar_slot / metar_attn / metar_mlp / acars_enc / drifter_enc / cross.{metar,aircraft,drifter} / query / fuse / heads 梯度和均 > 0（0.001 → 0.27 → 31）✓ |
| 冻结底座 | A0 参数/buffer SHA 不变、requires_grad 全 False ✓ |
| 邻居检索对账 | 分块 KNN（chunk 256 / 7 / 7320）与 numpy 暴力 lexsort（含极点、对日期变更线、相同位置并列）idx/valid 逐位相同、距离 ≤ 1e-9 km ✓；空源与 token 数 < K 的填充 ✓ |
| 算子对账 | torch `Points`（双线性 + log-p + 1050 hPa 钳制）与 `dataset_v1.operator.state_equiv` float64 一致至 1e-12，valid/clamped 逐位相同；float32 路径 ≤ 1e-5 ✓ |
| 确定性 / 重载 / 精确恢复 | 两次启动同输入逐位相同；保存/重载逐位；**40 + 10 == 50**（U、EMA、AdamW 矩逐位相同）✓ × 2 模式 × 2 seed |
| 单元测试 | `tests/test_research_v2_r1b_model.py` 15 项 + `test_research_v2_r1b.py` 14 项全过 |
| 离线回归（GPU 2，`-m 'not slow and not requires_gcs'`） | **210 过 / 0 败 / 0 跳过 / 2 取消选择**：research_v2 19、R1a.4 11、R1b 14+15、Phase1A NC 37、Dataset V1 18+11、D5 plan E v2 33、D5.3b 17、V2 C+ 35（取消选择 = slow/GCS，未运行） |

**基线 A0 重放（完整 2021 1,460）**：NC score s42 **0.9146292425569487**（计划 0.91462924255695，相对差 1.5e-15）/ s43 **0.9144394647229878**（相对差 2.4e-15）；T2M 0.374904055 / 0.374877218 K；逐周期 NC 物理 SSE 与 R1a 记录 `per_cycle_val_selected.jsonl` **逐位相同（max rel diff 0.0，1,460/1,460）**；BG 1.0048160898638465；零头 REAL = META = NC 在**全部 1,460 周期**逐位成立；无一周期三源全空；验证成本 0.129 s/周期（A0 + 两次零头 U，含三源加载，4 worker）。

**邻居覆盖 / 截断**（冒烟周期，K 固定不据 2021 调整）：METAR 有邻 patch 61–64%，平均 24–25 / K80，截断率 17–19%；ACARS 27–48%（2018 密集周期高、2020 低），平均 7–12 / K48，截断 9–15%；Drifter 37 %（2020）→ 65 %（2018）→ 75 %（2021，IOB 修复后浮标 ×9），平均 5–15 / K24，**2021 截断率 52–53 %**（K24 对 2021 浮标密度明显不足——按计划不在本轮调整，作诊断记录）。

**成本与预算**：256 步固定小样（32 周期 × 8）每模式×seed：步时 0.41–0.44 s（同进程紧随不变量/重放阶段；独立新进程实测 0.20–0.26 s：fwd 0.07 / bwd 0.13 / opt 0.001），数据等待 0.001 s，峰值显存 6.8 GB；预算投影按保守值：每臂训练 5.0–6.6 h + 验证 0.52 h → **四臂 25.4 GPU·h**，B3 前已用 1.22 h，投影合计 28.1 h ≤ 36 h ✓。

**实现说明（不改科学合同）**：局部交叉注意力初版在反向中对 [Q,K,h,dh] 的 gather 做确定性 scatter（METAR 单源 0.25 s/步）；改为自定义 autograd Function——前向用 K 长 gather softmax，反向按 1024-query 分块重算并以稠密矩阵乘得全部梯度（无全量常驻稠密矩阵），与 gather 参考实现输出差 ≤ 1.8e-7、梯度差 ≤ 6e-6（归约顺序），新进程步时 0.56 → 0.26 s。

**状态**：`b2/ready.json` → **`B2_READY_FOR_TRAINING`**（05:28）；提交 `f470558`（推送）。

## 4. B3 ｜ 固定训练矩阵（05:34 CST 起）

**命令**（tmux，`scripts/research_v2_r1b_launch_b3.sh`，每进程 `OFFGRID_DA_R1B_PROFILE=1`）：

- `r1b_b3_META_s42`：GPU 2，`CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_train.py run --mode META --seed 42`，日志 `logs/b3_META_s42.log`
- `r1b_b3_REAL_s42`：GPU 3，`CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_train.py run --mode REAL --seed 42`，日志 `logs/b3_REAL_s42.log`
- （首次启动被状态门拒绝一次——`B2_READY_FOR_TRAINING` 未列入 s42 入口；修正入口后重启，被拒日志保留为 `*_gate_refused.log`，提交 `8e7291f`；无 GPU 消耗。）

配方：AdamW lr 3e-4、wd 0.01、betas (0.9, 0.999)、eps 1e-8、clip 1.0、500 步 warmup → 余弦至 0.05×lr @ 43,840；batch 1；EMA 0.999（仅 U 参数）；每 4,384 步完整 1,460 验证（EMA）；选最小 composite、平分取早；无早停；HDD 每进程 25 MiB/s（按存储层实际读取计，页缓存命中不计）。

**首次启动（05:34:37 CST）与数据 STOP**：（首次启动命令曾被状态门拒绝一次——`B2_READY_FOR_TRAINING` 未列入 s42 入口，修正入口后重启，被拒日志 `*_gate_refused.log`，提交 `8e7291f`，无 GPU 消耗。）正式首次启动后两臂同步前进，step-0 验证 score = NC 0.9146292425569487（恒等），至 **step 3240 同时停止**：`metar_tokens` 的严格一致性检查在 da_train 周期 `20200918T18Z` 触发 `METAR lat differs between slots of one token`。全量扫描（5,844 个 METAR 视图、102,214,060 个 context token，`b1/metar_position_consistency.json`）：**仅此一个周期**的 271 条记录 / 20 个站 ID（DBBB、DGTK、DXXX、FASI、FAUP、FDBB、FDPP、FMCZ、FOGM、FOOK、FOOR、FOOT、FQIN、FQTT、FWKI、FYOA、FYWE、MRLM、MROC、NCMK）位置与同站其他小时槽不一致（最大经度差 226°、纬度差 70.7°、高度差 2,954 m——WB2/MADIS 源端异常，V1.0.1 校验未覆盖此项）；其余 5,843 周期逐位一致、无抖动；288 个统计周期与冒烟周期均不受影响（观测统计 SHA 不变）。处置（**元数据规则、不读数值、两臂完全相同、不删周期**）：同一 (站, 变量) token 内位置与最新记录相差 > 1e-4° / 1 m 的记录不并入 token，逐周期记录排除数与站名单（held-out 评估器同规则）；冻结 V1.0.1 原件不改；作为 Dataset V1 复核项上报研究端。新增测试；B2 在最终代码上重跑（不变量 / 重放 / 恢复 / 回归 211 过）后再次 `B2_READY_FOR_TRAINING`，提交 `f5a4d4c`。首次启动的 GPU 消耗（2 × ≈38 min ≈ 1.27 h）计入账本（`B3-first-launch-crash`）；权重弃用，产物移至 `b3/{META,REAL}_s42_attempt1_crashed_3240/`（旧 config.json 被新运行覆盖，以 best.pt 内签名保留）。

**正式启动（06:40:35 CST）**：同上命令；step-0 score = NC 0.9146292425569487（两臂）；首 300 步约 0.35 s/步（页缓存热），峰值显存 7.2 GB。

（结果待填写。）

## 5. B4 ｜ 匹配单周期分析评分、H1 裁决与候选登记

（待填写。）

## 6. 资源账本

（待填写。）

## 7. 偏离、未核实项

（待填写。）

## 8. 状态与交接

（待填写。）
