# Research V2 · R1b：三源真实观测增量学习与归因执行协议

2026-12-25 ｜ 实验 ID `research_v2_r1b`（续接 `research_v2_r0_r1a` 的 R0/R1a/R1a.4）｜ 研究端基准 `main@a19391559a82809972fc54d4b67029c68aab6d28` ｜ Dataset V2 数据 run `20261221b`。

**收到用户交办后，按 B0 → B1 → B2 → B3 → B4 串行推进，前一门通过才进入后一门。用户已决定终止 Arches 选型、过拟合及定向修复研究。本轮明确改为使用固定 A0 研究底座，训练真实观测更新分支。最大授权止于 R1b 结果报告及研究候选登记，不启动 R2、R3–R5、AIFS 预报技巧评估、循环同化或独立 2023 评分。推送文档不触发作业。**

## 0. 科学问题与前轮结论

[前轮最终报告（R1a）](experiment_logs/2026-12-24_research_v2_r0_r1a_Arches泛化与冻结报告.md)、[R1a.4 最终报告](experiment_logs/2026-12-25_research_v2_r0_r1a_R1a4定向修复报告.md) @ `a193915`：R0_PASS；R1A_FAIL / R1A4_FAIL 保留。A0 在 2021 共同十年合同下相对 old-A 平均综合改善 +0.222%，风和 MSLP 改善，但 T2M +0.855% / +0.812% 未过原 +0.5% 保护线；冻结尺度与极小补偿头均略劣于 A0。R1a.4 中陆地占超额 T2M SSE 93.92%，平均冷偏差平方约解释14%；年代漂移是有证据支持的假说，不是已证明的因果结论。原候选没有冻结，不追认历史 PASS，不把 A0 宣称为全变量最优 NC。D3 工程修正超约定次数的偏离原样保留。

研究端决策（12-25）：**不再比较或训练任何 NC 架构，不修复 A0 的既有不足；指定 A0 两种子 EMA 为固定研究参照，作为同一背景订正条件下的可分离观测归因实验底座。** 这是新增协议，不是旧门槛的事后放宽。目标是研究真实观测的效用及其未来预报价值，而非再竞争 NC 的综合排名。

令原始背景为 $x_t^b$，固定 A0 为 $C_{\theta_0}$，静态地理场为 $g$，实际观测集合为 $O_t$，其有效空间、时间、类型及掩码为 $M_t$。定义：

$$
x_t^c=x_t^b+C_{\theta_0}(x_t^b,g),\qquad
x_t^a=x_t^c+U_\phi(F_{\theta_0}(x_t^b,g), O_t,M_t).
$$

上式中的 $x$ 全部采用共同 decade normalized 坐标，$C$ 表示冻结 A0 的 increment（不是其 analysis 字段），$U$ 为新增 normalized 观测增量；物理变换只做一次。分析增量 $U$ 与背景订正显式分离。H1：同一 A0、同一观测位置/时间/有效掩码、同一容量和训练预算下，读真实观测数值的 REAL 优于只读元数据的 META，也优于无观测的 NC。未来的 H2/H3（forecast value / structured dynamics-aware increments）须另行授权，本阶段不计算预报价值标签。

## 1. B0｜硬边界、签名与实验预注册

先读 [AGENTS.md](../AGENTS.md)、[Dataset V1](DATASET_V1.md)、[Dataset V2](DATASET_V2.md)、[R0/R1a 协议](RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md)、[R1a.4 协议](RESEARCH_V2_R1A4_NC_TARGETED_REPAIR_PLAN.md)、[日志索引](experiment_logs/README.md)、[注册表](EXPERIMENT_REGISTRY.md)。核对 Git HEAD/status/origin、远端交付 SHA、已有作业、资源与数据设备。保留脏工作区；只安全快进，否则独立 worktree；若已有相同任务先审计而非重复启动。所有历史代码、V1/V2 制品、签名、NC checkpoint 只读。

### 1.1 唯一固定背景订正底座

| 固定底座（HDD `outputs/research_v2_r0_r1a/20261223T144428Z/r1a/`） | SHA-256 |
|---|---|
| A0_s42/best.pt 的 EMA shadow | `8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3` |
| A0_s43/best.pt 的 EMA shadow | `5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990` |

ArchesStyleNC 4,209,880 参数 d96/192、4/8 heads、3/3/3 层对、2×2 patch；加载 EMA 而非 RAW。共同 grid=121×240、4 surface + 6×13 pressure levels=82、冻结静态8字段（Phase1A 签名），同 R1a decade mean/std 和 10组各0.1 权重。逐 seed 验证固定 NC 2021 score 0.91462924255695 / 0.91443946472299、T2M 0.374904055 / 0.374877218 K（使用绝对浮点容差及既有同物理变换对账；原则确定性逐周期相等，差异必须说明并独立核验）。冻结 eval/no_grad、参数及 buffer SHA、原 checkpoint SHA 不变；任何梯度、optimizer/EMA 只含新 U 分支。不得用 old-A、A1、A0-CAL/HEAD、Small 或 V1 H6 DA checkpoint 初始化、作为教师蒸馏或作为新候选。它们仅是文档历史比较，不重跑。

### 1.2 数据许可与不可改变的冻结链

- D5.3b CLOSEOUT_PASS：READY_FOR_D5 第20次 `1b6ffde3be94e34fbcb1db8dd51e069d987c1c740e7acf52738dd1c27068d026`，NC_READY `c46743745f7461a13d476e1f10ccb84c65a13a461e3085535006bac8641a027f`，D5 pipeline `772b4ae07e0051b1fe284be5c78fffb13cc048b355f56adb0db3bc9945de39b3`，state_stats / loss_weights `f5c5902a4397dd10327a01a9ad98ce5dc460d662d2aca99b1b7bcfcdecafad9f` / `78468c70dad0c07cc0b17c4d21b5a3836a85b15f978ea89e25957bc883d55aaa`。原 SEALED `bbdf609cb159cf72bcef4daf1594ce23f45b78629518fbfa917d97453e69b113`，后继证书 `c6e501d673c3c39a0eba5a5b17629c9931641be81b8b855b977ee2dc22018872`、原作废封存、CURRENT 均保持原件，OPEN 不存在。不重签、不调旧 D5 白名单、不调用 prep2023。
- V1.0.1 FROZEN，三源既有周期视图、V1 年龄/到报/QC/上下文站集合、静态文件、既有 V1 manifest 和背景 SHA 优先复用；D5 V2 负责十年 NC/2023 封存，**2018–2021 DA 背景/参考/观测来自 V1.0.1 权威已发布件**，不误称 D5 已重建2018–21。
- 背景 `AIFS-single-1.1` 固定权重 `6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`，t−12/t−6 两帧起报至 t，N320→0.25°→7×7 box / stride6→1.5°。ERA5 1.5° 参考配对。R0 原生接口8/8 PASS 只是接口证据，06/18Z 的 ERA5 起报输入同化窗关闭晚于 t；全流程为 retrospective，观测到报门即使满足也不等于实时端到端可用。

| 年份角色 | 周期 | 本轮数值权限 |
|---|---:|---|
| 2008–2017 nc_train | 14,612 | 禁止新增背景/ERA5/观测场值；已发布 NC 统计及 checkpoint 只读 |
| 2018–2020 da_train | 4,384（各相位1096） | 同周期 background、ERA5 target、三源 context 视图；仅用于 U 的训练/观测标准化 |
| 2021 validation | 1,460（各相位365） | 仅同周期校验/选模/评价，三源 context；留出 METAR 独立评价器专用 |
| 2022 historical / 2023 primary_test | 各1,460 | 已发布清单、签名等元数据和负测试；任何数值读取、解码、重新 hash、评分均禁止 |
| 2024–2025 | — | 不访问 |

2018-01-01T00Z 前6h 跨年历史报文仅允许已签 2018 目标周期视图中有效的 context 行（与 V1 规则一致），不开放 2017 其它数值入口；2021-01-01 同理只读其已签窗口。绝无未来 ERA5、native AIFS frames、预报调用或预测时间标签。

### 1.3 预注册和资源

创建独立 run root `outputs/research_v2_r1b/<UTC-run-id>/` 实际 HDD（校验 realpath 和设备），不覆盖旧 run/config。先提交 `protocol.json`（plan commit、content SHA、研究/数据/NC 合同、代码与授权、目标与样本精确 ID/顺序、冻结特征、源配置、指标/判据、训练参数、资源及恢复/停止状态机）；在新增数值、正式训练前分别锁定实现/配置/统计/样本 SHA。AI 辅助记日期、artifact/commit、事项、人工/独立核验方式。

**独立 R1b 预算 ≤36 GPU·h**（B0/B1/B2 的审计、冒烟、profile、验证和失败重试均计入；前轮 NC 消耗单独记账不清零）。最多物理 GPU2、3 各独立单卡队列；检查 nvidia-smi、UUID，进程内仅 cuda:0，严禁0/1及第三卡。尽量双卡同 seed REAL/META 配对并行，实测共享 I/O 与其他用户占用；CPU ≤4 data worker/任务、总重 worker≤8，MemoryHigh≤48 GiB 合计，HDD 共享基准约50 MiB/s（依据现场负载，不能自动取消），NVMe 新增0、外部科学下载0、HDD 新增并存峰值≤35 GiB，LRU可逆研究缓存≤12 GiB（计入峰值），禁止整库复制或全量 14 层冻结特征落盘。预算超限前停止/安全保存并 BLOCKED_RESOURCE，不删样、降验证规模或关闭安全检查。

所有超过数分钟任务必须 tmux，记录唯一 session、完整命令、日志、GPU、pipefail、锁、退出码、STOP/BLOCKED、恢复方法。每次启动及评估后根据端到端吞吐和剩余任务估计预算。确需工程修正每阶段最多两次且不改变科学合同；超出必须停止交研裁定，不以重新启动绕过上限。一次中断同配置精确恢复允许但需计账，不能新增 recipe。预检完整回归与阶段签名未过不得正式训练。

## 2. B1｜三源共同数据合同与读取门禁

### 2.1 新研究读取接口（不直接复用无门禁旧数据集入口）

在新命名空间（如 `src/offgrid_da/research_v2/r1b/`）复用 R0 的 [ResearchBinding](../src/offgrid_da/research_v2/binding.py)、[物理加载器](../src/offgrid_da/research_v2/loader.py)、V1.0.1 的 [operator](../src/offgrid_da/dataset_v1/operator.py)、[features](../src/offgrid_da/dataset_v1/features.py) 的纯变换；**旧 ResearchBinding 的 research_da 仍无数值授权，R1b 独立严格签名入口**，不修改过去的白名单、签名覆盖代码和旧访问合同。V1 OffgridDataset 旧接口对 test split 可访问、可能沿用旧归一化或缓存，禁止直接运行其 train/val/test 全入口；只复用已绑定后的纯处理，必要时写独立实现。

新目的 `r1b_fit`（da_train），`r1b_eval_context`（validation、eval_only），`r1b_eval_heldout`（validation仅 METAR heldout；只允许评分进程），`r1b_metadata`。调用只收 sample_id、授权 kind 或精确 dataset index；年份拒绝先于日历/路径/IO。日历角色、有效时刻、规范路径（符号链接真实 HDD 限定）、manifest 签名、每件来源 SHA、实际内嵌时刻、打开前/后校核、缓存/恢复签名；已知旧 manifest 若有共用2022条目，仅读相应已发布元数据，不遍历或校验2022数值文件。2018–21 允许的 shard 若历史可信 hash 缺失，登记一次当前只读实际 SHA 并交叉核对冻结清单/原发布证据，不把新 hash 当成历史 provenance 证明；缺必要可信身份则 BLOCKED。V1 旧全量 audit 和 test loader 不直接调用。所有训练入口断言 role=da_train、eval_only=false，验收入口禁 optimizer、状态/统计拟合。heldout 交给独立评分器，不得混进模型 forward、数据标准化、checkpoint 选择或缓存。证明无 2022+ opener、无 2008–17 数值打开；若有人用路径、假 Bound、缓存/恢复直接打开，必须拒绝。测试根显式传参数，不写旧真实根。

训练/验证的背景与 ERA5 ID 精确 join：4,384+1,460=5,844，固定顺序，无重复、缺背景/标签 STOP，不删周期。网格、单位、82 通道、静态 tensor 和签名均与 R1a 相同。统一使用**十年冻结 state stats/loss weights**，不回退 V1 da_09 状态归一化及权重。

### 2.2 入模观测（仅既有 V1.0.1 三源）

通用窗口 $t-6\mathrm{h}<t_{obs}\le t$，可核实 receipt $t_{recv}\le t+30\mathrm{min}$；V1 已签最早到报、QC、跨文件去重与稳定排序，独立复核有效掩码。保留既有下界开/上界闭；负到报延迟（V1 名义整点时钟约1.9%）按原冻结规则保留并标记，不能新改时间戳。对这些记录给单独诊断，不能把事后归档公开时间当成业务实时可用时间。层数、压力、位置/经度、单位核验。选择 token 不可读取数值决定丢弃或分配（冻结的有效/QC 掩码例外，两臂完全共享）；同一报告 mask 不因 Meta 数值清零而变化。

| 源 | 模型 token | 变量 | 每水平 patch 最近邻（独立半径1000km） |
|---|---|---|---:|
| METAR H6 | 一个 context 站×变量 token；6小时槽，槽内最新合规报告；时序有效 mask | T2M、U10、V10、Td、MSLP | K80 |
| ACARS（aircraft） | 合规飞机报告，先沿用 V1 `c0_track_10min_50hpa_cap24` 稳定抽稀（每平台每10 min×50 hPa，最多24/周期，最早到报、稳定ID并列） | T、u、v，变量级 mask、p_hpa 与压力来源标记 | K48 |
| Drifter | 合规漂流浮标记录，V1.0.1 IOB/IOW修复、平台掩码内容键，不额外抽稀 | T、MSLP，**风屏蔽**（不改为 SST/站压） | K24 |

严格排除 METAR heldout 原20%站（seed=42 既有列表）及已冻结7组别名；不按本次随机种子重新分站。保留 source unavailable 与真实空区别：`ok / partial_archive / archive_missing / empty / decode_failed`；源档案缺档/部分窗口用合法已签有效行（全缺则空块），REAL/META 完全相同，不用插值制造报文，不以缺档删训练/评分周期；解码失败、未校验文件、非预期损坏 STOP。独立记录 2018–2021 各源年/月/相位档案及可用率；同一周期跨源有效 mask 计数与 source status。2021 ACARS 共同完整子集、METAR+drifter可用/缺ACARS 分层只能作敏感性，完整1460总体仍主比较。旧 C0+ 的 K 和半径为每网格 query，现用 2×2 patch query；是新结构的固定计算预算，**不声称旧网格覆盖率自动继承**；B2 实测当前选邻覆盖率、截断率和气压层保留率，不据2021改 K。

### 2.3 值与新息、标准化（共享的输入契约）

对同 seed 固定 NC 得到 $x_t^c$ 的物理量（只从背景、静态、冻结 A0）。以 V1 `state_equiv` 算子，周期经度双线性、压力 log-p 插值，冻结 1050hPa 内钳制到1000hPa 与低于模式地形的标记，不对缺支持变量伪造背景。针对每个有效物理观测 y 计算 `d = y - H(xc_t)`；历史小时槽仍是相对 t 的异时新息，**不伪称使用历史分析/轨迹**，年龄、延迟、地形/压力差显式输入。Td 保留真实物理值，但无82通道直接算子，innovation_valid=false、数值维零；U/V/T/MSLP 用各自标准单位。V1 标记钳制/低于地形用于元数据；不引入实时复原、观测再分析或人为真值估算。

训练侧统计固定 2018–2020 各月5/20日×四相位（3×12×2×4=288 周期，冻结 ID SHA），两 seed 各以自身 A0 计算 d；按冻结 QC、context、抽稀和变量有效掩码，float64 按源×变量累计 n/mean/std（观测 y、d 分开，缺支持不参与），不包含 heldout。归一化同 seed REAL/META 共用（零方差 scale=1，空变量记录并审计；必需支持变量完全没有有效值则 BLOCKED）。冻结观测统计 SHA、填充值及支持/值/innovation mask、全部列名/顺序；所有 age/lat/lon/p/depth 静态元数据采用固定物理比例，不拟合2021。严格 finite 检查，先填零再 mask；不对已知缺失数值用标签或背景填作测量值。2021 不拟合任何变量尺度或筛选源。

**META 走强隔离**：same token IDs/order、位置、变量、时槽、age/latency、valid/support mask、平台类别、压力/地形标记等，**全部 measurement numeric fields（y、d、历史值、风向/风速等及其派生量）在进入编码器前归一化域置零**，不能把实际值通过历史汇总/背景等价、标准化统计以外的派生缓存或索引传入。已知同一 xb→xc 是两臂共同预测条件；QC与可用性本身可能与测量有关，所以 H1 解释为条件于共同资格/元数据的数值边际，而非冻结 QC 之前的彻底独立。观测平台 ID 只用于分组/去重/稳定 ID，不作 learnable ID 或日历/年份特征。缓存 read 一样检查分区、输入签名、NC SHA、观测统计、源模式、索引/holdout flags；默认 REAL 和 META 由同一只读合法 context 原始块构建，训练/模型对象只接收允许的特征，META 禁止传入 raw numeric side fields。

## 3. B2｜唯一模型方案：query-aligned sparse observation increment

**本轮不做架构竞赛**。冻结 A0 的 normalized analysis + decoder features F（[B,14,61,120,96]，第0 token地面、其余13 pressure，见 [ArchesStyleNC](../src/offgrid_da/models/nc_static.py)），脱离梯度。以冻结特征为背景条件，新增分支的输入仅 NC/背景特征、三源允许字段、静态场。输出82通道 normalized **观测增量**，不能再次训练背景订正。设计目标是可重载的简洁、稀疏、观测位置保持的分支，不将观测先栅格化。此次不训练 Grid-Kernel（现阶段无权声称逐站比网格更好），后续按论文需要另行预注册。

```mermaid
flowchart LR
  B["AIFS xb + static"] --> N["Frozen A0 EMA"]
  N --> C["xc (82)"]
  N --> F["detached F (14 x 61 x 120 x 96)"]
  F --> Q["patch queries 61 x 120"]
  M["METAR H6"] --> E1["masked temporal encoder"]
  A["ACARS T/u/v"] --> E2["report encoder"]
  D["Drifter T/MSLP"] --> E3["report encoder"]
  Q --> CA["local cross-attention per source"]
  E1 --> CA
  E2 --> CA
  E3 --> CA
  CA --> G["fuse local contexts + F_l"]
  F --> G
  G --> O["zero-init patch residual heads, 82 channels"]
  C --> S["xa = xc + delta_obs"]
  O --> S
```

### 3.1 锁定结构

- hidden d=96，heads=4，MLP hidden=192（GELU），float32 LayerNorm；仅新的观察分支参数训练，不复制完整 A0 结构。不加 dropout/DropPath，不加 learned year/station IDs，不学习 W/α 或 forecast value。本轮 d/head/半径/K 均固定。
- 每水平 patch 一 query，`Q=Linear(192,96)(concat(F_surface, mean(F_14tokens)))`，以 A0 2×2 patch 的实际格点中心为经纬度（末纬度行 crop 后只使用真实格点，经度周期）；同 seed 两臂 query 一致初值。METAR H6 保留六个时间槽，槽内观测字段以相同 slot mask 进入两层 GELU MLP(d)，一层4头 masked temporal self-attn + residual/LayerNorm（对全部六个已合规、在 t 可用的历史槽编码，非未来观测），valid-slot mean 得一个站×变量 embedding；无有效槽零，无 fabricated missing token。ACARS、Drifter 各自两层 MLP (in→192→96)；变量/有效性含显式 one-hot/flags，不共享不同 source 的 encoder。
- 以球面单位向量/大圆距离检索每 patch K_s 最近合规 token（独立1000km、稳定 ID tie-break），只查询实际有效观测位置，index 与 mask 不依赖 values。可用可证明等价的球面 KD-tree / 分块精确 dot-product；禁止 dense [all queries, all tokens] 全量常驻；逐 query chunk（固定最多256 query）生成/读取索引，提供边界/经度/极区 brute-force 对账。每源 4头 Q/K/V 局部 attention，一次聚合，距离用固定归一化 `r/1000km` 进入每头可学习加性 bias（同结构、初始零）；key padding mask，空邻域确切零（防全mask softmax NaN）。同源 token 不可跨源抢 K。
- 三源上下文 [B,ph,pw,96] concat 后 Linear(288,96)+GELU，令局部 has_any gate = 任源至少一有效邻居。各地面/压力 token 的共享上下文与其冻结 F_l concat，surface/upper 分别 2 层 MLP 193→192→(4×4 或6×4)，上层 head 在13层共享参数、依赖本层 F_l（附加固定 log-p 位置比例，surface坐标用0，统一输入193）。压力来自固定列表，非预测值/真值。输出 patch布置严格同原 OutputHeads，回到121×240。最终 linear 权重/bias 零初始化，任何源空时单源 context 零；每 patch 无邻居强制写 delta=0，直接复制原 NC 输出；**全部观测空或 off 时，必须逐位返回 NC（norm/physical/增量）**，不能因偏置或 `+0` 误差改变底座。
- 冻结 F 与 xc 不能经训练移位；新观测分支没有全局可训练的无观测背景订正路径。META 仍可以利用有观测邻域的元数据和共同 F 获得改善，故 REAL vs META 才隔离真实数值的条件贡献。两种源模式同架构/参数数/初值 SHA、数据 token/neighbor indices/order、训练 seed / 样本 / loss / 优化和预算；只有 numeric fields 不同。分支输出 `nc_analysis`、`obs_increment`、`analysis`、有效邻域标记，必要时记录物理 delta，供后续 R2 使用。

### 3.2 工程验收与成本预检（禁止跳过）

- Signed loader 测试：跨目的/年/非法 kind、假 ID/Bound、未授权路径/缓存/恢复、2021 误进 optimizer、heldout 误进训练或任何模型、异常 source/NaN。合成 + 真实根负测试，2022+、NC 年份、旧 native purpose 在 opener 之前拒绝；真实根不写、封存链不变、可读正例受控。8个 DA train smoke ID（2018-01-05、2020-07-20 各四相位），8个 2021 eval smoke ID（2021-01-05、2021-07-20 各四相位），外加已签覆盖元数据确定的首例各缺档/部分/真实空状态，先锁 ID，不按误差选择；这些仅冒烟不替代全验证。
- 基线 A0 重放（同1460顺序，度量逐周期），零 head/全空/单源空和全mask有限性、norm/phys 全空逐位恒等，其他 metadata 路由正确。每源存在时经过少量 train-smoke 后对其真实数值作合规扰动，REAL delta 响应非零；对同一输入更改 raw numeric 的任意有限值（含历史/innovation），META 输出/索引/masks 必须逐位相同。尤其演示 META 不能通过 KNN、QC重算、Td 支持、report缓存等接受值；heldout 标签扰动不能改变模型输出或入模统计。真实观测缺档与合法空源分别测试。
- 检查 (x_a=x_c+U)（共同坐标，物理容差），每个训练参数与 optimizer/EMA 参数清单，冻结 A0 全参数/buffer/输入输出不变；零 head 导致首步深层梯度可为零，至少后续 2–3 步对三个有效分支均证非零可学习梯度，随机扰动响应。同模式同 seed 两次确定性启动、保存/reload、精确恢复（40+10==50 或等价固定测试），三个源单独开关测试仅用于冒烟。不训练单源模型。
- KNN 对账/无密集全矩阵/patch覆盖与截断测量；128步正式计时，固定种子小样 smoke 至256步（每 mode/seed 工程测试，弃权重）；完整 1460 validation 一次测费（含 NC、观测、SSE，不读 heldout；独立 heldout 评分器用合成样本和已许可的固定验证冒烟样本测试，B4 才全量执行），profile 包括索引、读/解码、GPU活跃/等待、显存、CPU、HDD缓存/失败重试。估算最多4正式任务与所有评估能否在36 GPU·h 内完成（历史 C0+ 的 AD 0.4s 级步时是参考不是本模型承诺）。若不够按资源门 STOP，不替换模型、缩水样本、改 K 或偷偷换 norm。工程预检和现有 D5/R0/R1a/R1a.4 相关专项+离线回归全部通过（报告跳过 reason/未运行），方出 `R1B_READY_FOR_TRAINING`。

## 4. B3｜固定训练矩阵（不训练 NC；最多4次 U 正式训练）

| 组别 | seed42 | seed43 | 参数及训练 |
|---|---|---|---|
| BG | 只读背景 | 同 BG | 0 |
| NC | A0_s42 EMA | A0_s43 EMA | 完全冻结、0新训练 |
| META | M42 | M43 | 新 U，共同结构；numeric 全零 |
| REAL | R42 | R43 | 新 U，同结构；真实 numeric |

固定四次是为了得到两个配对重复，不按 seed42 科学结果决定 seed43 是否运行（仅工程/预算/权限中止可停止剩余）。先用 GPU2/3 同 seed42 的 REAL/META 两臂并行，完成后两臂同 seed43，再独立收尾；若 I/O共享不能并行，顺序执行、保留配对，不能偷用第三卡。历史 A0 的失效保护项不构成本阶段 NC 重训触发器。

- 训练完整 4,384 cycles × 10 epochs = 43,840 update/arm，batch1（175,360步总量），seed42/43 固定 shuffle order，每对 REAL/META 初始化逐位相同、样本顺序共同 SHA、随机流与确定性核尽量匹配。无复采、样本权重变化、源 dropout、新标签。新观测模型 FP32 AdamW lr=3e-4、wd=.01、betas(.9,.999)、eps=1e-8、amsgrad=false、grad clip1.0、500 step warmup then cosine 到0.05×lr；仅 U 参数 EMA=.999。每 epoch 完整1460验证（step4384j，j=1..10），只选相同评估规则下的最小 composite EMA，平分取较早；无 early stop，以配对固定训练预算，异常非有限/资源/门禁立即停。公布最终同 step RAW与EMA、最佳 checkpoint 的结果，比较 best vs final 及相同 epochs 敏感性；不按 REAL−META 差值挑 checkpoint、不用 heldout/guard 事后挑。U 全训练图不能有 NC 参数或 heldout。
- 唯一训练目标：用冻结十年 state scale、纬度 cos-lat、冻结通道权重 (w_c) 的全82 normalized MSE（同 R1a，除以有效全网格面积权重分母）。(x_a=x_c+U)，只以同周期 ERA5 target（不作为模型输入）反向，严禁 observation loss、2021/2022标签入拟合、未来预报 loss、DA teacher 或 ERA5-derived feature。loss 与 MSE score 计算单位/权重一致；不额外按某变量/源重调系数。
- 记录每个 epoch 训练 loss/学习率、梯度/裁剪、各源参与 token、邻域利用率、分支/增量 norm、valid mask/空周期数、GPU成本。每次验证同 BG/NC/REAL/META 真实物理输出、SSE 和 denominator、分层与身份，weight/state SHA；最后可重载 best 复现全量 1460，保留 `last.pt`（optimizer/EMA/RNG/step/order/contract），安全恢复同配方。无新的科学 recipe/超参搜索、延长轮次或额外种子。
- 不在验证时改变类别、截断、归一化、缺档处理；任何候选训练数据路径、NC SHA、统计、源配置、heldout、loader签名或 scope 漂移 STOP。epoch验证只用共同 ERA5 aggregate 选模，留出评分仅 B4 对锁定 checkpoint 执行。

## 5. B4｜匹配单周期分析评分、H1 裁决与候选登记

### 5.1 主指标与对照

在共同完整1460 cycle（2021 四相位各365）以同网格/权重/denominator 确保严格配对。用 R1a 更正后的 [metrics](../src/offgrid_da/research_v2/metrics.py)：每通道 float64 物理 SSE 与 cos(lat) 面积分母先合并再开方，$J=\sqrt{\sum_c w_c SSE_c/(D\sigma_c^2)}$，lower better。报告 $G_{R,M}=100(J_M-J_R)/J_M$、$G_{R,C}=100(J_C-J_R)/J_C$（百分比注明相对基准），另报 $G_{M,C}$、相对 BG；每种子单独、两种子均值、绝对 RMSE差值。不能直接平均每日 RMSE、混单位或以全局 mean 掩盖分层。两个 seed 共享天气样本并非独立1460×2天。

- **预注册 H1 主比较**：REAL vs META 和 REAL vs NC，单位 aggregate score；逐 seed 均需各自主收益 >0（而非仅 best 训练 loss），两种子平均相对收益分别做 paired 7日连续循环块 bootstrap，5,000次、RNG=20261223，4相位同日作为同块、所有臂与 seed 共享重采索引，每次按 SSE 池化重算 score 再平均两 seed。两主比较分别给95% CI，视为交集成功（均须下界>0）；同时列 Holm 两比较校正 p 或保守 Bonferroni 97.5% CI 作为敏感性并报告 3/14日块区间。0.05% 量级与历史T2M 约0.00234K仅作实际效应量参照（历史日00Z、不同模型/合同，不直接数值排名），不是事后设定硬门。若一组接近0/CI跨0则不把真实数值贡献宣布为已证实；META>NC 不能替代 REAL>META。
- **新增观测保护（vs 同 seed 固定 NC，不追认旧 A0 对 old-A 的失败）**：REAL 的 T2M、U10、V10、MSLP 各自物理 RMSE 不得比 NC 劣化 >0.5%；海洋×06/18Z U/V10 不得劣化 >1%；其余组相对 NC >1% 或同一变量≥3相邻压力层各 >1% 标记 MANUAL_REVIEW。报告相对 BG 与 old-A 既有风险（若引用匹配旧数据），尤其 A0 的上位势层与 w1000 限制；本轮不是要修复 A0 原历史门槛；绝不把既有 A0 相对 old-A 退化隐藏为成功。REAL增量在空源恒等、原底座未改、重载与有限性均是硬工程门。稳定性：报告 best/last、RAW/EMA、训练–验证曲线；若末段不稳定（last-best>0.3%）或明显末端继续改善（末2间隔≥0.1%），记录 MANUAL_REVIEW/INCONCLUSIVE，不加轮。历史训练–验证差不作为单独的过拟合证明。
- **按物理变量/分层**：82通道及其RMSE（K、m/s、Pa、m²/s²等原单位），10组，所有压力层，四季、四相位、陆/海、高低地、覆盖与缺档。尤其 T2M/MSLP 的 METAR/Drifter 近邻，ACARS T/u/v 在 100–300 与 250 hPa、海洋 T2M/MSLP；以固定100/300/1000 km radius 物理网格 coverage（有无邻居）、ACARS缺档/完整、每源 token密度按 train-only 固定分桶；保留同周期同空间分母。各项为诊断、不给多指标事后筛选的显著性结论。报告各臂 increment RMS/bias、相对 NC 的物理增量贡献与零路径。
- **锁定 checkpoint 后的独立测量诊断（仅2021）**：使用原20% heldout METAR 及别名隔离，在每个验证周期各站×变量取 $t-1h<t_{obs}\le t$ 的最新合规报告，receipt≤t+30min、共同物理观测和位置/站高。按 V1 bilinear 同时对 BG/NC/META/REAL 求 t 时刻模型等价值（Td不参与无直接通道评分；不把异时差当同一真实时刻），T2M主观测诊断、U10/V10/MSLP辅助，年龄≤30min敏感性。报告 report等权与 station等权 RMSE（二者分母和站名单固定、按平方误差先池化），数量与站覆盖、7日配对块区间；有数据缺失/标签不可用照实报。heldout不用于训练、标准化或 checkpoint 选择；如果 ERA5 主比较通过但留出实测方向冲突或支持不足，MANUAL_REVIEW，不自动宣称测量归因。ERA5 参考本身可同化真实观测，因此 heldout是输入隔离的观测验证，不保证与 ERA5 形成完全独立真值。

**解释限制：** 2021 曾用于选模，H1 是开发性归因证据、不是独立年份确认；bootstrap只刻画天气时间采样不确定性而非种子总体/模型选择。以后若在论文主张独立真实数值归因，须在另外预注册、授权的2023锁定 cohort 对 REAL/META/NC 仅分析评价；META 无需跑全部长时效预报。ACARS档案缺失的2023全体/共同完整子集在未来另立合同，不以本阶段修复或开封。无技巧预报结论、无观测源各自因果收益结论、无逐站优于 grid 的结论。

### 5.2 裁决

| 状态 | 条件与下一步 |
|---|---|
| `R1B_H1_DEV_PASS` | 四项训练任务（两模式×两seed）完整，两主比较两 seed 均正且7日双种子均值95%区间下界均>0，REAL保护/保真/稳定性通过，无未决人工复核；保存冻结研究候选及 matched META，提交研端复核后另定 R2 |
| `R1B_MANUAL_REVIEW` | 主比较通过且硬保护通过，但存在留出冲突、组层/稳定性风险；证据齐但不可自动推进 |
| `R1B_H1_FAIL` | REAL在某个主比较缺乏正向收益或明确负收益、硬保护失败；报告失败及实际诊断，保留成品，不追加实验 |
| `R1B_INCONCLUSIVE` | 主比较均值正但 CI 跨0、证据不足或不稳定无法下结论；报告不确定性 |
| `R1B_BLOCKED` | 安全/数据/身份/实现/资源失败；记录停点和恢复需求，不宣告科学通过 |

原旧 A0 不改默认，不冻结为“已通过 R1a”；若 H1 dev pass，仅冻结 R1b **研究候选**，完整清单绑定 seed、A0/新 U EMA 与配对 META、结构图/实际代码、NC/状态/观测统计 SHA、样本与训练顺序、质量/邻居合同、指标、逐周期 SSE、重载/底座证据及签名。后续需明确授权的 R2（固定 2021 48-cycle +6h 先导）才可测试新观测增量对预报的传递；本轮不调用 AIFS 原生写回、不计算 score at t+6。

## 6. 实现、证据、里程碑交接与 STOP

研究端拥有本计划；服务器 agent 实现、运行及提交证据。建议新独立入口 `scripts/research_v2_r1b_{prereg,audit,smoke,train,score,decide}.py`、`src/offgrid_da/research_v2/r1b/`，这些是**待实现名称**；复用已有只读合同，工程实现 SHA 与实际可复跑命令由服务器提供。状态机：

```
B0_PREREGISTERED
 → B1_DATA_PASS (signed data, sources, heldout, stats)
 → B2_READY_FOR_TRAINING (invariants, full eval benchmark, tests)
 → B3_META+REAL_s42 / META+REAL_s43 (paired, fixed recipe)
 → B4_H1_DEV_PASS | MANUAL_REVIEW | H1_FAIL | INCONCLUSIVE | BLOCKED
 → STOP
```

- B0/B1：`protocol.json`、`version_scope.json`、门禁正负测试表、read-audit、日历/分区/各源可用状态与缺档、签名 join、固定持出名单/alias hash（不导出报文）、观测统计及校准ID/顺序/数值字段表、静态/背景/NC SHA、训练/验证/缓存绑定。B2：实现、结构与参数数、source coverage/neighbor ID invariant（聚合与抽样/哈希，不提交大量 index）、metadata leakage tests、zero/empty/perturb/reload/resume tests、资源基准、回归摘要。B3：实际配置与顺序/初值 hash、训练/验证曲线、per-cycle source state 与 denominators、各源增量诊断、正式 checkpoint SHA、GPU账本、未运行/失败证据。B4：`decision.json`、`metrics_by_channel.csv`、`strata.csv`、`heldout_metrics.csv`、`bootstrap_summary.json`、`candidate_manifest.json` 若实际合格、seal-before-after、资源/回归结果。
- GitHub：`docs/experiment_logs/YYYY-MM-DD_research_v2_r1b_运行记录.md`、`YYYY-MM-DD_research_v2_r1b_真实观测归因报告.md`，小表 `docs/experiment_logs/research_v2_r1b_tables/`。每门提交并推送关键证据，保存 full float64 paired sufficient stats 在 HDD 及精确 SHA（只提交可复核小表/合理压缩统计，不提交气象数据、权重、大日志或凭据）。更新唯一索引及注册表，保留此前 R1A_FAIL/R1A4_FAIL，README 只在需要真实状态时按职责更新，不把实现存在等同已评估。
- 最终报告写明 experiment ID、阶段/裁决、run/date/config/data签名、arm/metric/单位/denominator、每 seed/步、训练与选模、NC固定身份、实际观测窗与到报规则、留出隔离、单周期 analysis（无 forecast lead）、AIFS版本与 retrospective限制、各源缺档、paired不确定性、资源/偏离、未核实项。交接含当前/下一责任端、branch/plan/code/delivery SHA、提交/推送/运行/评估/复核状态、真实命令与恢复、报告和HDD证据路径、候选通过或失败理由。核验 remote content 与当前HEAD；发生冲突保留用户修改而非覆盖。
- 完成时复核 A0 原权重、V1 原件、D5 封存chain/CURRENT不变，NC state stats未改；2008–2017 新数值读取0、2022/2023数值读取0、2024+不访问、AIFS技巧评分0、无 R2/R3/R4/R5 任务、GPU2/3自身作业清理。不得声称已经证明独立年、长时效预报或实时业务系统。

**STOP：无论 H1_DEV_PASS、FAIL、MANUAL_REVIEW、INCONCLUSIVE 或 BLOCKED，止于 R1b 交接。不得重新训练 NC、扩大观测源、开始预报收益实验、解封2023或修改默认生产 NC。研究端独立复核后决定下一份 R2 执行协议。**
