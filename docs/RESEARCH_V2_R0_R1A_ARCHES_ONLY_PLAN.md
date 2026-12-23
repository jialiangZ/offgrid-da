# Research V2 · R0 + R1a（Arches-only NC 十年训练与泛化优化）执行协议

2026-12-23 ｜ 实验 ID `research_v2_r0_r1a`（D6 前半段，继承 Phase 1A.2 调查）｜ 研究端指定基线 `main@9c3b772944906ff0c10d3bd1cd1f446f40f1c3bf` ｜ 数据运行 ID `20261221b`。

**这是一份授权边界明确的执行计划，不是已运行报告。收到用户交办后，按 R0.0 → R0.1 → R0.2 → R0.3 → R1a.0 → R1a.1 → R1a.2 → R1a.3 串行推进；前一门通过才启下一门。R0 通过后允许自动进入本协议限定的 R1a，完成后停止，提交并推送证据，等待研究端独立复核。禁止进入 R1b、R2–R5、DA 或任何实际技巧预报实验。**

## 0. 科学目的与版本衔接

研究主线为显式背景订正、真实观测增量、Forecast Value Learning、Dynamics-aware Increment Optimization。R1a 只解决第一步：在无当次观测的条件下获得强、稳定且可复现的背景订正器。用户已决定 **只训练既有 ArchesWeather-style NC（Arm A），不重新训练 Small/Tiny/Aurora，不再做架构竞赛**。Arches NC 是本仓库轻量层次注意力模型，不是 AIFS 预报骨干，也不加载 ArchesWeather 预训练权重。

依据：
- [D5.3b 封存收尾报告](experiment_logs/2026-12-23_dataset_v2_cplus_D53b_封存收尾报告.md) @ `9c3b772`，D5.3b_CLOSEOUT_PASS；[使用说明](DATASET_V2.md)；[E-v2 计划](DATASET_V2_PLAN_E_D42_D53.md)；[D5.3b 计划](DATASET_V2_PLAN_E_D53B_CLOSEOUT.md) @ `eea9005`。
- [Phase 1A 选择协议](PHASE1A_NC_SELECTION_PLAN.md)、[结果](experiment_logs/2026-12-20_phase1a_nc_selection_结果报告.md)、[过拟合调查](experiment_logs/2026-12-20_phase1a_2_nc_fix_overfit_修复与过拟合调查报告.md)。V1 2021 两种子 A score 0.799773、S 0.801992（A 好 0.277%）；A 的 U10/V10 组相对 S 差约 1.08/1.09%，best→last 退化约 1.66/1.61%，训练–验证差距增长约 S 的四倍；checkpoint 平均代理约 0.30–0.36% 改善（同年、含选择偏差，不是正式 EMA 结果）。早停回放 patience=3 恢复 s42 e11 / s43 e10。
- Research Report V2（2026-12-23，用户已交付版本，§2.3、§9 R0/R1/R5）。本协议作为 R0/R1a 的执行修订；原 V2 A/S 训练比较和 S 自动替代条款由此废止。2021 所有选模及未来 REAL–META 的 H1 比较是开发结果；若最终声称独立测量归因，须在未来另行授权的锁定 2023 队列预注册仅分析的 REAL–META 对照，不必为 META 全量跑预报。当前不创建评分入口。
- [AIFS 冻结合同](../configs/forecast/aifs_single_1_1_6h_contract.json)；[既有写回诊断](experiment_logs/2026-12-16_obs_time_pilot_PhaseD-METAR_结果报告.md) §7。此前 3 个样本证明过部分接口可行，但不是匹配的预报收益证据；全 82 通道直接写回的 MSLP 预报退化必须保留为风险。

评价仅针对 NC 有效时刻 t 的分析场。R0 的 +6h 调用是数值接口冒烟，不读未来 ERA5 目标、不计算技巧分数。R1a 即使成功，也不代表真实观测收益、长时效传递或独立年泛化已证实。

## 1. 授权、隔离与资源（硬门槛）

先读 [AGENTS.md](../AGENTS.md)、[日志索引](experiment_logs/README.md)、[注册表](EXPERIMENT_REGISTRY.md)。核对 git status -sb、HEAD、origin、远端 SHA、当前 tmux/用户服务/进程/设备/配额。保留用户本地 AGENTS.md 修改和其他脏文件；仅安全快进，否则独立 worktree；不覆盖、不 force push、不复活旧队列。服务器端可写新研究代码、测试、运行记录和独立结果；研究端计划本文只读，若遇需改变科学规则的情形停止交研。

| 时间角色 | 周期 | 允许 |
|---|---:|---|
| 2008–2017 NC train | 14,612（每相位3,653） | V2 冻结背景+ERA5；R0 抽样/拟合冒烟；R1a 仅此范围拟合参数 |
| 2018–2020 DA train | 4,384 | 全部仅清单审计；数值仅 R0.2 固定 8 个 2020 周期的原生接口白名单及其所需历史帧；不读观测，不训练 |
| 2021 validation | 1,460（各相位365） | 冻结背景+ERA5 仅验证/选模及旧 A 对照物理量重评；不得反向传播、拟合任何尺度/权重或据此改样本 |
| 2022 historical | 1,460 | 目录/清单/已有元数据；不读任何场值（无本轮跨年依赖授权） |
| 2023 primary_test | 1,460 | 继续 SEALED；仅已经发布的结构/计数/签名元数据与门禁负测试；禁止打开、解码或重新哈希任何数值制品 |
| 2024–2025 | — | 不访问 |

不补 ACARS、不下载新气象数据（0 外部科学下载，含缺件后自动下载）、不重建背景全集、旧统计与模型登记只读。NC 不读 METAR/ACARS/Drifter、观测掩码/覆盖率、观测质量、时间 ID、未来场等作输入。任何旧 DA/NC checkpoint 不作初始化、教师、训练目标或 resume；仅允许 §5 的旧 A 验证对照。所有训练从随机种子重新初始化。不能用 2018–2020 旧缓存的归一化数组充当十年数据。Small 只引用已存历史统计，禁止新训练和推理。

**新实验预算**（独立 D5，过去账本不重置）：GPU 累计 ≤36 GPU·h（R0 含测试/原生冒烟 ≤2；R1a 含 profiling、对照及最多三次正式训练/验证 ≤34）；只用空闲物理 GPU 2 或 3，默认单卡串行，GPU 0/1 禁用；显式设备索引/UUID 校验、进程内仅 cuda:0。最多 4 CPU worker（含预取/解压等重任务，线程池合计受限），单路重 I/O；HDD 读写限速不超过现行共享约束（约 50 MiB/s，其他用户负载高时降低）；MemoryHigh ≤48 GiB，含进程和页缓存，禁止 swap 风险；HDD 新增并存峰值 ≤20 GiB，NVMe 新增 0；不复制整个 decade 数据，不搬共享目录。小型可逆 LRU 缓存如确需启用，限在研究独立 HDD 路径 12 GiB、逐件绑定来源/内容哈希、计入峰值；不得绕过读取门禁。不够先报告所需资源/瓶颈，不擅改预算或训练配方。

长任务在 tmux 各有锁、pipefail、退出码、日志、STOP/BLOCKED 检查与恢复命令。开工前及每个评估点检查共享负载，以实测端到端（包括 HDD、解码、验证和 checkpoint）吞吐估计最坏剩余费用；超限之前安全保存并停止，不自动扩大。单次同配置中断可精确恢复；每阶段最多两次工程修复/复测（不变科学协议），结构、精度、样本、门槛、配置漂移必须停下，不以失败作为随机种子选择依据。测试/冒烟不得写入真实 sealed 根（禁止模块级路径常量导致测试向正式运行根写入）。新成果统一独立 `outputs/research_v2_r0_r1a/<UTC-run-id>/`，实际在 HDD（记录 realpath/device/权限，不创建于旧数据根）。

## 2. R0.0｜封存、输入合同与预注册

1. 核验 D5.3b 的 final main、READY_FOR_D5 第20次签名 `1b6ffde3be94e34fbcb1db8dd51e069d987c1c740e7acf52738dd1c27068d026`、流水线 SHA `772b4ae07e0051b1fe284be5c78fffb13cc048b355f56adb0db3bc9945de39b3`、终态 NC_READY（freeze signature `c46743745f7461a13d476e1f10ccb84c65a13a461e3085535006bac8641a027f`）、14,612 样本与 120 个月签名，state_stats/loss_weights 文件 SHA（`f5c5902a4397dd10327a01a9ad98ce5dc460d662d2aca99b1b7bcfcdecafad9f` / `78468c70dad0c07cc0b17c4d21b5a3836a85b15f978ea89e25957bc883d55aaa`）。原 SEALED `bbdf609cb159cf72bcef4daf1594ce23f45b78629518fbfa917d97453e69b113`、作废前序 `bde3d1f4fbecb4e4f9fcf2261624609e66a39b764ff7da4579ee8e1bc06e09e4`、后继 `c6e501d673c3c39a0eba5a5b17629c9931641be81b8b855b977ee2dc22018872` 与 CURRENT 逐项对账，2023 数值读取=0，OPEN 不存在，旧 supervisor 不活动。只查旧证据及新负测试，不重跑 D5 或重签。
2. 年度可信日历签名与 ID 精确对账；固定 2008–2017 / 2018–2020 / 2021 的全部时间及种子，2021 逐日四相位完整，无依据观测缺档或天气筛选；若缺背景或标签，BLOCKED 而非删样本。2023 ACARS 档案缺档 1,095 full/10 partial/355 missing 与最新 1,460 状态表仅作元数据登记，不修复。
3. 锁定 AIFS-single-1.1 checkpoint `6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`、runtime/anemoi、N320、重网格及 forcing 路径/哈希。t 时刻背景由 ERA5 t−12 与 t−6 两帧起报至 t；N320→0.25°→7×7 box average/stride6 到 121×240 1.5°。通道由 `CHANNELS` 和 split/flatten 锁定，4 surface + 6×13 levels=82，物理单位/纬经度/pressure/时间严格校验。不能把 ARCO 网格恒等同于数值恒等。
4. 写 `protocol.json`（plan path/commit/content sha、基准交付、实际实现 SHA、数据与门禁签名、两张八行日历、训练种子/参数、预算、验收、阶段状态机、作业与恢复策略）。在校验/新增数值运行/训练前分别提交预注册与实现版本，且保存随机种子、确定性设置和候选优先序。不得在看到结果之后反向修改预注册。AI 辅助记录四字段：日期、artifact/commit、辅助事项、独立或人工验证方式，便于未来投稿披露。

## 3. R0.1｜研究读取门禁与统计适配

D5 的 public NCLoader 只有 nc_train 权限；2021 旧训练脚本 `scripts/phase1a_nc_lib.py` 固定旧 4,384/1,460 和旧 da_09 配权，不能直接用。**D5 pipeline 及签名绑定文件保持原样、不改 PURPOSES 全局白名单、不重签、不软解封。** 在独立研究命名空间（建议 `src/offgrid_da/research_v2/`）建立显式 `ResearchBinding` / loader 及版本签名，作为此协议新增且受控的读取入口。复用 D5 可信日历/角色/规范路径/内容校验及 NC 读入口，避免任意日期/目录授权；新用途只允许本表列出的角色、制品、精确 id，2023/2022 拒绝必须先于日历依赖解析、路径解析和任何 I/O。

| 新用途 | 许可 |
|---|---|
| research_nc_fit | 仅 2008–2017 background、target；走终态 NCLoader/Binding，同时 target 先做同 ID 的年份/规范分片/时间/签名检查；batch 接口不接受路径参数 |
| research_nc_val | 仅 2021 的 1,460 background、target；通过 V1.0.1 冻结 manifest 与可信日历逐行联查，签名核验、时刻/单位/通道对账；返回 eval-only 样本；标记禁止优化器/统计拟合 |
| research_r0_native | §4 八个 cycle ID 和各自 t−12/t−6 的既有输入帧、冻结常量及 2020 对应背景（诊断用）；不允许把 t 的 ERA5 或 t+6 的参考场读进预报路径，也不访问观测 |
| research_metadata | 仅签名日历、已发布 JSON/CSV/状态/清单日志；无数值 |
| research_da | 本轮无数值权限；2018–2020 全年仅检查现有清单和未来使用所需字段/签名；R1b 另行制定 loader 许可 |

旧 V1 的 assembled_backgrounds manifest、ERA5 各年/相位片及已有缓存不能凭目录存在使用。核对来源、sample_id、valid_utc、实际规范路径、SHA 及训练/验证交集；可读同角色文件已有哈希，必要时对准许的 2021 非封存文件计算校验哈希。禁止直接传日期调用无门禁的 V1 IO、混合年代打包或使用旧 val cache 的归一化值；必须统一通过新签名入口（内部可复用严格绑定后的实现）。测试至少覆盖：错误/伪造年份 ID、未知用途/非法 kind、跨角色（含验证混入训练并实际在 optimizer 前拒绝）、错 SHA/坏内容/错 valid、未发布/路径逃逸、篡改 manifest/role、假 Bound/缓存过期/恢复后授权变化；2022/2023/2024+ 通过所有新旧路径均在 opener 前拒绝（真实根用 spy，禁止真实数值打开）；有效 2008/2017/2021 正例、2020 白名单正反例；关闭/污染的 release 和 NC_READY 拒绝。负测试必须使用合法 kind 与存在的路径，不得把 PathError 当安全拒绝。所有合成根写操作显式传根，断言真实旧根无人写。

物理边界：读取浮点物理值，**唯一** 使用 freeze 中 decade mean/std、loss_weights（10组各0.1），同一 mean/std 对 xb/y 归一化，逐层/逐变量顺序和可逆性检查。旧 2018–2020 normalization、da_09 loss_stats 禁止在新模型训练/验证选择流程中作为拟合产物；仅旧 A 历史权重前向时用旧模型自带规范恢复物理量，评分仍用新合同。静态 8 字段沿用既有冻结地理张量及其逐字段规范化（land_fraction、orography_m、orography_std_m、sin/cos_lat、sin/cos_lon、coast_distance_km），一次校验 SHA/单位/顺序，禁止标签参与。按固定 SHA 排序抽样（每相位 NC train 12 个、2021 val 12 个，共96，先锁定 ID，覆盖年份/四季；可用各分层确定性 hash 最小，不能按数值挑选），对账直接与 adapter 的物理量/归一化/通道/掩码/分母。不得把 fit/check 日期当独立验证。

## 4. R0.2｜固定八周期 AIFS 原生写回冒烟（不做技巧评分）

**两张表不是同样本要求。** A 表为时间可用性核验（元数据）：2020-01-05 和 2020-07-05 各 00/06/12/18Z，共8行。列 background 初始化及前一帧时间、ERA5 来源/同化窗关闭时间/实际可用时间（未知=UNKNOWN）、观测时间窗/到报截止（未来协议 METAR H6 等，t_obs≤t，t_recv≤t+30min；只是规则不读报文）、分析 issue time、首个预报 valid time。特别审计 06/18Z 的 ERA5 t−6 同化窗可能晚于 t。未知或回顾性不冒称实时；明确 retrospective。B 表为实际 writeback 精确样本（8天各一个相位，两周期/phase）：

| 月份 | 周期 ID |
|---|---|
| 1 | 20200105T00Z、20200120T06Z |
| 4 | 20200405T12Z、20200420T18Z |
| 7 | 20200705T00Z、20200720T06Z |
| 10 | 20201005T12Z、20201020T18Z |

这8个 ID 是 E-v2 D4.2 既有白名单的子集；只复用已有原始输入和冻结 AIFS 权重、forcing/网格权重。发现缺件、缺 provenance 或需联网获取静态/动态输入即停止该门，不能换日、不能补下载。可复用已完成且同样输入/合同的证据，不重复大规模重建。

对每周期从真实历史 t−12,t−6 起报至 t，保存 **native** xb(t)，1.5° 下采样与归档背景逐通道对账（历史 AIFS BF16 非逐位可复现，采用已签 E-v2 4个主判据 bias、RMSE、abs P99、P99.9 及独立 max 报警规则；身份项严格零偏差/精确匹配，不能用噪声掩盖身份错误）。继续起报到 t+6 固定共同前一帧 t−6 和所有非被订正变量/forcing，严禁用 t 的 ERA5 替代 native 背景、把下采样场整包反插回 N320 或把所有通道重写。预先固定六种 continuation：
- F0：未改 native 背景并连续 +6h；Frep：同进程重复；Frestart：序列化同一未改状态后新进程 +6h；Fzero：走正式增量映射/写回链但增量全零。零增量写回前后 native 当前帧全部数组、t−6 frame、常量/forcing/时间严格逐位相同；仅后续 bf16 输出允许数值噪声。
- Fsurf：固定 t2m 1.5° 全网格 +0.5 K，其他 81 通道为零；Fupper：固定 t@500 hPa +0.5 K，其他 81 通道为零。两项均为工程合成增量，无标签/旧权重/观测。系数锁定，周期顺序确定，单变量/单层映射必须正确，写入物理单位、维形及有效时间；要求常数增量在 native 上守恒至 float32 数值容差（写前检查插值常数 0.5±1e−6 K，写后差值误差 ≤2×本地 float32 ULP），其他数组逐位相同。无物理裁剪或静默变量丢失。
- 验证所有输出为有限 82 通道，时间为 t+6，符号/层轴/单位/经度接缝/极区、同源下采样；F0/Frep/Frestart/Fzero 报告每通道物理 bias、RMSE、P99/P99.9、max、噪声比、耗时。零路径差异必须落在 E-v2 预冻结主阈值范围；若续推噪声超出生成背景校准的适用范围，报告 INCONCLUSIVE 并停止，不事后放宽、不凭门槛宣称技巧。Fsurf/Fupper 对应变量 +6h 响应 RMSE 大于该周期 F0 重复/重启/零路径该通道最大 RMSE（并严格大于 0），报告全82响应及噪声比；该诊断仅确认增量链路生效，不声称误差下降。8/8 均检查，禁止以 avg 通过掩盖失败。
- 最大 8 次背景构造 + 48 条 continuation，不含已固定一次工程复测（计在 R0 GPU上限）；原生结果每周期只保留必要中间件/哈希和小表，不做 >6 h 自由预报或循环、不读取 t+6 ERA5。复用 `experiments/aifs-background/writeback_check.py` 中重网格实现和既有合同，仅新建专用入口，**不得直接运行旧脚本**（它加载旧 DA/NC 并评分，非本轮授权）。

## 5. R0.3 / R1a.0｜试运行、资源门与旧 A 参照

R0 输出 `version_audit.json`、`access_scope.json`/pytest 摘要和零 opener 证明、两套八行日历、`writeback_identity.csv`、`replay_noise.csv`、`resource_bench.json`，旧 seal/CURRENT/冻结统计哈希始终一致。预检包括模型零输出头、shape、极区/日期线、静态特征响应、归一化往返、误差汇总精度、训练梯度非零、EMA 更新和 reload、DropPath 掩码、resume exact、signed loader、分区的正负测试；旧 D5.3b 专项回归 + 新测试 + 离线完整回归 `not slow and not requires_gcs`，报告跳过原因，未运行项不计通过。全部硬门满足方生成本实验 **R0_PASS / READY_FOR_R1A**，不修改旧 READY_FOR_D5，也不是通用 READY_FOR_D6。

R1a.0（R0 只允许接口/成本验证，R1a.0 是短拟合门）：以固定 8 个 NC train 周期做 smoke（仅两组各四相位、明确 ID 和年份，预注册，不从验证挑样），32 步预热、128 正式计时、梯度/损失有限且下降、输出头恒等；冒烟权重弃用，正式重新 seed。测 direct-loader、实际 CPU/HDD/GPU、单次全1460验证耗时、EMA 开销及峰值，计算最坏三次正式训练+每个验证点+旧 A 对照成本。如果预计通不过 §1，出 BLOCKED_RESOURCE；不要删训练年份、减少验证集或用未经签名缓存代替。

**匹配数值参照（不重训旧模型）。** BG=2021 全1460 原始物理背景。另按旧 A s42/s43 best checkpoint（原始 SHA、旧合同）在完全相同 2021 日历中计算 old-A reference，优先复用已有逐周期物理 SSE/分母（需核对背景/ERA5/shas/掩码并按新尺度换算），否则仅限一次只读旧 A 推理/seed，模型输入按其旧规范，输出逆变换物理量后以本轮十年尺度计分。旧 A 权重永久只读，不进入训练 graph；历史旧 Small 只读取原先物理风场/SSE 报告作风险参照，不新跑 Small。若不能建立完整匹配 old-A 参照，报告并停在门限裁定，不能直接拿 0.799773 与新 score 比。old A 用2018–20训练、与新 decade 训练集不同；它是实用历史精度锚而非同分区因果对照，2021 也早已用于模型选择。

## 6. R1a.1–R1a.2｜唯一正式训练矩阵

### 6.1 固定结构和输入

复用 `src/offgrid_da/models/nc_static.py::ArchesStyleNC` 及 Phase 1A arm A 实际选中配置。核对旧配置/参数数，原则上 d=96/192，fine/coarse heads=4/8，enc/coarse/dec 各3对，MLP ratio=4，2×2 patch，窗 fine 6×8/coarse 6×10，14 个层 token，地面嵌入与逐柱跨层交互、周期经度/非周期纬度，约 4,209,880 trainable params；若实际封存配置有差异，先对账，不秘密修改。保留 residual 和零初始化头：

```
xb (phys) -> (xb-mu)/sigma -> Arches encoder/decoder + static g -> delta_norm
xc_norm = xb_norm + delta_norm
xc_phys = xc_norm * sigma + mu
```

在模型正常 forward 不重复加残差或规范化两次。AIFS 完全冻结且不在训练计算图中；输入仅同一 xb 和静态 g。验证不能读观测，也不得调用 DA。

### 6.2 固定训练和正则方案

| 配方 | Seed | 训练预算 / 用途 |
|---|---|---|
| A0 = Arches + early stop + EMA + warmup/cosine | 42 | 首先正式训练（必做） |
| A1 = A0 + DropPath 0.10（线性深度递增） | 42 | **仅当 A0 未过 §7 单种子门**（科学失败/过拟合/风场不合格；工程失败先修复）才做。若 A0 通过不启动 |
| A* = 通过单种子门的配方 | 43 | 只确认同一固定配方；A0 或 A1，最多一次；不重新筛选 |

最多三次正式训练；如果两种配方 s42 均未达门槛，不运行 seed43，停止并汇报。若 s43 未通过，停止，不继续加 seeds，不启 A1 的额外确认。A0/A1 共同初始化 seed42、同样样本排列/步数合同/优化器/EMA，DP 用独立 RNG，避免影响样本顺序。分别评估 EMA/RAW 当步权重，但只有 EMA 允许参与本轮正式选择；RAW 仅用于诊断 EMA 的同轨迹影响。禁止把同轨迹比较称为独立正则因果实验。旧 checkpoint average 代理不用于本轮正式权重。

- Batch=1，FP32、TF32 off，AdamW lr=3e−4、wd=0.01，betas=(0.9,0.999)、eps=1e−8、amsgrad=False，grad clip L2=1；可用纯等价 activation checkpointing（记录、测试恢复和 RNG），禁止精度退化/悄改 batch。固定 seed42/43 同步 python/numpy/torch/cuda。
- **预算按优化步数**：最多5次完整 decade 遍历，即 `5 × 14612 = 73060` updates（旧 15 epoch≈65,760 updates，新每轮是原3.33倍）；每7306步做完整1,460周期验证（每半个 epoch，共最多10次），step0 验证 BG 恒等。线性 warmup 500 updates 后余弦至 max_steps 时 lr floor=0.05×lr，按预先固定 73,060 steps 定义，不因早停重排；记录真实步数及等效 epoch。每一个完整轮次的 14,612 ID 恰出现一次，保存 seed+epoch randperm/list digest；半轮不能重复/漏/换样本。
- **EMA**：初始化 shadow=同一初始参数，每次成功 optimizer.step 后 FP32 更新 shadow=0.999×shadow+0.001×live，模型 buffer 按明确规则同步（无浮点 buffer 特殊状态则复制），验证用 eval EMA shadow，不训练/回传。保存 raw/EMA 权重和 optimizer/scheduler/step、best、bad_count、RNG 含 DP generator、数据签名、采样位置和实际配置。验证评估固定频率；early stopping 监控 EMA 主 score，strict 改善（min_delta=0、同分取更早 step），连续3个完整验证点无改善即停止，恢复 EMA best。终态用最后可见的 checkpoint，不用验证后未经保存的权重。报告 early stopping 与到达预算上限的差别；未停止但仍改善不是收敛证明。
- **DropPath** 若 A1：按 fine encoder→coarse→fine decoder 深度线性从 0 到0.10（锁定9个 ArchesPair），在每个 residual branch 上做 Bernoulli/inverted survival 缩放，真实样本维 [B,1,1,1,1] 每层共享（不得对压力层折叠后的伪 batch 独立抽样），train-only、eval 恒等、独立 RNG/activation checkpoint 保存；所有其他超参不变，归因只限本配方。若 DP 实现或预算不能完成，保留 A0 结果并停止。
- 统一 decade MSE 损失（10等组）和按纬度 cos-lat 的分母；AdamW 不拟合 loss_weights；定期检查数据合同/代码签名，防止引用 `phase1a_nc_lib.LOSS_STATS` 等旧文件。只允许 train 张量进入 gradient 路径；验证 `no_grad/inference_mode`，模型 eval，优化器 step 计数完整。阶段恢复时签名和实际设备/配置不符立即拒绝。
- 若旧配方或A0 不是最佳，不扩大模型、不改学习率/weight decay、不加入额外训练数据、augmentation、长周期、forecast-aware loss；要改另行研究端批准。此轮重点为 decade 训练 + 预先锁定的有限配方控制过拟合，非无限 HPO。

## 7. 评价与预注册决策（2021 开发验证；不冒称终测）

同一完整1,460 cycle 和相同顺序、权重、有效区域/分母，统一按通道累加面积加权 SSE 和面积权重分母，再除、归一化和开方（禁止日 RMSE 平均或混单位）。主指标 score = sqrt(Σ_c w_c MSE_norm,c)，组内诊断 weighted RMS（组内权重归一，区别于 score² contribution），82通道物理 RMSE 各自单位。按种子、四相位、季节、陆海、高地（静态≥1500m）、压力层报告；保护组 U10、V10 特别给海洋×06/18Z、T2M/MSLP。主表 BG/old-A 匹配参照/A0、A1若实际运行、A* s43；训练拟合侧固定192周期（每月×相位各4、跨训练十年均衡，预注册哈希抽样），不用来选模，比较同权重 eval 的 train/val gap、RAW/EMA 曲线、weight norm、梯度裁剪、best/last 差异。报告训练–验证差异也可能源自年代气候分布，并非已证明过拟合消除。

**锁定阈值（工程筛选，不是显著性阈值）**：令 J_s 为同种子 old-A 在新 decade 评分合同上的主分数，J*_s 为新 EMA best，B 为同日 BG score。U/V 指物理 RMSE。同分取较早 best（仅综合 score 选 checkpoint，不按风场事后挑 checkpoint）。每个 seed 的单种子门全部满足：
1. `100*(B-J*)/B ≥ 0.1%`，且 `100*(J_s-J*_s)/J_s ≥ 0.1%`；不是仅改善末轮。
2. U10/V10 **各自** 相对 BG 不退化；与 old-A 同种子相比各自退化 ≤0.5%；T2M/MSLP 相对 old-A 各 ≤0.5%；海洋×06/18Z 的 U10/V10 各自相对 old-A ≤1.0%。报告历史相对 S 约1.08–1.09% 的风场劣势是否仍存在（旧 S 历史数据只诊断，不作为公平匹配训练对照）。其余组任一相对 old-A >1% 或连续相邻压力层有明显系统退化（同一变量相邻≥3层各 >1%）则人工复核，不自动宣告通过。
3. 稳定性：last EMA score 相对 best ≤0.3%；若到上限后最近两个验证间隔仍累计改善≥0.1%、或 best 即末验证步且最后一个间隔改善≥0.1%，标注未稳定/INCONCLUSIVE，不擅自加轮。完整最佳权重可重载、身份/有限性证据合格。原 A 的末段风险不能因只上传 best 而消失。

按顺序 A0 s42→若未过门则 A1 s42；选择第一个通过者，无通过者止步。在 s43 **完全相同** 的配方/合同重复，两个 seed 都通过方可形成 `R1A_CANDIDATE_PASS`。主要配对区间：7日连续循环块 bootstrap 5000次（固定 RNG seed=20261223；每天四相位同块、模型/种子共享索引，先每重采按 SSE 重算 score，再平均两 seed），报告 3/14 日块敏感性及逐 seed、物理 RMSE。要求双种子平均相对 old-A 的7日区间下界>0，否则 `INCONCLUSIVE`；同时报相对 BG。区间是已重复使用的 2021 条件下时间采样不确定性，未校正模型筛选、配方选取与种子总体，不声称独立确认；不使用 2022/2023 破局。其余组/历史 S 风险若未解除，登记 MANUAL_REVIEW，需交研确认。新 decade 与旧时期不等同训练条件，不能声称排除了所有变量的因果影响。

成功生成两个 EMA checkpoint 的 **候选冻结清单**：实际 SHA、模型 config、dict 契约、归一化 SHA、训练数据签名、种子、step、主/保护/分层检查、raw 对照、代码/设备、重载证据；每个权重以不可变只读方式独立保存。冻结的是候选而非默认生产 NC；不覆盖既有 best、default NC 或下游配置，不自动开展 DA。若任一阶段 FAIL/INCONCLUSIVE/BLOCKED，新旧权重均保留；在报告里给精确原因（数值、过拟合、资源、门禁、证据不足），可给待审批建议但不追加实验。

## 8. 最终交付与停止

状态机：`PREREGISTERED → R0_PASS/READY_FOR_R1A → R1a.0_PASS → A0_s42/optional_A1_s42 → A*_s43 → R1A_CANDIDATE_PASS | MANUAL_REVIEW | INCONCLUSIVE | BLOCKED`。工程故障不同于统计/科学 FAIL，分别记账。R0 任意失败不进入 R1a，R1a 成功后不进入 R1b。

- GitHub 小表与报告：`docs/experiment_logs/YYYY-MM-DD_research_v2_r0_r1a_运行记录.md`、`YYYY-MM-DD_research_v2_r0_r1a_Arches泛化与冻结报告.md` 与 `research_v2_r0_r1a_tables/`（protocol、version/fit/loader audit、两套日历、native identity/noise、thresholds、resource/ledger、config、样本与顺序哈希、train/val 曲线、每次验证及最终逐周期 SSE/denominator、保护组/分层/置信区间、r1a_decision/candidate_manifest、tests/跳过项、旧 seal 保持记录）；大数据/checkpoint/完整日志留 HDD，提交可重算充分统计量或压缩小表、路径及 SHA，不入大权重/密钥。
- 提交顺序：预注册/版本固定 → R0 代码/测试及预检证据 → A0 s42 结果/必要 A1 s42 → A* s43 → 报告与候选裁决。每阶段终验后提交并推送，更新唯一倒序索引 `docs/experiment_logs/README.md`、实验注册表（描述实际完成程度）；不得修改已封存旧报告的历史正文或把「新候选」写成「默认已替换」。重新读取远端，核对 delivery SHA 与内容可读；遇冲突保留用户修改再安全合并。报告附准确可复跑实际命令、tmux 会话/恢复与资源账本，注明未执行/未核实项目。
- 交接必须独立列出：实验ID、阶段与裁决、当前和接收方、运行时 SHA/最终交付 SHA/plan SHA、是否提交/推送/运行/评估/复核、R0 门禁结果、训练种子及 step、BG/旧A/新A 指标、保护项、原生写回冒烟结果、限制、候选权重 SHA、后续建议。保持 2023 的原 SEALED 和 CURRENT 字节/签名不变、数值打开0；记录 2022 数值读取0、DA/预报技巧评分0、资源实际使用及现场作业 STOP/结束。

**STOP：本次最大授权止于 R1a 候选冻结和报告。R1b（三源 REAL/META 更新分支）、R2（48 cycle +6h forecast-value 先导）、R3–R5、独立 2023 主测或任何自动解封皆未获许可。通过后由研究端独立审阅候选性能、风场风险和 R0 出具的时间/写回证据，再制定下一份计划。**
