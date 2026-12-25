# Research V2 · R1b-fix：观测新息量纲修复与单种子归因快验

2026-12-25 ｜ 实验 ID `research_v2_r1b_fix` ｜ 基准 `main@3870194932b279ab68bbbcbe9ed8f2ff831f641f` ｜ 上游 R1b run `20261225T182136Z`（原件只读）。

**用户已裁定立即执行最小修复与 seed42 快验。收到交办后按 F0→F1→F2→F3 推进，前置门通过才进入下一阶段。只修复观测新息单位错误和留出评分器跨周期站点身份错误；不得改变 DA 架构、训练数据/损失、KNN、A0、随机种子或模型选择规则。止于单种子报告，不自动训练 seed43、不进入 R2/AIFS 预报或解封。**

## 0. 问题、证据与前轮结论

[原 R1b 计划](RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md) @ `94ed52b`、[最终报告](experiment_logs/2026-12-25_research_v2_r1b_真实观测归因报告.md) @ `3870194`、[运行记录](experiment_logs/2026-12-25_research_v2_r1b_运行记录.md)。

原 R1b 四臂在 2021 开发集的结果为 `R1B_INCONCLUSIVE`，候选未冻结。研究端独立源码检查发现两个**不同层次**的缺陷：

1. **训练输入单位错配（关键科学问题）**。[正式训练版 model.py L358–407](https://github.com/jialiangZ/offgrid-da/blob/f5a4d4ccb45cf7816225c6a91829d950eb9cd1c9/src/offgrid_da/research_v2/r1b/model.py#L358-L407) 的 `_hxc()` 对 xc_phys 先用十年 state mean/std 归一化，再做站点/压力插值（返回无量纲 h）；`_encode_metar()` L382 和 `_encode_reports()` L403 用物理 y 减该无量纲 h，再用物理新息均值/标准差标准化。[data.py L269–321](https://github.com/jialiangZ/offgrid-da/blob/3870194932b279ab68bbbcbe9ed8f2ff831f641f/src/offgrid_da/research_v2/r1b/data.py#L269-L321) 则明确以物理 xc 计算统计，`train.py` L87–89 实际传 xc_phys。正确公式是 $d_{norm}=(y_{phys}-H(x^c_{phys})-\mu_d)/\sigma_d$。原实现是 $y_{phys}-H(x^c_{norm})$。META 读共同 h_norm 但 y/d 置零，因此不受该错误直接影响；真实测量的有效贡献尚不能由旧试验裁定。举例（假设，非真实样本）：y=290K、物理 H=289K、归一化 H=0.3、mu_d=0.179K、sigma_d=3.454K；正确 d_norm≈0.238，旧≈83.8。因果影响待重训确定。
2. **留出站跨周期身份错误（独立评分问题）**。[V1 metar_view.py L61–76](https://github.com/jialiangZ/offgrid-da/blob/3870194932b279ab68bbbcbe9ed8f2ff831f641f/src/offgrid_da/dataset_v1/metar_view.py#L61-L76) 在每个周期用该周期记录的唯一站名重新构造 stations 数组及局部 station_idx；[r1b/obs.py L90–125](https://github.com/jialiangZ/offgrid-da/blob/3870194932b279ab68bbbcbe9ed8f2ff831f641f/src/offgrid_da/research_v2/r1b/obs.py#L90-L125) 只返回局部索引；[评分器 L130–161](https://github.com/jialiangZ/offgrid-da/blob/3870194932b279ab68bbbcbe9ed8f2ff831f641f/scripts/research_v2_r1b_score.py#L130-L161) 按该整数跨周期累计 station_acc 和 unique stations。因此旧报告 5,150 个“留出站”及 station-equal 指标不能用作全球唯一站点统计（冻结名单为 1,137 heldout、4,748 context；实际覆盖数须独立按站名核验）。原报告等权 SSE/时序 bootstrap 不直接依赖此局部 ID，但仍须完成逐周期身份、角色与分母核验，不先声称新的等权结果。

**旧历史不重写：** 原 `R1B_INCONCLUSIVE` 及数值表保留；新增研究复核/勘误，标记其 REAL 物理新息归因解释 `INVALIDATED_BY_UNIT_BUG`，跨周期站数及 station-equal 评分 `INVALIDATED_BY_STATION_ID_BUG`；旧 NC/META 工程证据/原始权重、全局记录保留为待复核参照（不宣称所有历史指标均无效）。依 AGENTS.md 仅在原报告顶部添加短指向，注册表中追加勘误/后继阶段，保留原历史行。不得追认通过或删改旧实验。

## 1. 边界、资源与前置绑定

- 读 [AGENTS.md](../AGENTS.md)、[原 R1b 协议](RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md) §§1–6、日志索引、注册表。检查工作区/HEAD/origin、任务、设备。安全快进到此计划的交付版本；若存在脏工作区/并行作业，使用单独 worktree 保留原件，禁止 force push 或重复作业。
- 仅 R1b 的 `r1b_fit` 2018–20 4,384 周期（各相位1096）、`r1b_eval_context` 2021 1,460（各相位365）、`r1b_eval_heldout` 2021 评分专用 METAR 视图；其他用途继续拒绝。**2008–2017、2022、2023 数值读取/重哈希=0，2024+ 不访问**，禁止打开旧 native/R0/DA 其它读取路径，D5/V1 发布件、统计、日历和门禁不改。D5.3b 原 SEALED / 作废件 / 后继证书 / CURRENT / READY_FOR_D5 / NC_READY 字节与签名不变，OPEN 不存在；只校验允许的元数据及无 opener 负测试。继承原 R1b 截止：t−6h < obs ≤ t，到报≤t+30min，固定站划分/7组别名、METAR位置异常规则 `20200918T18Z` 排除271记录/20站保留周期、不新增其它观测筛选。源缺档原样记录，不补下载。
- 冻结 A0 s42 原 EMA best `8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3`（4,209,880 参数），旧 META s42 EMA best `d10edc7bb7882187b9f0193af2642b276676c0379ffcbf6680cb6fbec984a922`，旧 REAL s42 `adcd9e5ed881f5568e54279d96d7563094a3a7517bcbde4ce7bc5b563fb32e98`。实际文件以旧清单及 SHA 校验，读旧权重/逐周期 SSE 只读；**旧 REAL 只作历史诊断，禁止 warm-start**。十年统计 `f5c5902a…` / 权重 `78468c70…`；s42 观测统计 `f17ca2d67040a1139deb91faf9b4ec93f1911cf5d866cfdf75b41ce8fb89f7f2`，固定288 ID sha `b2cb39d87de381bccb592b08e825917a267858ea12a10aecf0374cc0391ed9f7`；静态 SHA、原四臂（BG/NC/META/REAL）、训练顺序、初值及 V1 manifest 按旧协议锁定。
- 背景为固定 AIFS-single-1.1 +6h（N320→0.25°→7×7 box→1.5°，121×240，82通道）；训练评价仅同周期 ERA5 分析误差，retrospective；无实际 AIFS 调用或 future target。DA `ObsIncrement` 385,204 参数、96维、4头、METAR 6槽 K80、ACARS K48、Drifter K24、1000km、2×2 patch、同模块/参数/初始化/优化与损失，不改变结构、KNN 或数据处理。Td 数值两臂原样置零，本轮不顺手启用。
- 实验独立 HDD 根 `outputs/research_v2_r1b_fix/<UTC-run-id>/`，旧 `outputs/research_v2_r1b/20261225T182136Z/` 只读，绝不修改旧 checkpoint、统计、日志。先提交 `protocol.json`，绑定计划/代码 SHA、输入、种子、同配方训练顺序、旧产物 SHA、实际日期/阶段、预算及拒绝条件；实现/测试在数值阶段前提交。新实验的恢复和缓存入口必须重新验证签名，不把旧错误 REAL 派生缓存当作新候选数据。

| 阶段 | 新增 GPU·h 硬上限 |
|---|---:|
| F0 修复与合成回归 | 0.2 |
| F1 统计复核、身份/敏感度/成本门 | 0.3 |
| F2 正式单种子验证训练 | 5.0 |
| F3 全量评分、回归收尾 | 0.5 |
| **合计** | **6.0** |

实际使用只按新增账本记录，失败/冒烟/重试也计入，不拆分排除。旧 R1b 每臂正式约3.29 GPU·h，因此**不能默认能够重训 META 和 REAL 两臂**：优先严格验证后复用旧 META。若复用不通过，须用实测端到端最坏开销证明两臂符合 F2 ≤5h、合计 ≤6h 才可重训两臂；否则 `BLOCKED_RESOURCE`，不减 epoch、验证频率或分母、不擅改预算/配方。F1 以真实计时含所有余下评估（F3也要预算）进行预测，超限前停。

仅物理 GPU 2/3 独立单卡队列；有独立核查任务时充分利用空闲两卡，科学前后依赖不提前启动；GPU 0/1 禁用，任何 GPU 测试计并发。CPU≤4 worker/任务、合计≤8、MemoryHigh≤48 GiB、共享 HDD 约50 MiB/s 按现场负载，HDD 新增峰≤5 GiB、NVMe/外部科学下载=0。长任务用 tmux、锁、pipefail、退出码、STOP/BLOCKED 与同配置恢复，记录准确命令和每段 GPU 时间。阶段断言失败立刻停、保留证据；正式阶段门失败不得自作主张重试；开发阶段在正式门之前最多两次与科学合同无关的工程修正，计账并记录。超过上限或正式门失败立即停交研究端，不能把科学失败当调参依据。真实门禁/资源不合格禁止向下推进。

## 2. F0｜最小代码修复与可独立复算的测试

### F0.1 双口径背景等价值

在 `src/offgrid_da/research_v2/r1b/model.py::ObsIncrement` 或独立兼容实现，返回两个具名字段，明确物理单位和有效掩码：

- `h_phys = H(xc_phys)`：使用真实物理场、V1 周期经度双线性与 ACARS log-p 插值、1050 hPa 钳制（其它规则不变），K/Pa/m·s⁻¹。这是唯一允许从物理 y 相减的量。
- `h_norm = H(xc_norm)`：原 R1b `_hxc` 的逐位一致实现（先原样对 xc_phys 做 state normalization 再插值，保持各层各自的 μ/σ，**不要把插值后的物理量简单用单层 σ 替代**），仅进入原有背景条件特征维。
- 各源标准化 y、d 分开：REAL 的 `y_norm=(y-mean_y)/sigma_y` 不变，`d_norm=(y_phys-h_phys-mean_d)/sigma_d` 仅有效值/支持算子 mask 后保留，其余与原填充规则一致。META 在送 encoder 前 y/d 均为0，原则不计算数值新息，保留 h_norm 和原 metadata/token order。Td 两个数值特征仍为0、无算子。三源物理新息不得有归一化 h 混入；不对观测值或新息新增裁剪、强制限幅、值相关筛选或标准化再拟合。新增字段只改变正确性、不新增可训练参数。保持原训练输入维度25/30/18、模型 state_dict、参数初始化、分支输出与掩码不变。

### F0.2 留出站评分器最小修正（独立于训练）

旧 V1 周期文件中 `station_id[station_idx]` 才是稳定站点身份。修复仅在新 R1b-fix 的 heldout 数据返回/评分路径：把局部索引映射回真实站名（或由冻结全局站名映射得到的稳定整数/不可逆审计 hash，不能用每周期数组位置），保存逐周期 (sample_id, station_id, variable) 键，分组以真实站点+变量+臂的元组，不用易碰撞的字符串分隔。角色、别名排除和原 1h 评分窗口不变；站点 ID 不进入任何模型、标准化、训练/选模、context 缓存。不修改 V1 冻结视图，不重新划分站点。对每个 2021 目标周期，验证模型和 heldout sample_id/time 相同；context 与 heldout 真站名交集为空，heldout ∈ 原冻结名单，核对全年的唯一样本/站名并与原 1,137 名单 SHA 一致；若不符，附证据停止。旧报告 5,150 的原因用两个周期不同局部索引对应同站、同索引对应不同站的合成单测重现。保留按报等权与按天 pooled SSE 口径；按站等权重算（先各站 MSE 再平均开方）；跨臂各变量同报文 mask/den，禁止按模型各自缺件筛样。**原报告站数和 station-equal 不得当作有效历史对照**；按报等权历史量待对账，可比较同记录/分母的重算。用于评分的 station_id 只保留 HDD 与匿名汇总/hash，不随 GitHub 导出站点报文。

### F0.3 硬测试（合成与真实冒烟）

1. 合成常量温度/风/MSLP 与不同压力层可解析场，包含经度接缝/极区/恰层、log-p 插值、1050hPa钳制和无效mask；逐变量包括 ACARS 与 Drifter、METAR 各槽（包括 Td 不支持），以独立 V1 `state_equiv` 在物理场上算 h_phys 和物理 d，再标准化，比对实际送入 encoder 的 y_norm / d_norm / h_norm（不是只测独立算子）。旧错误实现须在已知合成用例失败、新实现通过；无归一化减物理量。已知温度示例明确约0.238而非83.8。物理插值对独立 float64 参考用 rtol≤2e−6、atol≤1e−5（各自物理单位）；最终 normalized d 对参考用 rtol≤1e−5、atol≤2e−3（容纳 float32 尤其气压的舍入），报告实际误差，不能把量纲错误当容差；合成精确值还要验证明确期望。任何非有限有效值、新息支持/掩码错配均失败；按源变量报告 d_norm 分位数、均值/标准差、极值与 >10比例，并核查异常，但 P99<10 或固定温度/气压范围**不是对极端天气的硬过滤/数据删除规则**。
2. 同 seed 初值、同输入下 META 原/新实际 encoder features、输出、可训练参数梯度逐位同（至少有非零的头部和编码器梯度的已预热状态）；改变合法 finite measurement 数值（包括极大但不触发既有输入 finite gate 的值、所有有效槽、y/d），固定 mask、token/KNN，META 输出/梯度不变，REAL 至少在启用非零头后的敏感度不为0。NaN/Inf 仍按既有数据门拒绝，勿把“任意扰动”误解为允许非法观测。
3. 逐位空观测全82恒等、无邻居 patch 增量=0、A0 权重/缓冲区 hash 不变、U 参数数/键顺序/初值 SHA、精确恢复与新签名拒绝旧错误 checkpoint、训练/评分守卫等全通过。原 D5/R1b 相关专项与离线回归；报告实际 pass/fail/skip。固定真实根合法 kind 负测试、2022/23 opener=0，测试不得写旧根。F0 产出差异清单、单测结果和独立复核勘误。若计划之外新的科学缺陷，停止单独裁定，不顺带修改结构/数值规则。

## 3. F1｜统计复核、META 复用及训练前资源门

- 使用 s42 同固定288个 2018–20 训练侧周期（每月5/20日×四相位），冻结 A0 和 V1 数据/统计合同，由独立物理算子累积并核对每源每变量 y/d n/mean/std（以同合同 mask 和数值域），验证锁定统计 SHA，不重写旧统计、不拟合 2021 或 heldout。相同计算路径的统计须逐位再现；若独立实现不同浮点累加，用 rtol≤1e−6、atol≤1e−6（各物理单位），记录 max relative/absolute、n/mask 与物理单位；对不匹配禁止悄悄重签/替换。存 `obs_stats_replay.json`（所有变量、误差与物理单位）。
- 复用原 F0/B2 固定 smoke IDs（2018-01-05、2020-07-20 四相位作为 train；2021-01-05、2021-07-20 四相位作为 eval-only）。在固定合成与授权 train 样本上，用非零输出头或先训练至少2–3步后，再实际验证观测扰动/可微 measurement 张量的 $\partial L/\partial y_{phys}$（对有效支持变量、只在 train 临时测试）；初始化时零头导致初始输出与 NC 相同、深层梯度可能为零，不以首步零梯度误判。需证明各源合理扰动令 REAL output 改变且 finite，观测分支与编码器梯度非零、合理量级、冻结 A0 无梯度；记录每源梯度分位数，无随意设定的新数值硬阈值。META 对同样测量扰动的输出和 U 梯度逐位不变；测试签名后丢弃所有 smoke 权重，正式重置同 seed 初值。训练顺序/天气样本与旧 s42 完全一致，保留 METAR 已签位置过滤。
- **META 复用判据**：旧 EMA best/RAW-last checkpoint SHA、模型配置/所有统计/样本序列逐项匹配，旧版 META 与修复版 META 在锁定测试样本的输入特征、forward、非零梯度更新及 optimizer/EMA 结果逐位一致；同一确定性核上重放固定 2021 全1460的旧 META 逐周期物理 SSE/旧选模记录（与旧 s42 NC 参照一起）；如果开销可控，F1完成全量重放，否则必须先用固定 train/eval smoke 确认逐位一致，完整1460重放移到 F2 一次性验证（计入5h且**在正式 REAL 训练前完成**）。任何差异须定位，并仅在满足预算和相同合同时重训 META；若只是验证端算术/站名归并改动，用旧、新同模型前向与旧正确 global SSE 对账，不能因站数变化认定训练不等价。若不通则 BLOCKED，不降低证明要求。复用后以旧 META 作为固定 matched reference（无新训练），登记 `META_REUSE_VERIFIED`，绝不复制成伪造的新训练产物。
- 留出身份扫描只经授权2021 evaluator，逐周期真站名及角色对账，汇总名册大小/有效报告站数/别名/逐变量计数和 sha，和旧 report-weighted 分母交叉核对。尽量与同一验证 replay 共用读取/计算；如果5,150局部索引错误之外实际名单或角色不符，BLOCKED 而非换样。执行时间计入阶段开销。
- 端到端测费（训练128步真实数据、必要 F3 一次评估成本预测；已完成 full replay 可直接计费，非必要不重复全量验证），估算 REAL 43,840步 + 每轮完整验证 + 最终评分 + 测试 + 若需重训 META 的总 GPU·h/HDD；使用旧 s42 3.29h 实测作初始锚但不保证速度。F0/F1 GPU累计≤0.5h、F2≤5h、F3≤0.5h；若不够按预算门停止。不为满足预算删保护/留出评分。
- F1证据：`physical_feature_equivalence.json`（独立合成/真实参考）、`obs_stats_replay.json`、`sensitivity_gradients.json`、`meta_reuse.json`、`heldout_identity_audit.json`（真站名集合与角色审计、原局部索引错误复现）、`resource_bench.json`、访问门和回归。全部通过，且 F2/F3 预计预算内，出 `R1BFIX_READY_FOR_S42`。META 全量重放若延期至F2，必须另设 REAL 启动前门。

## 4. F2｜单种子严格匹配重训（仅 seed42，≤5 GPU·h）

| 实验臂 | 处理 |
|---|---|
| BG | 共同 AIFS 背景，原物理数据 |
| NC | 同冻结 A0 s42，原分数≈0.9146292426，物理 T2M≈0.374904 K |
| META_s42_fix | F1/F2 证明逐位等价后原 META s42 EMA best（≈0.9130958890）只读复用；若不等价仅在原预算内且同合同允许重训 |
| REAL_s42_fix | **从原 seed42 初值重新训练 U**，物理新息正确，其它不变 |
| REAL_s42_old | 只保留已有报告/权重作为非主比较的错误版诊断；不训练、不增跑 |

配置严格继承 B3：2018–20 全 4,384×10 epochs=43,840步，batch1，原 seed42 初值/epoch order SHA，AdamW lr3e-4、wd.01、betas(.9,.999)、eps1e-8、clip1.0，warmup500→cosine floor .05，EMA .999，FP32/确定性核，仅 U 更新，原完整 normalized ERA5 全82面积加权 MSE 与冻结十年权重。不早停、不得在看到结果后缩短/延长、换配方/网络/数据、调整阈值。每个 epoch 完整2021、按原最小 EMA composite 选 best（平分取较早）；输出 RAW/EMA/best/last、同更新步对照旧 META（若重训严格对齐）。用户要求先单种子，不执行 seed43。

记录每 epoch 训练 loss、各源增量与梯度、learning rate/grad clip、观测输入/新息分位数、输出增量 RMS、验证指标、模型/底座 SHA、预算。观察 REAL 与 META loss 是否分离，**此项为诊断而非硬门**；不以曲线相异就宣布有测量贡献。新 seed42 best/last 自己路径，包含架构/版本绑定/optimizer/EMA/RNG/step/order、精确恢复，不把原错误 REAL checkpoint 当有效恢复。出现硬断言或超预算退出；正常完成后进入 F3，不再追加训练。

## 5. F3｜2021 全量开发验证与单种子裁决（≤0.5 GPU·h）

在同样 1,460周期、四相位、82通道、面积及权重上，对 BG、NC、锁定 META、新 REAL best 重放同物理单位和共同分母（全量评估可在同一次 A0 前向共享特征）。仅可使用已签原 per-cycle SSE/分母作逐位核对和复算，不能读取旧错误 REAL 派生缓存冒充新模型。核对 REAL selected-best 每周期 SSE、META 旧选中 EMA 验证结果和 NC anchor，留出评分必须使用**修正后的真实 station ID**，在同一套有效记录上共同计算，与旧按报等权结果（若同记录和分母）对账。必要时同步输出 RAW-final 对照，不为了无关诊断追加昂贵前向；需要更多预算则报告。

**固定主指标**：同原 R1b，$J=\sqrt{\sum_c w_c SSE_c/(D\sigma_c^2)}$，先池化 float64 SSE、同面积分母再开方，不平均日 RMSE。REAL_fix vs META、REAL_fix vs NC、META vs NC、REAL vs old REAL（仅已有可匹配证据时，诊断）均给相对收益 $100(J_{ref}-J_{real})/J_{ref}$（lower J 更好）。7日连续循环日块 bootstrap 5,000次 RNG20261223，共享天气/日期和4相位，池化后重算，分别95% CI；同时报3/14日块敏感性。仅 seed42、不独立年份，区间不包括种子总体/选择偏差。

**保护项**同 R1b vs 同 seed NC：T2M/U10/V10/MSLP各 RMSE 退化≤0.5%，海洋×06/18Z U/V10 各≤1%；其它组>1%或同变量连续≥3层各>1%不能自动通过、交研评审；报告 best/last稳定性（last-best>0.3%，或上限时末两间隔改善≥0.1% 标不稳定/人工复核），底座 SHA、空邻域不变、有限、新模型可重载。比较 REAL 与 META 及 NC 各物理变量/13层/陆海/四相位/季节、三源覆盖、缺档、分层共同分母。

**留出 METAR**：按真实冻结站名（先纠正5150错误，不猜实际覆盖数）逐时刻同一合规报告，T2M/U10/V10/MSLP（Td仍不评），窗口 t−1h<obs≤t、receipt≤t+30min、共同 mask；report-weighted 和 station-equal 各先池化 MSE 后开方，独立记录唯一站数、逐变量报告数量、覆盖和年龄≤30min敏感性。按日 paired 7日 bootstrap 95% CI；如果 ERA5 改善而 heldout T2M 受损，必须呈现，不因错误版旧REAL退化幅度缩小就宣告通过。ERA5自身可同化观测，留出是输入隔离，不等同完全独立真值。

**机制诊断**：计算 REAL_fix/META 同周期物理增量（相对 NC）按通道/组和固定网格权重的 cosine similarity/RMS 比值（单位不混合；零范数标 N/A，不除零）， 82通道/组分层的实际观测邻近/无邻近收益（各自相同分母）；创新 percentile、值通道扰动敏感度、梯度与损失分离。不能由这些机制诊断直接证明架构因果瓶颈。

### 5.1 互斥裁决（先检查工程、预算和数据，再科学门）

| 状态 | 判定 | 行为 |
|---|---|---|
| `R1BFIX_PASS_S42` | 工程/数据/预算全部通过；REAL vs META 主 score 改善 **≥0.01%** 且 95% CI下界>0；REAL vs NC 改善>0 且95% CI下界>0；REAL相对NC留出T2M report-equal 与 station-equal 点估计均不劣于NC、无明确反向证据；所有硬保护、稳定性、组/层复核无未决风险 | 仅表示单种子开发快验过门。保存研究快验权重与证据；交研究端决定是否另授权seed43。**不冻结双种子候选，不自动R2** |
| `R1BFIX_INCONCLUSIVE` | 工程通过，无明确负科学收益，但主比较 CI跨0、点改善<0.01%、REAL vs NC正效应未确认、留出支持不足/冲突，或组层/稳定性风险未消除 | 停止沿原结构自动重训，保留实验。交研决定是否诊断垂直 query、广播上下文、全局ERA5监督等；本轮不新增实验 |
| `R1BFIX_FAIL` | 数据/正确性不合格且本轮不能合法修复，或 REAL vs META/NC 明确负收益（CI上界<0）或硬保护失败 | 停止、保留详细原因；工程失败和科学失败分开记账；不得宣称测量归因有效 |
| `R1BFIX_BLOCKED` | 签名/门禁/身份异常、资源不足、预算超限、复用失败且重训超预算、未完成或其它工程阻断 | 按安全停点保存，不能用未完成结果裁定科学成败；等待研究端处理 |

单 seed 中正效应条件未过，即使 paired CI 非零但量级过小，仍不自动宣告成功。若 FAIL/BLOCKED 与其他条件并存，硬工程/数据/资源状态优先、科学条件不作终判。两 seed 共同确认及 R2（48周期+6h）需要各自后续计划、明确批准。2022 / 2023 数值继续封存。

## 6. 交付

- 建立独立实现/可复跑入口（建议 `scripts/research_v2_r1b_fix_{prereg,audit,train,score,decide}.py`；待实现，不声称已存在），最小 diff，保持旧 run 可用，必要时用 pinned 原版用于参照；签名/缓存隔离。阶段提交并推送；不得更新 V1/D5 发布代码的签名覆盖文件或重签；本次是 R1b 新代码与独立评分改动，不改旧协议。
- 报告 `docs/experiment_logs/YYYY-MM-DD_research_v2_r1b_fix_运行记录.md`、`YYYY-MM-DD_research_v2_r1b_fix_新息修复快验报告.md`，独立小表 `research_v2_r1b_fix_tables/`；附 F0–F3 累计账本、复用证明、真实站名身份/分母纠正、逐周期物理 SSE/CI、小表、训练曲线、机制诊断、模型及原件 hash、测试、所有偏离。大权重/逐周期原始证据留 HDD 并提供 SHA/相对路径，禁止上传原报文、密钥或大件。原 R1b 报告顶部仅增加明确勘误指向，历史正文/数字/阶段保留。更新唯一实验索引与注册表（签署事实，不带事后改门的结论）。
- 最终核验未变的 A0/V1/D5 签名，2008–17/2022/2023 数值打开0、2024+不访问、R2未启动，GPU2/3自身任务清理。交接包含实验ID、阶段/裁决、当前→下一负责端、branch/plan/code/delivery SHA、提交/推送/运行/评估/复核状态、报告/证据位置、资源、准确复跑与恢复命令、未核实项、候选/未冻结原因。远端核验可读。

**STOP：F3 完成或任一阻断后停下。仅允许 seed42，禁止自动启动 seed43 或任何 R2、预报技巧、循环、封存解封和新架构训练。**
