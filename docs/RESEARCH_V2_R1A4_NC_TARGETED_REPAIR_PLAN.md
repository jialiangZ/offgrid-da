# Research V2 · R1a.4：Arches NC 定向退化诊断与修复执行协议

2026-12-24 ｜ 实验 ID `research_v2_r0_r1a`（续接 R1a.4，独立子运行）｜ 研究端基准 `main@a33665fb42233464f1d3bfd47eaf6ccba796d19f` ｜ 前轮最终交付 `d5ce528726ceacf6778609267d5a55dc21808c89`。

**执行边界：用户将本计划交给服务器 agent 后，依次执行 P0 → D1 → D2 →（必要时 D3）→ D4。D2 若两种子均过门且目标层系统退化解除，不执行 D3。禁止重新训练全 Arches、Small NC、A1 或其他架构，禁止开启 R1b/DA/R2–R5、预报技巧评分或独立 2023 测试。GitHub 文档推送本身不触发任何作业。**

## 0. 研究问题与为何选择 A0

前轮 [执行协议](RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md) §7、[最终报告](experiment_logs/2026-12-24_research_v2_r0_r1a_Arches泛化与冻结报告.md)、[机器证据](experiment_logs/research_v2_r0_r1a_tables/r1a/)：R0_PASS、R1A_FAIL，未有候选冻结；A0、A1 各两 seed 完成 73,060 步。A0 仍是最值得保留的底座；A1 的 DropPath 0.10 整体较 A0 差，不能作为修复方向；拟合/验证差变小并不足以证明泛化更好。

| 2021 全 1,460 周期（同十年评分合同，lower is better） | BG | old-A s42 | A0 s42 | old-A s43 | A0 s43 |
|---|---:|---:|---:|---:|---:|
| 主 score | 1.004816090 | 0.916394487 | 0.914629243 | 0.916746677 | 0.914439465 |
| T2M RMSE (K) | 0.429807870 | 0.371725117 | 0.374904055 | 0.371857366 | 0.374877218 |
| U10 (m/s) | 0.384194612 | 0.340021038 | 0.337549634 | 0.339926469 | 0.337321666 |
| V10 (m/s) | 0.392194950 | 0.348799598 | 0.346153619 | 0.348916270 | 0.346052236 |
| MSLP (Pa) | 26.055777 | 22.062342 | 21.917204 | 22.049550 | 21.910187 |

A0 两 seed 平均相对 old-A 主 score 收益 +0.222%（7日块区间 [+0.192%, +0.254%]），风和 MSLP 改善，但 T2M 分别退化 +0.855% / +0.812%，超过旧协议 +0.5% 保护线。未达到门槛绝非只需换 checkpoint：已有全部 EMA 验证点中 s42 T2M 最低约 0.374860 K，s43 最低约 0.374877 K，仍高于各自上限 0.373583743 / 0.373716653 K。s42 的 z_100/150/200/250/300 相对 old-A 退化 +1.41/+1.66/+1.89/+1.58/+1.23%，同变量连续多层 >1%；w_1000 单层 +3.53%（s43 +3.66%）。精确数值以机器表为准，不以报告的舍入数裁决。

目标是**保留 A0 的 76 个非目标通道及风场优势，仅修复 2t 和 z_100/150/200/250/300**。先验证低自由度的增量幅度修正是否足够，再尝试极小的冻结特征补偿头。不是预先认定 T2M 的幅度错误，也不承诺消除全部过拟合；若两步都失败，停止并交研究端决定是否修订研究方向。旧 A 是 2018–2020 训练的历史精度锚，而非相同数据条件的因果对照；旧 Small 不重新推理/训练。

## 1. P0｜预注册、恢复与硬门槛

1. 首先阅读 [AGENTS.md](../AGENTS.md)、[前轮协议](RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md)、[索引](experiment_logs/README.md)、[注册表](EXPERIMENT_REGISTRY.md)。核对 `git status -sb`、HEAD、origin、远端 SHA 及在跑作业、tmux、用户服务、GPU、CPU、内存、HDD。保留未提交修改/历史；仅安全快进，否则独立 worktree；无 force push、无重复启动、无旧任务恢复。若已有人执行同类修复，先审计其版本、范围和掩码不变量，不直接重启。
2. 复核前轮 D5.3b/R0 元数据签名及真实根拒绝测试：D5 数据 run `20261221b`，READY_FOR_D5 第20次 `1b6ffde3be94e34fbcb1db8dd51e069d987c1c740e7acf52738dd1c27068d026`、NC_READY `c46743745f7461a13d476e1f10ccb84c65a13a461e3085535006bac8641a027f`；state_stats / loss_weights 文件 SHA `f5c5902a4397dd10327a01a9ad98ce5dc460d662d2aca99b1b7bcfcdecafad9f` / `78468c70dad0c07cc0b17c4d21b5a3836a85b15f978ea89e25957bc883d55aaa`。原 SEALED `bbdf609cb159cf72bcef4daf1594ce23f45b78629518fbfa917d97453e69b113` 与原作废件、后继证书、CURRENT 均沿用 §2 原合同；不重新发布/重签。OPEN 不存在，public loader 拒绝未授权用途；包括新 wrapper 的访问拒绝必须在任何真实路径/IO opener 前发生。复用既有合格证据和签名，不重建全数据或重跑 AIFS。
3. 读取 A0 EMA best（非 RAW、非 last optimizer），只读原件，实际文件与以下 SHA 必须相符。核实参数、4,209,880 总数、82 通道、float32、静态张量及十年合同；先用 signed 2021 共同清单与前轮最终修正后 SSE 对账，再开始新候选比较。绝不把旧 A/A1 当训练初始化或教师。

| 固定底座（HDD `outputs/research_v2_r0_r1a/20261223T144428Z/r1a/`） | SHA-256 |
|---|---|
| A0_s42/best.pt | `8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3` |
| A0_s43/best.pt | `5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990` |

4. 复用 `src/offgrid_da/research_v2/` 的 signed ResearchBinding、统计、正确版本 metrics 和训练/拒绝测试；D5 文件不改、全局 purpose 不放宽。新阶段仅有以下范围：

| 数据角色 | 数量 | 本轮权限 |
|---|---:|---|
| NC train 2008–2017 | 14,612 | background/ERA5 target；D1 固定训练侧诊断、D2 960 周期校准、D3 至多一次固定十年遍历/seed |
| DA train 2018–2020 | 4,384 | 既有已发布统计、报告和清单元数据只读；**不新增数值场读取、拟合或教师推理**（本轮不继承 R0 原生写回白名单） |
| 2021 validation | 1,460，各相位365 | 同一完整清单，仅验收、固定间隔选 checkpoint、分层、诊断；绝不拟合尺度或训练 |
| 2022 / 2023 | 各1,460 | 仅已发布清单/签名元数据及负测试；禁止数值打开、重哈希、评分、软解封 |
| 2024–2025 | — | 不访问 |

背景 AIFS-single-1.1 +6h（原 N320→0.25°→7×7 box→121×240 1.5°），target ERA5，同 82 通道、同静态场、同归一化/单位；仅单周期 t 分析订正。无任何当次观测（METAR/ACARS/Drifter、到报/覆盖率等均禁止读取），因此 arrival cutoff 不适用；无未来场、时间 ID 特征、AIFS 推理或 forecast loss。2021 已重复用于开发选择，2022/23 继续隔离；R0 的 t−6 输入可用性问题保留，所有这些结果仍是 retrospective。

5. 独立根 `outputs/research_v2_r0_r1a/<新 UTC-run-id>/r1a4/`（实际 HDD），独立研究代码/脚本、日志，严禁写旧 run/封存根。预注册 `protocol_r1a4.json` 在任何新增数值运行前写入并提交：本计划路径/commit/内容 SHA，实际代码 SHA，数据/权重/静态/日期及顺序 SHA，精确通道/掩码/公式、组权重、阈值、种子、优化器、预算、并行计划、停止条件。除与结果无关的工程缺陷及有记录的同配置精确恢复外，不事后改规则。

### 资源与运行纪律

累计新增上限 **8 GPU·h**（含 profiling、验证、测试、失败和重复尝试），前轮22.525 GPU·h；如全部消耗则合计30.525 GPU·h。D1 ≤1，D2 ≤1，D3 ≤6；P0/D4 的 GPU 开销从对应阶段未用额度中预留并记账，不额外增加。D3 未触发则不占其额度。HDD 新增并存峰值 ≤5 GiB，NVMe 新增 0，外部科学下载 0。最多物理 GPU 2/3，绝不 GPU 0/1 或第三卡；单进程钉一张卡，GPU 2/3 有空闲且存在独立诊断/对照时可并行；有科学先后依赖的种子不得提前正式训练来填卡。CPU 每任务最多4 worker，合计重任务不超过8；共享内存 MemoryHigh ≤48 GiB 总量，避免 swap；共享 HDD 按当前负载管理（约50 MiB/s共享基准，不凭过去的单次不限速批准自动取消共享约束），不全量预存冻结特征。记录 nvidia-smi、可用内存、I/O、真实吞吐、设备 UUID，实测单个 cycle 与完整验证成本，预估阶段总耗时。前轮完整 1,460 cycle EMA+RAW+分层约499s（旧资源基准，非强制实际性能）。若预算不足，先保留证据并 BLOCKED_RESOURCE，不缩小验证样本或放宽门槛。

所有超过数分钟的任务按 AGENTS.md 在 tmux，唯一 session / 锁 / pipefail / 日志及退出码，设 STOP/BLOCKED 检查。中断只按同一配置、数据顺序和 optimizer/EMA/RNG/step 精确恢复；工程修复至多两次、计资源、不改科学合同。无另行用户授权不改预算。

## 2. D1｜退化定位（不训练，≤1 GPU·h）

**优先读取并重算已有机器证据**，用最终更正后的 `metrics.den_of_mask` 和物理 SSE（不要用旧 `validation_step*.json` 的错误分母或额外乘一次 σ 的历史实现）。同日期/格点/权重/分母保持 BG、old-A、A0 s42/s43 匹配；对缺失统计，只对 signed train 或 validation 做必要只读前向，无新的 old-A train 数据。

- 逐 seed 报 2t：全局、land/ocean、high/low terrain、四季、00/06/12/18Z，bias、RMSE、背景残差与订正增量的 RMS、误差 SSE 改变量、增量与目标残差相关性/符号。用冻结 land/ocean 掩码（与 corrected strata 一致），分层实际面积和 n_cycle；两类 SSE 加总重现全局，禁止分层 RMSE 直接平均。
- 诊断 z 的全部13层，重点 100–300 hPa 的连续退化；保留相邻层和 w_1000 诊断。对 82 通道输出相对 old-A 以及 A0 的差异。对比 2008–2017 固定192训练侧诊断与签名可用的既有 2018–2020 统计、2021 开发验证（季节/相位/背景残差幅度/标准化尺度）；缺历史统计标 unavailable，不打开该年场值。
- 列各通道有效物理损失系数 `w_c / sigma_c²`、组内权重/归一化、平均误差贡献；解释旧/新年代、归一化、EMA、训练日历和配方改变的混杂，不能将相关性当作退化因果证明。历史 Small 风场风险照旧报告，不声称已超过没有匹配重算的 Small。

预期交叉核对而非新增验收门槛：s42 约94%的相对 old-A 超额 T2M 平方误差来自陆地；若海洋完全不变，land RMSE 约需由 0.64144 K 降到 0.63875 K，才能使全局 ≤0.373583743 K。由未舍入分层 SSE/den 重算，报告假设与数值；不据 2021 结果选超参数或改变目标层。D1 输出 `diagnosis.json`、`strata_attribution.csv`、`loss_coefficients.csv`、`baseline_replay.json`；若身份/分母不一致，STOP，不继续拟合。结论不明确但工程通过仍可 D2。

## 3. D2｜冻结 A0 的三参数 residual scale（≤1 GPU·h）

### 3.1 结构、固定样本和拟合

令冻结归一化订正模型给出 A0 增量 `inc_norm`，物理增量 d_c = σ_c inc_norm,c，r_c = ERA5_c − xb_c（同一坐标基准；以 signed decade normalized xb/y 的反变换对齐，避免 fp32 逆变换差异）。只允许以下三个独立系数：2t 的 land 与 ocean 各一个，z_100/150/200/250/300 共用一个。掩码由已签静态场确定，**非数据自适应或时间依赖**。其它76通道直接复制 A0 increment/analysis，不走额外加法/归一化链。

$$
x^c_{new}=x^b+\alpha_{g(c,i)}d_c,\quad \alpha_g\in[0.8,1.2].
$$

D2 唯一拟合 ID：**2008–2017 每年每月5日、20日的00/06/12/18Z，共10×12×2×4=960**。通过可信日历查找精确 ID，按年月日相位顺序、保存 SHA；缺任一不得改日、删样或补下载。两 seed 相同样本与规则。训练侧 960 样本是 A0 原训练子集，非独立留出。无多尺度网格搜索，无 2021 反解阈值或选 α。

每组在全部对应格点/周期以 float64 累积：

$$
A_g=\sum \omega d_c^2,\quad B_g=\sum \omega d_cr_c,\quad C_g=\sum \omega r_c^2,\qquad
\alpha_g=\operatorname{clip}(B_g/A_g,0.8,1.2).
$$

其中 ω=cos(lat)；五层共享 z 系数的权重额外乘冻结的 w_c/σ_c²（合并不同层时保持主指标权重）；T2M 单一通道的常数 w/σ² 可约去。若 A=0 且 B=0，α=1 并标无辨识；A<0、非有限或 A=0 但 B≠0 均为工程错误停止。记录未截断值、最终 α、A/B/C、样本数、面积、权重与拟合前后训练侧 SSE。D2 不更新任何原参数、optimizer 或 EMA。

### 3.2 验收与单次前向复用

s42 首先完成 train-fit、锁定系数文件 SHA 后才运行 D2 的 2021 完整校验（P0/D1 的独立诊断不可进入拟合函数；任何 2021 样本均禁止拟合）。每个 2021 cycle 同一次冻结 A0 forward 同时生成 A0 与新输出，直接按最终 float32 物理变换、float64 SSE 汇总评分；可用 C−2αB+α²A 计算审计预测，验收以真实输出为准，报告浮点差异。系数全1时，以及每个候选的76个非目标通道，increment/analysis 在固定设备与确定性核上逐位等同 A0；含 norm/physical、重载、聚合 SSE/den 的不变量。不能以简单 `inc * 1` 或全通道 `+0` 的理论恒等替代逐位测试。

按 §5 s42 门槛裁定：
- 硬门已过且目标 z 组/连续层退化复核标记消除：同配方、独立拟合 s43，若两 seed 与 bootstrap 均合格转 D4，不做 D3。
- 任一 seed 硬门或目标 z 组/系统性退化复核标记未解决，或两 seed 的区间未过：D2_FAIL / INCONCLUSIVE，允许 D3（先完成/核对 D2 的资源、工程门）。
- 若 s42 硬门及目标层检查通过但仅存在非目标通道人工复核标记，仍按同配方执行 s43；双种子完整验收后进入 D4 交研裁定，不得为消除标记扩展目标集合。
- 身份、门禁、有限性、实现或预算失败不视为科学失败，不自动启动 D3。

产物 `calibration_fit_ids.csv`、`calibration_sums_s{seed}.csv`、`scale_s{seed}.json`、`d2_cycle_sse_*.npz`、`d2_decision_*.json`。每次 fit/验收的入口都须显式拒绝本轮未授权的旧 r0_native purpose。新配方标记 A0-CAL，不覆盖 A0，未执行的 seed 明确 NOT_RUN。

## 4. D3｜冻结特征、极小定向补偿头（仅 D2 科学失败时，≤6 GPU·h）

### 4.1 结构约束

[ArchesStyleNC / OutputHeads](../src/offgrid_da/models/nc_static.py) 的 `forward` 已返回 `features` [B,14,61,120,96]。现有 upper linear 在 13 个压力 token 间共享同一 W，**解冻现有 geopotential 行不能只改五层**，梯度掩码也不能保证 AdamW decay/EMA 不改变冻结行。因此不修改现有 heads，不采用 mask-gradient 解冻；以原 A0 EMA（非 D2 或旧 A）为底座：

```mermaid
flowchart LR
  X["xb norm + frozen static g"] --> A["A0 EMA: entire backbone and original heads frozen"]
  A --> I["original increment + analysis: 82 channels"]
  A --> F["detached decoder features"]
  F --> H["6 independent zero-init Linear(96,4) patch heads"]
  H --> T["2t + z100/150/200/250/300 only"]
  I --> O["copy 76 non-target channels bitwise"]
  T --> O
  O --> N["new increment / analysis (82 channels)"]
```

每个目标通道一组独立 Linear(d, PATCH²)，d=96, PATCH=2，共 **6×(96×4+4)=2,328** 可训练参数；仅选对应 surface token=0 与依据冻结压力列表解析出的五个 pressure token。目标层名映射从 CHANNELS/pressure levels 解析并测试（不假设排序），保持 61×120 patch 至 121×240 crop、经度/纬度、单位与原 `OutputHeads` 一致。对所选通道在 normalized increment 上加 δ，analysis = xb_norm + increment；非目标直接复制 base 结果。全0 初始化时需整个82通道 bitwise identity（含 signed zero；可用明确零分支但必须不切断训练梯度）。A0 冻结 eval/no_grad、features detach；optimizer、EMA、state_dict delta 都只含新 2,328 参数；冻结原始全 model 参数/buffer SHA 和旧权重文件 SHA 必须始终一致。不得训练全 Arches、增加其它分支、层或通道，不改变 prior 合同、静态场与数据。

### 4.2 唯一配方 A0-HEAD

- seed42 先行，只有单种子硬门和目标层退化检查及稳定性合格才以 seed43 完全相同方案复现。两个 seed 各加载自己的 A0 EMA。禁止混用 A0-CAL s42 与 A0-HEAD s43 或选择不同配置。
- 训练 **2008–2017 NC train 完整14,612 周期、最多1次遍历/seed**，batch1、FP32、固定 seed shuffle（顺序 SHA 预注册，既有确定性核），AdamW，仅新 head，lr=3e-5，wd=.01，betas=(.9,.999)，eps=1e-8，amsgrad=false，梯度 clip 1.0；固定 warmup 200 updates 至 3e-5，之后 cosine 降到 0.05×lr，EMA decay=.999，仅新 head、初始为0；不启 DropPath、数据增强或额外正则。头部训练以六通道 normalized MSE 的冻结 w_c 加权（除以固定所选权重和）及 cos(lat) 面积归一，其他76无梯度、无新的损失项；全82 正式验收仍按原合同，不用六通道局部 loss 代替。
- 每3,653 updates 在完整 1,460 cycle 检查一次（四个固定评估点，step0 A0 锚点只用于对照，不作为新候选）。checkpoint 仅以完整82 EMA composite 最低选取，平分取较早；不能挑 T2M 最佳或挑有利相位。既有 patience=3（相同早停规则，记录是否早停；上限不变）。评估保存 RAW/EMA、全部 guard、训练侧固定192 的 fit/val gap（只诊断），记录学习率、梯度、head norm、修正幅度、best/last/稳定性。不得根据中间2021 调 lr、权重或增加 update。
- 先在合成及前轮已签 fit-192 按日期升序前8个授权 train 样本测试：zero-delta 全82 identity、非零单层路由、梯度仅新 head、一步 optimizer/EMA 后原权重及其他76通道的增量与分析 bitwise invariant、重新加载后一致、finite、恢复 exact（包含 RNG/optimizer/EMA/order/step）。smoke 权重丢弃，正式从零头开始。冻结特征每步生成和丢弃，不落全量缓存；避免无意在 eval 产生 backbone 状态变化。
- 前轮单次完整73,060步 A0 约5.42/5.55 GPU·h；D3 上限虽只有其1/5步/seed且无 backbone backward，仍需实际带完整验证/测试的成本估算，不达预算不启动。记录最长可接受用时，不自动减样或再训。

每次验证都要求76通道的 identity 和完整 denominator；若任何非目标字段有变化，不接受修复。全量直接评分+新进程重载复现 best、两 seed 同配方。D3 的科学失败为最终止步，本计划无 D5 或更大训练。产物 `head_config.json`、`head_identity.json`、`head_validation_curves.csv`、`head_training_blocks.csv`、`d3_cycle_sse_*.npz`、`d3_decision_*.json`、只读新 checkpoint（base SHA+head 独立 state_dict+EMA+恢复信息）。

## 5. D4｜原门槛不变，冻结或停止

### 5.1 评分

`score = sqrt(sum_c w_c * SSE_phys,c / (den * sigma_c²))`；纬度 cos 权重、全部时间 SSE 和面积分母先合并、每通道物理 RMSE；组内 RMS按组权重和归一；正确的分层分母。严格同 1,460 cycle/四相位/格点与签名合同。对照 BG, old-A s42/s43, A0 s42/s43, A0-CAL 及若实际执行的 A0-HEAD；历史 A1/Small 只作现有报告说明。所有目标和非目标逐通道、pressure profile、T2M 陆海/高低地/四季/四相位、U/V10海洋×06/18Z（730 cycle）均报告，不能以不同比较分母直接相减。输出旧 A、A0、candidate 的配对绝对差与百分比，附单位。

**单种子硬门完全继承前轮§7**：
1. 相对 BG 主 score 改善 ≥0.1%；同种子 old-A 改善 ≥0.1%；采用全精度实际证据，不用本计划四舍五入数值。
2. U10/V10 各自不得劣于 BG；相对同种子 old-A 的退化 ≤0.5%；T2M/MSLP 各 ≤0.5%；海洋×06/18Z U/V10 各 ≤1.0%。T2M 精确上限约 s42 0.373583743 K、s43 0.373716653 K；A0-CAL/HEAD 还须满足本计划 76通道逐位不变与所有已授权接口不变量（不能靠牺牲风场换 T2M）。
3. D3 last EMA score 相对 best ≤0.3%；若到训练上限后末两个验证间隔累计改善≥0.1%，或 best在末验证步且末间隔改善≥0.1%，标 INCONCLUSIVE，不额外加轮。D2 未迭代训练，训练末段稳定性判据 N/A（A0 原稳定性证据保持），必须验证锁定系数/重载/结果确定性。两配方均需输出有限、每种子精确复现和同协议。
4. 其它组任一相对 old-A >1% 或同变量≥3相邻压力层每层>1% 都按原规则人工复核；**不是原硬门的事后数值修改**。本轮若 z 组仍触发 >1%  或 z_100–300 仍触发相邻层标记，认为定向修复未完整解决，在 D2 后可触发 D3，D3 后不能自动冻结；其他未决复核交研究端。w_1000 是非目标单层警报，必须原样保留、核对前轮/新 SSE 与 identity，明确物理风险及 disposition，不能把旧报告中该单层警报自动升级成原协议硬门，也不能静默清除或为了它扩写训练范围。

**双种子硬门**：相同配方 s42/s43 都通过，7日连续循环块 paired bootstrap 5,000 次，RNG seed=20261223，同一天四相位为一组、共享重采索引，先各 seed 重算 score 后平均相对收益；对同 seed old-A 平均收益95%区间下界 >0（与原协议一致），并给 3/14日块敏感性、BG 和 A0 差异及逐通道物理 RMSE。相对 A0 的区间只作诊断，不事后设置新的显著性门槛。2021 是重复使用开发集，区间未校正配方/模型选择、种子总体和独立年份，不宣称独立泛化或 forecast improvement。

### 5.2 裁决与候选清单

| 状态 | 行为 |
|---|---|
| `R1A4_CANDIDATE_PASS` | 同配方两 seed 所有硬门、bootstrap、目标层、工程身份均满足；无未决人工复核。写不可变候选清单，交研究端独立复核；不改默认 NC |
| `R1A4_MANUAL_REVIEW` | 硬门及双 seed 通过，但有未决组/相邻层复核或其他真实风险需研究端裁决；保存候选产物但不声称已冻结 |
| `R1A4_FAIL` | D2、D3 按顺序用尽且未达到科学门，停止；保存所有证据，不再加配方/种子、不调整门槛 |
| `R1A4_INCONCLUSIVE / BLOCKED` | 稳定性/重采区间/证据不足、资源、身份或门禁异常，报告精确原因及当前安全停止点 |

D2 若仅统计区间失败可进入 D3；D3 若仅统计区间或稳定性不确定则 INCONCLUSIVE；不能把未完成/未评分/未复核写为通过。任何原封存异常为 BLOCKED，不继续数值阶段。候选 manifest 必须区分 wrapper 类型、原 A0 EMA SHA、目标头/α 权重 SHA、模型/数据/statics/stats、代码进程/步、全分数与保护项、单/双 seed 判定、reload 与 bitwise 验证、新根只读路径，保留原权重、default NC、历史报告均不动。未决人工复核不自动变 PASS。

## 6. 交付、验收和终止

服务器端实现与取证，研究端拥有本计划及独立复核。预注册/代码+测试 → D1 诊断 → D2 s42(及条件 s43) → 必要 D3 s42(及条件 s43) → D4 冻结/裁决，每阶段提交并推送小证据。建议独立研究模块/脚本，例如 `src/offgrid_da/research_v2/r1a4.py` 和 `scripts/research_v2_r1a4_{prereg,diagnose,calibrate,head,decide}.py`；这些是**待实现**名称，不冒称现成可运行；复用 loader、corrected metrics、现有训练版本和测试。服务器最终给出实际可复跑 CLI、参数、路径、tmux name/恢复命令。

- 专项测试：真实根（不打开）及合成 gate 复核，2022/2023/2018–2020/2024+ 跨用途拒绝、缓存/恢复绕过拒绝；守卫测试无真实根写入；静态掩码分解、float64 sums 与直接解/边界 clipping、A=0、单位/层序、SSE正确/分母一致、逐位保真、优化器/EMA/重载/恢复、版本/候选证书篡改拒绝。跑既有 D5.3b/R0/R1a 专项及离线回归（not slow and not requires_gcs），跳过项分别列出不计通过。
- GitHub 报告：`docs/experiment_logs/YYYY-MM-DD_research_v2_r0_r1a_R1a4运行记录.md`、`YYYY-MM-DD_research_v2_r0_r1a_R1a4定向修复报告.md` 与独立 `research_v2_r0_r1a_tables/r1a4/`；提交 protocol、D1/2/3/D4 小表、版本审计、资源账本、测试、裁决、必要配对充分统计量和大件 SHA/路径。完整数值文件、checkpoint、日志留 HDD；不上传数据/权重/凭证。保留前轮 FAIL 及错误中间表，不改旧历史正文；单一索引追加实际状态，更新注册表的阶段结论。
- 报告精确列出：阶段状态、seed/step/样本数、比较臂及单位、最佳/最后 checkpoint、A0 保真、T2M 恢复量与 z/w风险、资源累计、GPU/作业现场、前轮原件与 seal/CURRENT 不变、2022/23 数值打开 0、2018–20 新数值读取 0、DA/预报技巧评分 0。AI辅助事项、日期、artifact/commit、人工或独立验证方式记入记录。
- 交接：实验 ID、阶段/裁决、当前与接收方、branch/code SHA/delivery SHA/plan SHA、是否已提交/推送/运行/评估/独立复核、报告及证据路径、候选 SHA 或未冻结原因、未核实项与停止条件。推送后验证远端内容可读，索引与实际对齐。

**STOP：无论 PASS、FAIL、INCONCLUSIVE 或 BLOCKED，阶段 D4 报告后停止。本轮只授权上述 NC 修复与验证，不授权 R1b、R2–R5 或 2022/2023 解封，不得自动切换生产 NC。由研究端独立复核裁定下一步。**
