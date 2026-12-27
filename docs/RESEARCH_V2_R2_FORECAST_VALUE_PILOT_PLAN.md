# Research V2 · R2：48 周期 AIFS +6h 预报价值快验

2026-12-27 ｜ 实验 ID `research_v2_r2_forecast_value`（Research V2 R2）｜ 基准 `main@b495a19f8b691413dfd205f4b56d189900f2024a` ｜ 研究端制定、服务器端执行。

**用户本次授权：直接做 R2 固定48周期、+6h 预报价值快验。按 R2.0 → R2.1 → R2.2 → R2.3 执行；只调用冻结 AIFS 与已冻结双种子 NC/META/REAL，使用 2021 开发数据，不训练任何模型。止于先导报告。R3/FVL、R4/DIO、长时效、循环同化、2022/2023 及解封均未授权，不自动继续。**

## 0. 目的、已知证据与主要假设

[双种子 R1b-fix 报告](experiment_logs/2026-12-27_research_v2_r1b_fix_双种子复验与七指标报告.md) @ `27407e7`：`R1BFIX_DUAL_DEV_PASS`，联合 REAL vs META J +0.2283% [0.2222,0.2346]，REAL vs NC +0.3835%；共同2021开发集 T2M +2.52% vs META、+3.20% vs NC，留出站 T2M +1.15% vs META（报文等权），其余七指标中的变量边际收益近零。仅证明单周期分析场的观测数值贡献，**不证明未来预报改善**。R0 的 8/8 原生写回与非零响应仅为 2020 工程诊断，未读取未来 ERA5，不能把其场差当作预报评分噪声。

R2 问题：在同一起报条件、同一冻结预报器中，REAL 相对 META 的真实观测增量，是否改善未来 +6h 预报？相对 NC 是否有 DA 总价值？分析场获益有多少保留/消失/反向，是否对其它变量产生耦合影响？

- 主假设 **H2-pilot**：+6h T2M 的 REAL-vs-META 和 REAL-vs-NC 收益为正，超出实际同状态推理噪声且双 seed 一致。T2M 依据先于 R2 的双种子分析证据选定；不在看到 forecast 结果后更换主指标。
- 七项 WB2 风格物理 RMSE、82 通道、四时相/季节、陆海与已知 MSLP/w1000 风险为共同评价/诊断；J 保留为全状态辅助，不作为唯一论文指标。
- 该阶段不是独立检验，不足以证明长时效、源级归因或因果传播机制；不将低幅度 pilot 阳性夸成论文完整成果。

## 1. 固定 cohort、数据权限与预算

### 1.1 48 个起报周期

此前仓库协议写明 48-cycle +6h 先导但未见已发布的逐 ID 清单。本计划**预先固定**为 2021 每月5日四相位，保证季节/时次均衡（12个日期簇、每簇4周期，四季各12；全年仅48个起报）。不依据已有分析收益、ACARS 状态或未来误差挑日。具体：

| 月 | 起报时刻 t（UTC）|
|---|---|
| 01 | 20210105T00Z、20210105T06Z、20210105T12Z、20210105T18Z |
| 02 | 20210205T00Z、20210205T06Z、20210205T12Z、20210205T18Z |
| 03 | 20210305T00Z、20210305T06Z、20210305T12Z、20210305T18Z |
| 04 | 20210405T00Z、20210405T06Z、20210405T12Z、20210405T18Z |
| 05 | 20210505T00Z、20210505T06Z、20210505T12Z、20210505T18Z |
| 06 | 20210605T00Z、20210605T06Z、20210605T12Z、20210605T18Z |
| 07 | 20210705T00Z、20210705T06Z、20210705T12Z、20210705T18Z |
| 08 | 20210805T00Z、20210805T06Z、20210805T12Z、20210805T18Z |
| 09 | 20210905T00Z、20210905T06Z、20210905T12Z、20210905T18Z |
| 10 | 20211005T00Z、20211005T06Z、20211005T12Z、20211005T18Z |
| 11 | 20211105T00Z、20211105T06Z、20211105T12Z、20211105T18Z |
| 12 | 20211205T00Z、20211205T06Z、20211205T12Z、20211205T18Z |

每样本历史输入为 t−12h、t−6h；原生背景有效 t；真值 **ERA5(t+6h)**，18Z 起报对应次日00Z。所有时间均在2021。期望 48×4=192种 arm/seed 条件如按每 seed 四臂统计，实际 BG 两 seed 共用一次，独立主预测 **48×7=336** 条。48 条 BG 与 2 seed 的 NC/META/REAL；重复与控制额外计量，不冒作独立样本。若发现此前另有正式锁定的 48-ID 用户协议且与本清单冲突，先报告冲突由研究端裁定，禁止自行混用；否则按本文唯一清单。缺件按 BLOCKED，不补日、不删缺档、不中途改变 denominator。

### 1.2 新授权边界（旧根只读）

- 读 [AGENTS.md](../AGENTS.md)、[一致性规范](SCIENTIFIC_CONSISTENCY_CHECK.md)、[R0 原生接口 §4](RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md#4-r02固定八周期-aifs-原生写回冒烟不做技巧评分)、[共同评价规范](AI4DA_EVALUATION_METRICS.md)、[S43 计划](RESEARCH_V2_R1BFix_S43_CONFIRMATION_PLAN.md) 及候选/决策清单。
- 独立 R2 run-id、独立输出根 `outputs/research_v2_r2_forecast_value/<UTC-run-id>/`（HDD realpath），新用途/新签名/白名单。R0 `research_r0_native` 只准其原8个2020样本；R1b 约束不扩大；D5/V1 既有公共白名单和签名原样。本轮不能拿旧 rev6、S43 授权作通用 forecast 许可。
- 允许 48 IDs 的 V1.0.1 已有 AIFS 背景、**当次 context** METAR/ACARS/Drifter（t−6h<obs≤t，receipt≤t+30min，原冻结过滤/角色/缺档规则）、冻结 A0/ObsIncrement 权重与静态/统计；只读这48个 t 对应的 **既有 2021 ARCO 0.25° raw 历史帧** (t−12,t−6)，冻结 constants、forcing、AIFS checkpoint 和 grid weights；ERA5(t) / ERA5(t+6) 仅评价进程按白名单访问。t+6 ERA5不得进入模型/重网格权重拟合/重启动作/选模。t ERA5 也不得用作 AIFS 当前帧。t+6 不读/使用任何观测，无新 assimilation。
- 新读门绑定 cycle、kind、用途、offset/valid/角色、规范路径、内容SHA、已签发布身份及不可逃逸；拒绝未授权帧、t/t+6 raw 输入、非48周期、训练、heldout 进入输入、2022/2023数值等，拒绝先于 opener。保留旧 D5 SEALED / successor / CURRENT / READY / NC_READY，OPEN不存在；2008–2020、2022/2023 新数值读取/重哈希=0，2024+不访问。冻结统计文件只读；2021原件/历史权重/选模原件不写。不为本轮重新下载气象/模型/网格数据。
- 2021历史 90 通道压缩帧合同见 [input meta](../experiments/aifs-background/data_manifests/aifs_inputs_2021_meta.json)、[背景 manifest](../experiments/aifs-background/data_manifests/bg_aifs_2021_manifest.json)。元数据不代表服务器实际文件存在；P0 按实际来源/时间/manifest 和既有校验记录核对。若无逐帧历史 SHA，注明 provenance 限制、在允许的白名单内先锁定已有帧 SHA、用重建背景的独立数值合同验证，而非宣称逐位复现历史输入；无法确认真实来源/文件/权重/校准门则 BLOCKED。禁止联网自动补件。ERA5 旧分片签名可只读继承或在允许范围内重新核验，禁止重建任何年度背景全集。
- retrospective 回顾性设定：保存 ERA5 实际可用时刻/同化窗口/观测到报规则/forecast issue 时钟（未知标 UNKNOWN），尤其06/18Z 输入可能有延迟。AIFS-single-1.1 预训练覆盖 2021，不能称为独立未见数据或业务实时预报。

| 资源 | 上限 |
|---|---|
| 新增 GPU | **4 GPU·h = 14,400 GPU·s**（含真实调试、全部主臂及重复/控制、失败、GPU占用等待；R0 8周期含控制约292s墙时、0.153 GPU·h，仅作为成本参考；先用实测证明剩余额度可完成） |
| 设备 | 仅物理 GPU2/3，最多2独立单卡流程，各自核验 UUID/空闲与内存；GPU0/1 禁用；AIFS 与 DA 分进程/顺序释放模型，不能因并存 OOM 改精度 |
| 主库资源 | CPU workers≤4/任务，总≤8；MemoryHigh≤48GiB，按实际并发共享 HDD 限速约50MiB/s；HDD 新增峰≤20GiB，NVMe/外部科学下载0；按周期流式处理，不保留全量 N320 历史/状态副本 |
| 停止/恢复 | 累计真实秒账本（不沿用/重置旧 R1b 账本），不设碎片化阶段预算。预测不足立即停，不缩水 cohort/arms/重复控制；只允许预算内最小纯工程修正、同协议精确恢复，留痕/重测/重门禁；科学语义或数据异常交研究端裁定 |

## 2. R2.0｜锁定版本和预注册

1. 安全同步，不覆盖用户本地工作；核验 git、tmux、占用、磁盘、数据、现有候选与状态，冻结 protocol.json 及 48 行时间清单（t−12,t−6,t,t+6、季节/时相、角色、实际输入原件 SHA、所有臂绑定、频率、资源、随机引导配置），写 run-id/plan commit/content SHA/代码 SHA；在任何 forecast 数值/target 打开前提交预注册。
2. **候选清单**：[S43 candidate_manifest.json](experiment_logs/research_v2_r1b_fix_tables/s43_confirmation/p3/candidate_manifest.json) @ `27407e7`，sha256 `c5085ad38712734e08ad984d1769057c5d2190da3af8a44cc6b4991803fca8fc`，原决定 SHA `a5a3c280…`，`R1BFIX_DUAL_DEV_PASS`。核验实际权重/模型签名、冻结十年统计/组权重、seed 对应观测统计、V1/D5身份/输入清单、历史全量 J 与逐周期 SSE。下列 SHA 前缀只供人读，完整值按清单作校验：
   | seed | NC（A0 EMA） | META EMA | REAL EMA fix |
   |---|---|---|---|
   | 42 | 8bfdb03a… | d10edc7b… | 37be17c8… |
   | 43 | 5aa38cd5… | d0ee72ad… | 36100b80… |
   两 seed 分别使用自己的 A0/obs stats（f17ca2d6… / 6e33609d…），不平均权重，不挑更好 seed，不训练，不用 RAW-last 新选模，不使用旧 buggy REAL。冻结所有模型 eval/no_grad/inference_mode。在实际 GPU 路径复现48个 archived xb(t) 上 NC/META/REAL 的 lead0 逐周期 SSE（与 S43 完整评分中同 cycle/seed 对账），避免加载错结构/尺度/数值域；误差须逐位或满足原已公布数值合同，差异须有独立证据。
3. 锁 [AIFS contract](../configs/forecast/aifs_single_1_1_6h_contract.json)：AIFS-single-1.1 `6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`，沿用 R0实际 anemoi/earthkit runtime、N320、BF16 autocast、chunks=32、同两帧历史、同版本 remap matrices SHA。不得用 v2 或 ERA5处置未来。记录实际环境，而不是只写理论版本。R0/D4.2 E-v2 阈值 sha `1422a6bc…`，用于背景再生成/零路径核验，不能用于声称技巧信号已超过噪声。
4. 新建最小专用 R2 入口与独立读取守卫、独立输出目录。复用 [R0 worker](../scripts/research_v2_r0_writeback_aifs.py)、[R0 writeback](../src/offgrid_da/research_v2/writeback.py) 的状态构造/合同、[R1b S43 code](../scripts/research_v2_r1b_fix_s43.py) 的冻结模型重载和观测数据；不可直接调用会读取 2020 或启旧评估的旧脚本，也不更改 R0/D5/旧 R1b 运行根及结果。双 venv 进程签名交换只接受本轮 manifest/file SHA/合法 ID，target 不传入 AIFS 或 DA worker。正式运行和控制路径均受授权与一致性记录绑定。

## 3. R2.1｜真实 GPU 接线、原生写回与噪声门

**关键：只将物理增量加到 native 当前帧，不把整个 1.5° 场上采样覆盖原生状态。**

对每 t，由真实 ARCO t−12/t−6 经 0.25°→N320 线性插值和固定 AIFS +6h 得 90 通道原生背景 B(t)。D 为冻结 N320→0.25°→7×7 box mean/stride6 下采样；D(B) 与归档 `xb(t)` 按 R0/D4.2 E-v2 四个主阈值（bias/RMSE/P99/P99.9；max报警）及所有严格身份项核对，逐通道逐周期，不能以均值掩盖不符。该48周期没有 D4.2b A0 数值参照的情况下，以真实已签 V1 归档背景为参照，不伪造第二参照。

冻结 DA 模型以归档 `xb(t)` 和当次 context 生成物理 1.5° fields：
- NC_s = xc_s；META_s = xc_s + Δmeta_s；REAL_s = xc_s + Δobs_s。每臂相对于**同一归档 xb(t)** 的总增量 δ_arm = x_arm−xb；BG 为零；不能把 REAL 的 Δobs 直接加在未订正 BG 而漏掉 NC，也不能重复加 NC。
- `state_prev = ARCO(t−6)` 的 N320 原生帧，各臂固定不改；`state_cur_arm = B(t) + U(δ_arm)`（82个有对应名字的物理通道）；8个其它预报输入（2d/sp/skt/tcw/stl1/stl2/swvl1/swvl2）、常量、forcing 与 t−6 前帧一律逐位保持。每臂从同一个未改状态恢复，不能连续在上一个 arm 叠加。
- **写回 U**：1.5° 纬向线性、经向周期线性→精确 0.25°坐标→同一冻结 0.25°→N320 sparse matrix。复用 R0 的接口思路，但提前修正一处可见的经度坐标陷阱：R0 helper 将 241列（包括360°重复0°）用 align_corners=True 输出1440列，此时跨0..360而非目标0..359.75。R2 应显式按实际经度插值（等价先输出1441列再删除重复360°列）；用非恒定周期解析场/原粗格点位置、接缝与极点独立参考证明。只在新 R2 入口使用并记录这一预注册数值约定；原 R0/历史背景下采样和历史评估不改，绝不在看到技巧结果后切换 U。保持 D 旧冻结 box/边界约定，区别 U 与 D 非逆算子；不能把 D(U(δ)) 当成 δ 精确恒等。
- 按变量名/压力身份映射，物理量、形状、轴、mask、精度、t 时间逐项审计；禁止归一化增量直接加物理场；`ΔNC+Δobs` 与 `xreal−xb` 在浮点合同内一致，0路径真正 bitwise 原生未改；非零路径逐点独立参考加法及 float32 舍入、其他数组逐位，不能把实际被改数组误判为“允许被改”。检查有限性、气压/湿度等物理异常: 记录和隔离，不因臂别静默裁剪、替换号或删样本。AIFS内部固有物理处理保持原样，异常科学问题 BLOCKED/REVIEW。
- 同时保存 **实际原生起报再下采样的 lead0**：`D(state_cur_arm)` 及归档模型输出 lead0 两套可比结果，报告映射/初始再生偏差 `D(B)-xb` 与 `D(B+U(δ))-x_arm`、T2M 等增量保真（物理 RMS/相关/尺度范围、分层）；不可把归档 lead0 得分当 native 起报值。所有 forecast 的 +6h 共同起报日期为 t、以固定前一帧 t−6、新当前帧 t，得到 valid=t+6，不是原始 +6h 背景的重复评分或 t+6 的现成 reanalysis-initialized background。

在固定诊断子集（1/4/7/10月5日00Z；均属于48，不增加 cohort）用空闲 GPU2/3 真正入口验证每个臂、两个进程、实际 loader/权重、writeback、AIFS +6h、落盘/恢复，包含单变量地表/500hPa +0.5K 合成探针（不作技巧）、零增量与重启（沿 R0 检查），到评分导出实际链路；用独立已知答案/反例核对 channel/p/time/WS10/掩码/SSE、错臂/seed、错lead、权限拒绝，合成数值和实际固定诊断明确标记，不能当正式分数。**GPU代码不做CPU预检、CPU forward、CPU smoke或CPU替代调试**；本来就是独立文件/数学运算的工作按其性质运行（不作GPU前置调试），真正 GPU 路径有空闲授权卡、spawn/独立进程、进度和超时回溯。保存真实成本并预估完整剩余预算。

门禁：更新 ledger 映射与契约测试；`consistency_check.py --diff <开工基线>` 绑定实际 pinned-GPU evidence、PASS 并通过 `--require-record --for-gpu-run`；正式运行 `launch_guarded.py --gpu 2|3`，长任务 tmux、pipefail、timeout、会话/日志/退出码/恢复记录。代码修改后重验证实际影响路径、重新门禁和绑定，禁止重签旧结果。任何身份、写回数值守恒、时间、读取权限、不变性失败即停止；先验 E-v2 阈值不放宽。生成 `R2_READY_FOR_FORECAST`。

## 4. R2.2｜48周期配对 +6h 正式前向

在每个已锁定 t 上：

| 臂 | AIFS 当前帧 t | 解释 |
|---|---|---|
| BG | B(t) 原生未改 | 原始 AIFS 自由延续，**不是** ERA5(t) 起报到 t+6 |
| NC42, NC43 | B+U(xc_s−xb) | 背景订正对照 |
| META42, META43 | B+U(xmeta_s−xb) | 观测元数据结构对照 |
| REAL42, REAL43 | B+U(xreal_s−xb) | 真实观测更新 |
| 控制 | 同 state 的重复/零路径/重启 | 纯数值误差，不用于提高主成绩 |

- 主 7 臂每周期 **两次同状态独立推理**（固定 replicate=1 为唯一主评分，replicate=2 为敏感性与 score-noise；不得挑较好分数或用两次场平均充当集成）。所有臂一致精度、chunks 与状态序列化，固定循环顺序；两次同臂同设备，若按日期簇分 GPU，GPU身份也固定，确保公平。
- 每周期附 BG zero-writeback（原生逐位零路径）和新进程 BG restart 控制，用相同物理状态/权重/forcing 推出 +6h，检查 R0 E-v2 zero/repeat/restart 阈值（每周期82通道）。必要 R0合成响应仅用于固定诊断4周期，不增加正式样本。48背景构造 + 672 主重复 continuation + 96 BG控制 = **最多816次正式 AIFS 6h forward**（另计固定诊断和失败重试）；若可复用合规同状态产物，必须绑定 SHA/配置/原始状态，不计重复已完成任务，不能省掉对照。没有 >6h 预报。
- 跨臂确保相同时间 t+6、物理 grid/units、同一 ERA5 valid=t+6 target 和分母；下采样 D 后对 82通道用共同有效完整网格计算 SSE float64。有缺失、身份、时间或非有限问题在错误周期停止，不事后删掉。ERA5 只进评分器；先保存预测哈希/冻结记录，再评分；禁止模型依据结果调参。
- GPU占用计费、流式输出每周期预测/差值证据、必要 hash/小表及状态。两个卡若并行按日期簇分工，同周期全臂不拆开到两卡；共享 I/O受限则串行。HDD只保存每臂 lead0/lead6 下采样场、逐周期充分统计、控制噪声和必要诊断状态（可在完整哈希和原子提交后清理临时全原生状态）；保留关键复现证据，不写原共享根。失败恢复只接受同 plan/env/seed/arm/ID/replicate/输入 hash 的完整已验制品。
- 输出逐周期评分 `{cycle, valid, seed, arm, replicate, lead, den, sse[82], sse_extra.ws10, status}`，原生再生校验、实际增量传递、所有控制、有效期、读审计与资源账本。完成 48/48 才进入联合裁决，非完整产物不得用作科学结论。

## 5. R2.3｜统一统计、噪声辨识与裁决

### 5.1 主表及解释

共同 [七指标规范](AI4DA_EVALUATION_METRICS.md)，分别 lead0（归档、实际 native 起报再下采样，分别标识）与 lead6（t+6 ERA5）。Z500/T850/T2M/**WS10真模长**/MSLP/Q700/WV850（WV850 无0.5），统一 float64 面积 SSE 池化后开方，报告原生物理单位、绝对 RMSE 和相对收益 (G=100(RMSE_{ref}-RMSE_{arm})/RMSE_{ref})。固定全网格 D=48×240×Σcosφ；分层各自共同分母。使用 `wb2.py`，不以分量或 J 冒充 WB2。所有臂逐seed，主 score replicate1；两seed gain 平均，BG 共用，不把它视作两个独立预报；报告 REAL vs META / NC / BG，META vs NC，NC vs BG。保留82通道/10组、U/V10、U/V250、w1000、陆海、高低地、邻域、4时相/季节、ACARS缺档；+6h 的 T2M 主比较与 J辅助均同合同。WS10 在同一次 forward 的物理格点 U/V 分别取模长算 SSE，两个计算路径独立复算。画 lead0→6 七指标的 gain 与 RMSE 连接图，按初始实际场/预报有效时间清晰标注。诊断变化方向/大小、在 0h 有无收益和6h有无收益；若初始接近零/跨零，不报不稳定的 retention 比率；可报告同物理变量 absolute RMSE delta、forecast response RMS/cosine，不能把它当跨变量因果证据。

**统计：48周期并不是48独立天。** 固定12个起报日期簇，共同四相位、全部臂/seed/lead/replicate共享索引。按季节每季3个日期簇有放回抽3个日期（保留四相位），5,000次 RNG20261223；每次先池化各seed SSE 再算 gain，最后等权平均两个seed，给95% CI、逐seed、Bonferroni97.5%两项主比较敏感性、12个逐日效应和逐一留日 jackknife 范围。不能直接用 R1b 间隔连续7天的 bootstrap 或拼接成96独立周期。只有12日期簇，区间为 pilot 描述性不确定性，不是成熟 365d 统计，不将 empirical p=0 说成真实概率零。不在七指标里事后挑最显著变量作为主假设。

**真实评分数值噪声**：用 replicate1/2 分别在同48周期和同真值上计算各臂 RMSE/J，BG零路径、重启同理。报告场差 RMS/P99/max（工程）与同臂 score 绝对/相对波动（科学测量）；两者不等价。对每比较、变量、seed/联合，计算四种比较组合 `G(ref^r,real^s), r,s∈{1,2}`，定义观测到的 gain 扰动包络 `η = max_{r,s}|G_{r,s}−G_{1,1}|`（单位百分点），另报 BG 零/重启相对 BG repeat1 的同指标 score 扰动，取两者最大作本轮保守分辨参考 `η*`；保留逐周期差/分层和所有组合，不把 R0 场噪声直接当评分噪声或把 η* 当理论保证。主 CI 对比 η*；信号落入包络标 `NOISE_LIMITED`，不能宣称真实正或负。控制超过已冻结 E-v2阈值时区分工程/数值异常，暂停或 INCONCLUSIVE，不放宽门。

### 5.2 预注册 R2 先导判据（不是 R1b 门槛改写）

主判据为 +6h T2M 两比较；将 ≥0.10% 设为本轮 pilot 具实用意义的筛查线（仅新 R2，远非顶会可接受标准，不是事后调整）。在48/48、所有工程/隔离/预算门均过后：

| 裁决 | 条件与含义 |
|---|---|
| `R2_PILOT_POSITIVE` | REAL vs META、REAL vs NC 联合主点增益均≥0.10%，95% CI下界均 > 该比较 η*；两 seed 及两 replicate 的主比较方向均正、无留日敏感性明显翻转；无未决保护风险。仅表明开发期 48 周期+6h pilot 有正向可分辨信号。 |
| `R2_PILOT_NEGATIVE` | 任一主比较联合95% CI上界 < −η* 且两 seed 方向一致负，或明确的稳定动力退化。报告其它变量哪怕出现改善，不隐藏负结论；不因 pilot 负而重训。 |
| `R2_PILOT_INCONCLUSIVE` | CI跨零/接近噪声、增益低于筛查线、seed/replicate/留日不一致、部分变量改善但主假设无足够支持。可标 NOISE_LIMITED 或 MANUAL_REVIEW 子原因。继续由研究端解读，不自动扩大样本。 |
| `R2_BLOCKED` | 权限/身份/路径/模型/重网格/有限性/预算/48全量证据或门禁不合格，无法合法完成；与科学负结果区分，保留证据后停止。 |

保护诊断相对同 seed NC 的 +6h：T2M/U10/V10/MSLP 任一 RMSE退化>0.5%，海洋06/18Z U/V10>1%，任一七指标或10组>1%、同变量≥3相邻压力层各>1%、w1000 异常、未解释的 native 起报失真，均须列风险；有风险不自动 POSITIVE，只有可辨别且两seed一致的明确退化才归 NEGATIVE，否则人工复核/INCONCLUSIVE。此处是预设安全筛查而非多指标声明。分析场改善但+6h无改善/负：是 FVL/DIO 的潜在动机，非已经证明哪一机制有问题。若 T2M 信号未传递但其他变量有实质正向结果，完整报告，研究端另定后续假设。不根据 48 结果选择模型、开封数据、重调写回系数、重训或扩至12/24h。

## 6. 交付与 STOP

阶段状态 `R2_PREREGISTERED → R2_READY_FOR_FORECAST → R2_FORECAST_COMPLETE → R2_PILOT_POSITIVE|R2_PILOT_NEGATIVE|R2_PILOT_INCONCLUSIVE|R2_BLOCKED`，每阶段提交关键证据并安全推送。报告 `docs/experiment_logs/YYYY-MM-DD_research_v2_r2_forecast_value_48周期预报价值报告.md`、运行记录、小表目录 `research_v2_r2_forecast_value_tables/`，`protocol.json`/48 IDs与目标时间、权限和输入 SHA、candidate SHA、AIFS checkpoint/runtime/grid matrices、写回坐标证据、零路径与 score-noise、分 arm/seed/replicate/lead SSE 与 WS10、lead0实际/归档、七指标及 J表、配对日簇CI、分层/风险/机制诊断、资源账本与测试/门禁、`decision.json` / `MANIFEST.json`；完整场在HDD，仅提交可复核小表和可验证路径、SHA，不上传气象原件/权重。更新唯一日志索引与注册表，只记事实，不改变旧 R1b 裁决和冻结候选。

交接注明 experiment ID、run/phase/status、code/plan/delivery SHA、是否提交推送/运行评价、实际复跑/恢复命令、GPU/存储/读审计、当前/下一负责端，复查远端可读。本轮 2023 SEALED/CURRENT/后继证书、旧R1b权重/统计/候选及默认NC不变，未授权数据 opener=0，自身 GPU/tmux 清理。

**STOP：仅48周期且仅AIFS +6h。完成或阻断后交研究端独立复核；不自动进入 R3/FVL、R4/DIO、长时效或循环、源消融、模型重训、2022/2023 或开封。**
