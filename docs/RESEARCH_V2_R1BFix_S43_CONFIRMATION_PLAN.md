# Research V2 · R1b-fix：seed 43 配对复验与双种子完整七指标评价

2026-12-26 ｜ 实验 ID `research_v2_r1b_fix` ｜ 子阶段 `S43_CONFIRMATION` ｜ 基准 `main@dd92fa6e22b3cd4bf692ca55573a1cdc0ad7141b` ｜ 研究端制定，服务器端执行。

**用户本次授权：仅执行下一步的第 1、2 步（seed43 配对复验与双种子完整分析场评价）。收到交办后按 P0 → P1 → P2 → P3 执行并交接；停止于评价/研究候选登记，绝不自动调用 AIFS、启动 R2、开封 2023 或重训 NC。**

## 0. 科学问题与已有证据

- [原双种子 R1b 协议](RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md) §5：同结构 REAL/META 配对控制，冻结 NC，H1 两种子均正且联合置信区间为正。[修复协议](RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md) §5.1：明确物理新息与留出身份，s42 快验门。
- [rev6 正式裁决](experiment_logs/2026-12-26_research_v2_r1b_fix_rev6_最终裁决报告.md) 已为 `R1BFIX_PASS_S42`：J BG 1.004816 / NC 0.914629 / META 0.913096 / REAL 0.911182；REAL vs META +0.2096% [0.2030,0.2164]，vs NC +0.3769%。留出真实站 T2M 两口径改善，所有保护通过。累计 15,200.7 GPU·s，历史原件/裁决不可覆写。
- [七指标补充报告](experiment_logs/2026-12-26_research_v2_r1b_fix_WB2七指标补充报告.md) 已用零 GPU 得六项物理 RMSE：REAL vs META T2M +2.44%，其余变量近中性（MSLP 略负）。WS10 缺少逐格风速模长 SSE，不能从 U/V 分量 SSE 倒推。依 [共同评价规范](AI4DA_EVALUATION_METRICS.md)，本轮新增真实 WS10 统计并完整评价两个 seed。
- 目标：验证上述真实观测增益是否能跨两个固定 seed 复现。仅在 2021 开发集中支撑分析归因，不是独立年或未来预报收益；不为使七指标都显著而改变模型。原错误 REAL_s43 不能作有效训练/恢复/归因参照。

## 1. 冻结合同与预算

| 项目 | 本轮约束 |
|---|---|
| 数据 | 同原训练 2018–2020 4,384 周期；2021 开发验证全 1,460（365日 × 4 相位）与原固定 heldout METAR |
| 背景 | AIFS-single-1.1 已有 +6h 背景，N320→0.25°→7×7 box→1.5°，121×240、82通道；不运行 AIFS |
| s42 | 冻结 A0、原 META、REAL_fix EMA best/RAW last；不训练，仅评价补齐 WS10 |
| s43 | 冻结相应 A0_s43；严格证明旧 META_s43 等价后只读复用；**仅从原 s43 初值完整训练 REAL_s43_fix 一次** |
| 模型/损失 | 原 ObsIncrement 385,204 参数、METAR H6 K80 / ACARS K48 / Drifter K24、96维4头、2×2 patch、广播与 heads 不变；物理新息与冻结统计、权重、Td处理、KNN、损失不变 |
| 预算 | 本轮新增总上限 **6 GPU·h = 21,600 GPU·s**；预计约4–5h（s42 实测训练 12,074.4s，旧 s43 META 约3.284h），剩余给配对复用、评估和调试。历史累计15,200.7s单列，跨轮总累计上限36,800.7s，不改旧6h授权及账本 |
| 设备 | 只物理 GPU2/3，空闲卡单进程钉卡，最多两独立队列；0/1 禁用。CPU worker≤4/任务、合计≤8，MemoryHigh≤48GiB，HDD新增峰≤5GiB，NVMe/外部科学下载0 |

使用明确的累计账本（精确秒，含 GPU 调试、失败、回归、等待/被占用的时间）；不设碎片化的小阶段硬限导致无谓反复审批。预估保留完整训练与两 seed 全量评分所需时间，预计越过总额则在安全边界停止，不能缩短训练/数据/验证。META 复用不通过时不自动重训两臂；交研究端裁定。限定纯工程性接线、布局、设备、计账、统计实现缺陷可以在预算内修正并重测，保留所有失败记录，不得改变科学语义、降低门槛或跳过保护；遇到新的科学正确性/数据/权限异常立即停止。正式训练恢复仅从同合同有效 last.pt，不从错误版或诊断权重恢复。

只允许原 `r1b_fit` / `r1b_eval_context` / `r1b_eval_heldout` 用途；2008–2017、2022、2023 新数值读取/重哈希=0，2024+不访问。D5.3b SEALED / successor / CURRENT / READY_FOR_D5 / NC_READY 与 V1.0.1 不变，OPEN不存在；旧原件只读，冻结标准化文件仅按既有许可读取，不重新拟合十年统计。继承 t−6h<obs≤t、receipt≤t+30min、冻结站划分/别名与 `20200918T18Z` 原271条位置异常规则，缺档保留，禁止更改样本。

## 2. P0｜预注册与代码接线（执行端先核验）

1. 同步 plan 所在可读 GitHub commit；读 [AGENTS.md](../AGENTS.md)、Skill、[一致性门禁](SCIENTIFIC_CONSISTENCY_CHECK.md) 和全部引用协议。核对 GPU2/3、tmux、工作树和实际数据。独立新 run-id / HDD 根 `outputs/research_v2_r1b_fix/<new-UTC-run-id>/`（标记 S43_CONFIRMATION），原 `20261225T072101Z` rev6 成果、授权、账本与 `20261225T182136Z` 旧 R1b 全部只读。新明确授权绑定用户本计划、代码/配置/数据/输入证据/预算与 phases；**不能复用或扩张 rev6 decision-only 授权**，仍须验证旧入口对新训练/新评估拒绝。历史日志和签名保存。
2. 绑定 checkpoint/统计/历史选模及证据：
   - s42 A0 `8bfdb03a…`、META `d10edc7b…`、REAL `37be17c8…`、final_s42.jsonl `3e748c28…`、decision `a4384097…`、WB2补表及 MANIFEST；原 J 和六指标作为复现锚。
   - s43 A0 `5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990`；旧 META EMA best `d0ee72adef4aadadde7dddd33fd9a245d067cca88de890066ee57533a4c20cb2`，旧 NC J 0.9144394647229878 / META J 0.9131270536（展示精度，实际用未舍入原件）；锁定旧 s43 RAW-last/optimizer/EMA config、init/epoch order SHA、`b1/obs_stats_s43.json` `6e33609d…`、288周期清单 `b2cb39d8…`。从历史 manifest 取得并核对完整 SHA，不以本计划的短 SHA 当文件校验。
   - 原 s43 NC/A0、旧 META 的 per-cycle 选模 SSE、统一 V1/D5 发布件、数据清单、静态与冻结十年统计；确认 s43 与 s42 各自 A0 与统计对应，不串用。若任何必需原件缺失/不符，BLOCKED。
3. 目前 `scripts/research_v2_r1b_fix_{train,score}.py` 和 `r1b/common.py` 有硬编码 seed42/历史授权，不直接改常量后把旧证书当新证书。执行端应最小参数化或新增独立 seed-aware 入口（共享已验证 Trainer/物理新息/模型/评估逻辑），限定新 run/seed/arm/phase；保持旧 rev6 功能 fail-closed、原路径与结果不动。新增七指标调用 `research_v2/wb2.py`，只加评估统计，不改变训练、选模或原 J 计算；新代码列清语义不变与差分证据。

## 3. P1 + P2｜第1步：s43 严格配对复验

### P1 真实 GPU 路径验证与 META 复用

- 按 project-only scientific-consistency-check 的数据流契约，检查物理/标准化域、观测算子与 stats、shape/轴、身份、掩码与分母；不把能够运行当正确。已有 s42 科学修复证明可复用（绑定已验证代码差分），只补 s43、seed参数化和新评估的独立证据。
- 用原锁定288周期训练侧 s43 A0 和独立物理算子核验原 `obs_stats_s43`；同路径逐位，独立数值误差按修复协议原容差，记录实际误差和 n/mask，不重签统计。物理新息 `(y_phys-H(xc_phys)-mu_d)/sigma_d`，META置零测量值/新息且保留 h_norm 与 metadata。新/钉住旧 META 对同 s43 数据、初始化、非零梯度状态的 features/输出/梯度/多步优化与 EMA 逐位等价；REAL 对有效 y 响应，META 扰动 y/d 不变，空邻域 NC 恒等，A0无梯度。
- 经正确 s43 A0 和统计，完整 2021 1460 的旧 s43 META EMA/NC 重放，对历史 per-cycle 物理 SSE、den、选模记录逐位；锁定配对 SHA、同 s43 初值及每 epoch 顺序。在**正式 REAL 训练前**出 `META_REUSE_VERIFIED`；不重复训练或伪装旧 META 为新跑。
- 用户最新规则：**没有 CPU 预检/CPU 模型前向/CPU 冒烟/CPU GPU代码回退**。GPU2/3 空闲卡、实际入口、相同 spawn DataLoader、独立进程、超时栈转储与进度监控。训练真实短调试包括至少若干更新、验证、恢复；评分真实短调试包括所有臂、heldout gid、分层、WS10及最终导出/统计消费（小样诊断明确标记，不当正式结果）。复用已经完整的真实计时并用端到端实际路径测新开销，留足预算。不得因 CPU smoke 跳过真正 GPU 会执行的 bench/eval 分支。
- 纯数学 CPU 后处理/解析参考和设备无关契约测试允许，不构成 CPU 预检。加入 seed 绑定反例（s42 checkpoint/stat/order 误用于 s43 必须拒绝）、WS10 模长反例、双种子共同日期/臂/分母反例及最终 decide 导出全链路测试；用已保存 s42 数据与解析已知答案检查 bootstrap/scorecard/strata 表，不需要新 GPU 数据。不能仅测试单函数而漏掉最终聚合调用。
- 按现行门禁真实入口 GPU 调试 → 提交实际差分、映射 ledger → `consistency_check.py --diff <pre-change>` + 当前实际 GPU 证据绑定 → PASS、`--for-gpu-run` 校验→`launch_guarded.py --gpu 2|3` 正式相位。若正式后修正，先保存原证据、重跑相关 GPU 诊断/门禁并重新绑定（不改变授权范围、预算累计、旧原件）。
- 输出 `S43_READY_FOR_TRAINING`（配对与预算门齐全）。META 完整重放和 P3 s42 正式补评分可共用安全的准备时间，若两卡空闲且 HDD 可承受，可并行独立队列；权限/科学合同存在问题则全部停止。

### P2 正式训练 REAL_s43_fix

固定 recipe：**4,384 ×10=43,840 update，batch1**，原 s43 共同 shuffle/order、同一初值与旧 META/REAL 匹配，AdamW lr3e−4/wd.01/betas(.9,.999)/eps1e−8/clip1.0，warmup500→cosine floor0.05，EMA .999，FP32 确定性，冻结 A0，原十年权重/82通道面积加权 MSE。只更新 U。每 epoch 完整1460 validation（含原始恒等 anchor），共同 J 最小 EMA best，平分取早，不早停、不延长、不用七指标/heldout选模；输出初值/epoch顺序、每 epoch 曲线、RAW/EMA/best/last、精确恢复签名，A0 SHA、有效样本、真实耗时。正式完成43,840且选模逐周期复评一致，才能进联合评价。原 s42 不重新训练。

## 4. P3｜第2步：两 seed 全量评价、WS10、联合裁决

### P3.1 同一评分入口，每 seed 一次全量

| 比较臂 | seed42 | seed43 |
|---|---|---|
| BG | 同固定 +6h 背景 | 同固定 +6h 背景 |
| NC | A0_s42 EMA | A0_s43 EMA |
| META | 已复用原 META_s42 EMA best | 已验证复用原 META_s43 EMA best |
| REAL | 已完成 REAL_s42_fix EMA best | 新 REAL_s43_fix EMA best |
| 诊断 | META/REAL RAW-last | META/REAL RAW-last |

每 seed 完整同1460、相同物理 ERA5/面积/日历/角色/有效样本。s42 **新增一次只读评价**（同模型前向，为补齐 WS10 授权；输出全新目录）与旧逐周期 SSE、选模、J、六指标、heldout 分母和评分逐位核对；不得覆写 rev6 或原 WB2 表。s43 复现训练选中 EMA/NC/旧 META per-cycle SSE，完整评分包括所有原保护、分层与机制、真实站 gid 指标。任何旧数值不符先暂停定位，不能以新结果覆盖历史。

**七项 headline（lead 0）**：Z500 m²/s²（可选gpm）、T850 K、T2M K、WS10 m/s、MSLP Pa（可选hPa）、Q700 kg/kg（可选g/kg）、WV850 m/s。使用共享 `wb2.py`；float64 cosφ SSE 先池化再开方，D=1460×240×Σcosφ，每周期同分母，WV850=sqrt((SSE_u850+SSE_v850)/D)，无1/2。WS10在同一次前向由物理 U/V 逐格预测与真值分别求模长，再计算平方误差，调用 `wb2.speed_sse`，逐周期 `sse_extra.ws10[arm]`、汇总 `physical_rmse_extra.ws10[arm]`，独立两路径复算；绝不以 sqrt(RMSEu²+RMSEv²) 冒充风速。保存原82通道 SSE和各臂分母、U/V10与 U/V250诊断、所有七指标、绝对差与相对收益；指标分别报告，不合并为新 J。

**留出验证**：冻结名单1,137，真实覆盖按原 s42 1,084真站/T2M1,083报告站等实际分母核验；同一逐站×变量有效最新报文 t−1h<obs≤t、receipt≤t+30min；report-equal / station-equal 物理 RMSE，按冻结全局 gid，T2M/U10/V10/MSLP与年龄≤30min；保留原日级 pooled SSE、配对 CI，station-equal 先各站MSE再平均开方。不得按臂丢样或把5,150局部索引当真站。留出仅评分，不进入模型/训练/选模。

### P3.2 统计与预设判据

主评价仍是原 J，不用事后七指标替换裁决。每 seed 对 REAL vs META 与 REAL vs NC，gain=100(RMSE_ref−RMSE_REAL)/RMSE_ref，J同理。分别用原7日循环块、5,000次、RNG20261223（3/14日敏感性、Bonferroni97.5%两主比较），四相位共日；复用 s42 已有重采样，**两 seed 与所有臂共享同一组日期索引**。每次从各 seed 自身逐周期 SSE池化重算 J/物理 RMSE及 gain，再对两个 seed 的 gain 算术平均，按原双种子 H1 报联合 CI；不拼接两种子当独立天气样本，不平均日 RMSE。保留各 seed 与联合值/CI，比较 T2M 效应方向与大小，对 Z500/T850/Q700/风等接近零的效应不作夸大。七指标为本轮预设的报告与诊断项（不追溯修改 s42 单种子门）；区间为逐指标描述性不确定性，非七重检验同时显著。

原 [修复协议 §5.1](RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md#51-互斥裁决先检查工程预算和数据再科学门) s42 快验门原样用于 s43；同时满足 [原双种子 H1 §5](RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md#5-b4匹配单周期分析评分h1-裁决与候选登记)。不降低、不事后抬高：
- s43 REAL vs META ≥0.01% 且95% CI下界>0；REAL vs NC >0 且CI下界>0；两 seed 的两比较方向均正，联合均值两CI下界>0；
- 各 seed REAL vs 本 seed NC，T2M/U10/V10/MSLP 退化≤0.5%，海洋06/18Z U/V10退化≤1%；组或同变量连续≥3层各>1%须研究复核；空观测恒等、A0不变、无非有限、重载一致；
- 各 seed 留出 T2M 双口径点估计不劣 NC且无明确反向；REAL vs META 留出/分层冲突须呈现并人工复核；稳定性 last-best≤0.3%，末两间隔改善≥0.1%或其他原风险不得自动放行；不重开 Arches 选型。报告原 w1000 警报和 all82 风险。

| 裁决 | 条件 |
|---|---|
| `R1BFIX_DUAL_DEV_PASS` | s42 原PASS保持、s43同门PASS、联合H1通过，全评估含真实WS10完成，无未决保护/留出/稳定性风险。登记冻结的**研究候选清单**及配对 META、双 NC；仅供研究端复核，不自动 R2 |
| `R1BFIX_DUAL_INCONCLUSIVE` / `R1BFIX_DUAL_MANUAL_REVIEW` | CI跨零、效应过小或留出/组层/稳定性风险等；保留所有结果，不自动补练或调参 |
| `R1BFIX_DUAL_FAIL` | 明确反向科学结果或硬保护失败；不冻结，不新增实验 |
| `R1BFIX_DUAL_BLOCKED` | 工程/资源/权限/数据/签名/复用/评价未完成等；区分科学失败，记录实际阻断；不宣称双种子通过 |

双 seed 仍共享2021开发年份（训练选择已用2021）；bootstrap只反映天气时间不确定性，不是跨种子总体或独立年置信区间。留出站仅是输入隔离，ERA5自身可能同化观测。只证明当前结构下真实数值边际归因是否可复现，**不证明 AIFS未来预报收益或所有变量改善**。

## 5. 交付、STOP

阶段记录按 AGENTS：预注册与版本/权限证据、独立新 run、训练真实日志与 exact GPU账本、配对 proof、两 seed per-cycle SSE/den和WS10、heldout/strata/82通道诊断、`headline_rmse_by_arm.csv` / `headline_gains.csv`（按 seed及联合）/ `bootstrap_summary.json` / `decision.json`。通过才写新 `candidate_manifest.json`，含两个冻结 NC/REAL可重载 checkpoint与配对 META SHA、stats、配置、源码、训练/验证清单/顺序、评分与签名；不修改原 s42 quickcheck manifest / 标记旧 R1a 通过。HDD原始大件留存，仅提交可复核小表和 Manifest SHA、运行记录、最终报告 `docs/experiment_logs/YYYY-MM-DD_research_v2_r1b_fix_双种子复验与七指标报告.md`，新小表 `research_v2_r1b_fix_tables/s43_confirmation/`，索引及注册表追加。记录实际复现命令、code/delivery SHA、一致性记录、失败及偏离、未核实事项、2023封存与禁止读取计数、GPU作业清理，核验 GitHub origin/main 可读。

**STOP：这次只做 seed43 与两 seed 分析评价。不得启动 R2/任何 AIFS rollout、FVL/DIO、源消融、架构重训、NC选择或 2023 解封。研究端独立复核后另行决定 R2（固定48周期+6h）。**
