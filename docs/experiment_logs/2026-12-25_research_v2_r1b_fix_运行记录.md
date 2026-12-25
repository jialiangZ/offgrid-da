# research_v2_r1b_fix ｜ 运行记录（观测新息量纲修复与留出站身份纠正，单种子快验）
> **续跑指向（2026-12-25 21:46–22:11，resume_01）**：续跑运行记录见 [`2026-12-25_research_v2_r1b_fix_续跑运行记录.md`](2026-12-25_research_v2_r1b_fix_续跑运行记录.md)（M0 通过、F1 残差根因定位、GPU 冒烟三次尝试与计账、停止）。本记录正文不改。


| 项 | 值 |
|---|---|
| 实验 ID | `research_v2_r1b_fix`（上游 R1b run `20261225T182136Z` 原件只读） |
| 执行计划 | [`docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md`](../RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md) @ `d91a6e26464af5faa6f991ace7829b0c3cb1f7c3`（内容 sha `0503b6f4…`；索引提交 `852d9847fb3ef5f56b5aa7c188efc82e13982332` = 用户给定交付 SHA）；基准 `3870194932b279ab68bbbcbe9ed8f2ff831f641f` |
| 记录日期 / 运行区间 | **2026-12-25**（CST 15:10 同步 → 15:21 F0 预注册 → 15:43 F0 回归通过 → 15:59–18:22 F1 → **18:22 `F1_BLOCKED`**）；UTC 运行 ID `20261225T072101Z` |
| 同步 | `git status -sb` 干净、HEAD `3870194` 落后 2 → `git pull --ff-only` → `852d984`（= 交付 SHA；AGENTS.md 无变化；无 tmux；GPU 0 为他人占用，GPU 1–3 空闲） |
| 运行根 | HDD `/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix/20261225T072101Z/`（逻辑 `outputs/research_v2_r1b_fix/20261225T072101Z/`；独立账本 / 状态；原 R1b 根只读） |
| 修复范围（仅两项，按计划） | F0.1 训练输入单位错配：`model.py` 新增 `h_phys = H(xc_phys)`（V1 双线性 / ACARS log-p / 1050 hPa 钳制，K / Pa / m·s⁻¹），`d_norm = (y_phys − h_phys − μ_d)/σ_d`（支持掩码后），`h_norm = H(xc_norm)` 逐位保留仅作背景条件维；输入维 25 / 30 / 18、385,204 参数、state_dict 键、seed-42 初值 SHA 均不变；模型 config 新增 `innovation_contract=unit_correct_v1`（进训练签名 → 拒绝旧错误 checkpoint 恢复）。F0.2 留出站身份：`obs.py` 的 heldout token 携带真实站名 + 冻结 `stations.csv`（sha `74ae9963…`，排序名 → gid；不在表内 → −1 供审计标记）的稳定 gid；context token 不变；站名 / gid 不进入任何模型、标准化、训练 / 选模路径 |
| 不变项 | A0 s42 EMA best `8bfdb03a…`、385,204 参数 DA 分支、KNN（K80 / 48 / 24 @1000 km）、数据 / 加载器 / 位置规则、损失、优化器、seed-42 epoch 顺序、选模规则、Td 置零、十年统计 `f5c5902a…` / `78468c70…`、s42 观测统计 `f17ca2d6…`（288 ID sha `b2cb39d8…`） |
| 预算 | 新增 ≤ 6 GPU·h（F0 0.2 / F1 0.3 / F2 5.0 / F3 0.5）；仅 GPU 2/3；HDD 新增峰 ≤ 5 GiB；NVMe / 外部下载 0；2008–2017 / 2022 / 2023 数值读取 0 |
| 状态 | **`F1_BLOCKED`（`BLOCKED_RESOURCE`）**：F0 通过；F1 的统计复核 / 物理特征等价 / 敏感度通过，META 全量重放复用验证、留出身份审计与资源基准未完成——F0+F1 账本 0.5311 h > 0.5 h 上限 → 按预注册资源门停止；**F2（REAL s42 重训）未启动，无新 REAL 结果**；见 §5–§7 |

## 1. F0 ｜ 最小修复、硬测试与预注册（15:10 → 15:43 CST）

- 实现（提交 `6c17c95`，先于任何数值阶段）：F0.1 / F0.2 如上表；`fixref.py` 从 git 读取**钉住的原版** `model.py @ f5a4d4c`（四臂训练所用版本）作为只读参照（临时文件在 `/tmp/opencode`，不入包）；`common.py` 新增 `OFFGRID_DA_R1B_HDD_ROOT`（独立根）、R1BFIX 常量、F 状态；`train.py` 的合同检查遵守 `obs_stats_path`。
- 合成硬测试 `tests/test_research_v2_r1b_fix.py`（7 CPU + 1 GPU）：物理算子与**实际送入编码器的** y_norm / d_norm / h_norm 对独立 V1 float64 `state_equiv`（解析场；经度接缝 / 极区 / 恰层 / log-p / 1050 钳制 / 无效掩码；三源逐变量含 Td）——h_phys rtol 2e-6 / atol 1e-5、d_norm rtol 1e-5 / atol 2e-3 通过；**旧错误公式（y_phys − h_norm）在同一容差下失败**；计划算例 0.238 vs 83.8 复现；META 对钉住原版逐位可复用（零头 / 3 步相同 AdamW 轨迹 / 梯度）且 REAL 对 y_phys 的 ∂L/∂y 各源非零、对有限扰动响应、NaN / Inf 仍被数据门拒绝；空周期逐位 = NC、参数数 / 键顺序 / 初值 SHA 不变、训练签名含合同且拒绝无合同载荷；留出站局部索引错误复现（按局部 idx 得 3 "站"，按真名 2 站）。
- 预注册（`scripts/research_v2_r1b_fix_prereg.py`，`f0/protocol.json` sha `b9c76923…`）：D5.3b / NC_READY / 2023 封存链不变（R0.0 审计）；计划 sha / 祖先一致；钉住原件 SHA 全部一致（A0 s42 best、旧 META s42 best `d10edc7b…`、旧 REAL s42 best `adcd9e5e…` 仅诊断、s42 观测统计内容 sha、stations.csv）；**初值 SHA `2a5e65cee1a8e85b…` 在新代码 / 钉住原版 / 旧 REAL s42 result / 旧 META s42 result 四者逐位相同**，state_dict 键顺序相同，385,204 参数；真实根 opener 守卫门禁 **148/148（opener 0）**：2022 / 2023 / 2024+ / 2030 封存年、2008–2017、旧用途（13 个 R0/R1b 前用途 + nc_fit / prep2023 / loader_test / research_da）、跨年 / 跨用途 kind 全部在路径 / IO 前拒绝。
- GPU 回归（GPU 2）：**第一次 216 过 / 2 败 / 1 跳过 / 2 取消选择（673.8 s）**——两处均为验收脚本自身问题（GPU 训练签名测试在新根找不到观测统计 → 应传旧根路径；合成站名不在冻结表 → `station_gid` 应返回 −1 而非 KeyError），无数值运行；修正提交 `806d50d`；**第二次 218 过 / 0 败 / 1 跳过 / 2 取消选择（380 s）**（跳过 = Phase 1A "pinned card busy" 测试在训练签名测试占用 GPU 2 时跳过）。
- **偏离（已记录于 protocol.json `f0_budget_accounting`）**：F0 账本 **0.2948 h > 0.2 h 阶段上限**——第一次回归期间 GPU 空闲约 11 min，因新根无 ERA5 分片账本而重新哈希 4 个 3.5 GB 分片（≈45 MiB/s）。已把原 R1b 的完整 16 条账本（sha `86292e81…`，stat 绑定）复制到新根（4 条部分账本保留为 `era5_shard_shas_4entries_from_first_regression.json`）。计划 §3 以 **F0+F1 合计 ≤ 0.5 h** 为就绪门，F1 据此只剩 0.2052 h；阶段上限超出如实上报研究端裁定。

## 2. F1 ｜ 统计复核、物理特征等价、敏感度（15:59 → 16:12 CST，GPU 3）

| 项 | 结果 |
|---|---|
| 统计复核（288 固定 2018–2020 周期，s42） | **B1 numpy 路径逐位再现锁定记录**：10 个源×变量的 n / mean / std（y、d）全部逐位相同，内容 sha `f17ca2d6…` 复现 ✓（两次独立尝试均如此）。独立 float64 路径（模型算子 `_hxc_phys`）：第一次因未累计 Td 的 y 与误用纯绝对误差而误报；第二次（Td 已计入、计划 rtol+atol 语义）**仅 drifter/MSLP 新息均值差 1.0e-5 Pa**（允许 ≈2e-6）——CPU 上 torch float64 与 numpy **逐位相同**，故定位为 **CUDA FMA 对 float64 的舍入差**（1e5 Pa 场上相对 1e-10）；已把独立路径改到 CPU（提交 `6a2c271`），**修正后的复核未在额度内完成**（见 §3） |
| 物理特征等价（16 冒烟周期，144 行样本×源×变量） | **通过**：h_phys vs V1 float64 最大绝对 0.020（Pa 量级场）/ 最大相对 **2.6e-7**（≤ 2e-6）；h_norm 最大绝对 2.0e-6；y_norm 最大绝对 5.9e-6；**d_norm 最大绝对 9.5e-5**（≤ 2e-3）。修复后 REAL 的 d_norm 分布（冒烟周期）：各源×变量 mean ≈ 0、**std 0.93–1.09**（单位归一化新息），\|d_norm\|>10 占比 ≈ 0（drifter 0.1 %），极值 −40…+31（drifter/MSLP p0.1 = −13.75）——与旧实现（物理 y 减归一化 h，均值量级 10²–10⁴）截然不同；仅诊断，未作任何过滤 |
| 敏感度 / 梯度（8 个 train 冒烟周期，3 步 warm-up 后，权重随后弃用并重置） | **通过**：REAL 对单位测量扰动响应（max\|Δanalysis\| 2e-6…4e-6 normalized，零头附近量级）；**META 输出与 U 梯度对同一扰动逐位不变**；∂L/∂y_phys 各源非零（分位数在零头附近极小，最大值 > 0）；11 个编码器 / 注意力 / 头模块梯度和均 > 0；A0 无梯度、SHA 不变；重置后初值 SHA `2a5e65ce…` 逐位回到原值 |

## 3. F1 ｜ META 复用重放、留出身份审计、资源基准——未完成（BLOCKED_RESOURCE）

计划要求在同一 1,460 周期重放中完成：旧 META s42 EMA best 经修复代码的逐周期 SSE 对旧选模记录逐位复现（`META_REUSE_VERIFIED`）、真站名身份审计（名册 / 角色 / 与旧按报等权分母对账 / 5,150 局部索引错误数值复现）、128 步资源基准。**七次尝试均未到达重放完成**，全部为验收脚本自身工程问题（无科学失败、无数据异常）：

| 尝试 | 停点 | GPU 账本 |
|---|---|---:|
| 1 / 2 | 统计重放 DataLoader 的 spawn worker 无法序列化 collate lambda（第一次修改未匹配到该行） | 2 × 75 s |
| 3 | 统计（B1 逐位 ✓）/ 等价 ✓ / 敏感度 ✓ 完成；重放的 4 个 spawn worker 启动即 abort（terminate ×4） | 40.6 + 6.1 + 15.0 + 60 s |
| 4 | 统计复核（Td 修正）✓；重放改 fork 上下文后正常读取，在留出评分的字典解包处崩溃（`for vname, vid in {vid: (name, ch)}` 顺序写反） | 41.1 + 60 s |
| 5 | 独立统计路径改 CPU 后 `q_unit` 仍在 GPU（设备不一致） | 25 s |
| 6 | 为应用"重放仅 EMA best"补丁而中止（统计进行中） | 80 s |
| 7 | 统计独立路径在 CPU 上构造完整 `PreparedSource`，对每周期 ~3.5 万 ACARS token 跑 7,320 query 的 float64 KNN → GPU 空闲 373 s 后在额度耗尽时主动终止 | 373 s |

累计 **F0 0.2948 h + F1 0.2363 h = 0.5311 h > 0.5 h**（总预算 6 h 中用 0.531 h）。按计划 §1/§3 "超限前停 / 超过上限立即停交研究端"：**18:22 CST 标记 `BLOCKED_RESOURCE`，状态 `F1_BLOCKED`**；未出 `R1BFIX_READY_FOR_S42`；**F2 REAL s42 重训未启动**；F3 未启动。

剩余工程修正已落代码、未运行：重放 loader 用 fork 上下文（worker 仅解码 numpy / xarray，不触 CUDA）；重放仅 EMA best（RAW-last 留 F3）；`PreparedSource(knn=False)`（提交 `dc4ad45`，含单测）去除统计路径的 CPU 邻居搜索；各部分可续跑。研究端若重新授权，预计完成 F1 其余部分需 ≈ 6 min GPU（统计 ≈ 1 min、重放 ≈ 3.5 min、基准 ≈ 1 min）。

## 4. F2 / F3 ｜ 未启动

REAL s42 修复版**未重训**（无新权重、无新评分）；旧 REAL s42（`adcd9e5e…`）仅作历史诊断且按计划禁止 warm-start；旧 META s42（`d10edc7b…`）的复用仅完成合成 / 单测级逐位验证（F0），真实 1,460 周期重放未完成。原 R1b `R1B_INCONCLUSIVE` 与数值表保留，研究端已标记 REAL 物理新息归因 `INVALIDATED_BY_UNIT_BUG`、跨周期站数 / station-equal `INVALIDATED_BY_STATION_ID_BUG`。

## 5. 资源账本

| 项 | 值 |
|---|---|
| GPU·h（新账本 `ledger/events.jsonl`） | **0.5311 h** ≤ 6 h：F0 回归 0.1882 + 0.1066 = 0.2948；F1 0.2363（统计 2 × ~41 s、等价 6 s、敏感度 15 s、崩溃 / 中止 2 × 75 + 60 + 60 + 25 + 80 + 373 s） |
| 设备 | 仅 GPU 2（F0 回归）/ GPU 3（F1）；GPU 0 为他人占用未触碰；GPU 1 未用 |
| 数值读取 | 2018–2020（288 统计周期、8 train 冒烟）、2021（仅 8 eval 冒烟周期的等价检查；**完整 1,460 重放未执行**）；2008–2017 / 2022 / 2023 数值读取 0（门禁 148/148、opener 0）；2024+ 不访问 |
| HDD / NVMe | 新增 < 0.1 GiB；NVMe 0；外部下载 0 |
| 收尾 | 无遗留 tmux 会话；GPU 2/3 空闲；`BLOCKED_RESOURCE` 文件与 `f1/partial_summary.json` 在运行根；原 R1b 根未写入（era5 账本仅从原根**读取**后复制到新根） |

## 6. 偏离、未核实项

1. **F0 阶段上限超出**（0.2948 > 0.2 h）：第一次回归 GPU 空闲重哈希分片；已记入 protocol.json，由研究端裁定是否追认。
2. **F1 工程尝试 7 次**（计划：正式门前每阶段最多两次与科学合同无关的工程修正）：均为验收脚本缺陷，逐条列出、逐条计账；无科学合同变更、无数据规则变更。
3. **未完成项**：META 真实全量重放逐位复用（`meta_reuse.json`）、留出身份审计（`heldout_identity_audit.json`）、资源基准（`resource_bench.json`）、修正后统计独立路径的 CPU 复核；因此 F2/F3 全部未核实。
4. 独立统计路径在 GPU 上的 1e-5 Pa 残差已定位为 CUDA FMA 舍入（CPU 逐位），但**修正后的完整复核尚未重跑**。

## 7. 状态与交接

**状态**：`F0_PREREGISTERED → F1_BLOCKED`（`BLOCKED_RESOURCE`，18:22 CST）；按协议止于 F1，不启动 F2 / F3，不重训 META / REAL，不改架构，不解封。

**交接**：experiment ID `research_v2_r1b_fix` ｜ phase/status `F1_BLOCKED / BLOCKED_RESOURCE`（修复已实现并通过合成 / 回归测试；统计 B1 路径逐位、物理特征等价、敏感度已通过；META 复用重放 / 留出审计 / 资源基准未完成）｜ 责任端：服务器 agent → **研究端**（裁定：F0 超限与 F1 七次尝试是否追认；是否以明确的新增 F1 额度（≈0.15 h）授权继续，或终止本轮修复）｜ branch `main`，plan `d91a6e2`（交付 `852d984`），code 见本次提交与推送后核验 ｜ 计划 / 运行记录 / 快验报告 / 小表 `research_v2_r1b_fix_tables/{f0,f1}/`；HDD `outputs/research_v2_r1b_fix/20261225T072101Z/`（f0 / f1 / ledger / logs）｜ 已核实：§1–§2 ｜ 未核实：§3–§4 ｜ 下一步与停止条件：等待研究端裁定；若授权继续，F1 剩余部分 ≈ 6 min GPU，之后 F2 ≤ 5 h、F3 ≤ 0.5 h 仍在 6 h 总预算内（已用 0.531 h）。

**复跑命令**：`export OFFGRID_DA_R1B_RUN_ID=20261225T072101Z OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix`；F1 `CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_fix_audit.py all`（可续跑：已完成且 ok 的部分自动跳过；需先删除 `BLOCKED_RESOURCE` 并由研究端授权）；F2 `bash scripts/research_v2_r1b_fix_launch_f2.sh 3`；F3 `scripts/research_v2_r1b_fix_score.py final`（GPU）→ `decide`。
