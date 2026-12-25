# research_v2_r1b_fix ｜ 新息修复快验报告（观测新息量纲修复与留出站身份纠正，seed42）
> **续跑指向（2026-12-25 21:46–22:11，resume_01）**：按 [续跑补充协议](../RESEARCH_V2_R1BFix_RESUME_PLAN.md) 续跑后 F1 再次 `BLOCKED_RESOURCE`（新增 F1 额度不足 + 工程修正额度用尽）；F1 独立统计残差根因已定位为 `_hxc_phys` 的 float32 输出转换（非 CUDA FMA），GPU 冒烟上 META 逐周期逐位复现；REAL s42 修复版仍未重训。本报告正文与数字不改，见 [续跑快验报告](2026-12-25_research_v2_r1b_fix_续跑快验报告.md)。


> 实验 ID `research_v2_r1b_fix` ｜ 报告日期 **2026-12-25**（运行 2026-12-25 CST 15:10 → 18:22 停止）｜ 计划 [`docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md`](../RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md) @ `d91a6e26464af5faa6f991ace7829b0c3cb1f7c3`（交付 SHA `852d9847fb3ef5f56b5aa7c188efc82e13982332`，仅快进）｜ 运行 ID `20261225T072101Z` ｜ 运行记录 [`2026-12-25_research_v2_r1b_fix_运行记录.md`](2026-12-25_research_v2_r1b_fix_运行记录.md) ｜ 小表 `research_v2_r1b_fix_tables/`

## 0. 裁决

**`R1BFIX_BLOCKED`（`BLOCKED_RESOURCE`，F1）**——两处修复均已实现并通过合成硬测试与离线回归（F0：218 过 / 0 败），统计复核的 B1 路径逐位再现锁定记录、物理特征等价与敏感度检查通过；但 **META 全量重放复用验证、留出身份审计与资源基准未完成**：F0+F1 账本 0.5311 h 超过预注册的 0.5 h 上限（F0 第一次回归 GPU 空闲重哈希分片 +0.095 h；F1 七次验收脚本工程尝试 0.236 h），按计划 §1/§3 停止。**F2（REAL s42 修复版重训）与 F3 未启动，本轮没有新的 REAL 结果，H1 的修复版归因问题仍开放。** 原 R1b `R1B_INCONCLUSIVE` 保留；其 REAL 物理新息归因与跨周期站数 / station-equal 已由研究端标记 `INVALIDATED_BY_UNIT_BUG` / `INVALIDATED_BY_STATION_ID_BUG`，本报告仅追加指向、不改历史。

## 1. 缺陷与修复

| 缺陷 | 原实现 | 修复（提交 `6c17c95`） | 不变项 |
|---|---|---|---|
| 训练输入单位错配（`model.py` `_hxc` / `_encode_*`） | `d_norm = (y_phys − H(xc_norm) − μ_d)/σ_d`：物理观测减**归一化**背景等价值（T2M 例：0.238 → 83.8） | 新增 `h_phys = H(xc_phys)`（同一 V1 插值：周期经度双线性、ACARS log-p、1050 hPa 钳制，K / Pa / m·s⁻¹），`d_norm = (y_phys − h_phys − μ_d)/σ_d`（支持 / 有效掩码后）；`h_norm = H(xc_norm)` **逐位保留**，仅进背景条件维；`innovation_contract=unit_correct_v1` 入模型 config → 训练签名（拒绝旧错误 checkpoint） | 输入维 25 / 30 / 18、385,204 参数、state_dict 键顺序、seed-42 初值 SHA（`2a5e65ce…`，与旧 REAL / META s42 result 逐位相同）、A0、KNN、数据、损失、优化器、顺序、选模、Td 置零 |
| 留出站跨周期身份（`obs.py` / 评分器） | V1 METAR 视图每周期重建 `station_id`，`station_idx` 为**局部**索引；旧评分器按该整数跨周期累计 → 5,150 个"站" | heldout token 携带真实站名 + 冻结 `stations.csv`（sha `74ae9963…`）排序名 → 稳定 gid；不在表内 → −1（审计标记）；context token 不变；站名 / gid 不进入模型 / 标准化 / 训练 / 选模 | 站划分（4,748 / 1,137）、7 组别名、1 h 评分窗口、V1 冻结视图 |

## 2. F0 证据（合成 / 回归 / 预注册）

- 合成硬测试（`tests/test_research_v2_r1b_fix.py`）：三源逐变量（含 Td、接缝、极区、恰层、log-p、钳制、无效掩码）物理算子与**实际编码器输入**对独立 V1 float64 `state_equiv` 通过（h_phys rtol 2e-6 / atol 1e-5；d_norm rtol 1e-5 / atol 2e-3），旧公式同容差失败；计划算例复现；**META 对钉住原版 `model.py @ f5a4d4c` 逐位可复用**（零头前向、3 步相同 AdamW 轨迹、梯度）且对任意有限 / 极限测量扰动输出与梯度逐位不变；REAL 对 y_phys 的 ∂L/∂y 各源非零；NaN / Inf 仍拒绝；空周期逐位 = NC；签名含合同并拒绝无合同载荷；局部索引错误复现（3 "站" vs 真名 2 站）。
- 预注册 `f0/protocol.json`（sha `b9c76923…`）：D5.3b / 封存链不变；钉住原件 SHA 全部一致；真实根 opener 守卫门禁 148/148（opener 0；2008–2017 / 2022 / 2023 / 2024+ / 旧用途全部在 IO 前拒绝）。
- GPU 回归：第一次 216 过 / 2 败（验收脚本自身：统计路径、合成站名）→ 修正 `806d50d` → **第二次 218 过 / 0 败 / 1 跳过 / 2 取消选择**。
- 偏离：F0 账本 0.2948 h > 0.2 h 阶段上限（第一次回归 GPU 空闲重哈希 4 个 ERA5 分片；已把原 16 条 stat 绑定账本复制到新根），如实记录待研究端裁定；§3 的 F0+F1 ≤ 0.5 h 为就绪门。

## 3. F1 证据（GPU 3）

| 项 | 结果 |
|---|---|
| 统计复核（288 固定周期） | B1 numpy 路径**逐位**再现锁定记录（10 个源×变量 n / mean / std，内容 sha `f17ca2d6…`）；独立 float64 算子路径：仅 drifter/MSLP 新息均值差 1.0e-5 Pa（允许 ≈2e-6）→ 定位为 **CUDA FMA 舍入**（CPU 上 torch float64 与 numpy 逐位相同）；已改 CPU，**修正后的复核未重跑** |
| 物理特征等价（16 冒烟周期 / 144 行） | **通过**：h_phys 最大相对 2.6e-7、d_norm 最大绝对 9.5e-5、y_norm 5.9e-6、h_norm 2.0e-6；修复后 REAL 的 d_norm：mean ≈ 0、std 0.93–1.09、\|d_norm\|>10 占比 ≈ 0（极值 −40…+31）——单位归一化新息，而旧实现均值量级 10²–10⁴ |
| 敏感度（8 train 冒烟周期，3 步 warm-up 后弃用） | **通过**：REAL 对单位扰动响应（2e-6…4e-6 normalized）；META 输出 / 梯度逐位不变；各编码器梯度非零；A0 无梯度；重置后初值 SHA 逐位复原 |
| META 复用全量重放 / 留出身份审计 / 资源基准 | **未完成**（七次验收脚本工程尝试后 F0+F1 账本 0.5311 h > 0.5 h；无科学失败） |

## 4. 未启动与交接

- **F2 未启动**：无 REAL s42 修复版权重、无新评分；旧 REAL s42 仅诊断、禁止 warm-start；旧 META s42 的真实 1,460 周期逐位重放未完成（仅合成 / 单测级）。
- **F3 未启动**：无 `decision.json`、无修复版留出 station-equal。
- 资源：新增 **0.5311 GPU·h**（≤ 6）；仅 GPU 2 / 3；HDD 新增 < 0.1 GiB；NVMe 0；2008–2017 / 2022 / 2023 数值读取 0；无遗留 tmux；GPU 2/3 释放。
- 交接：`research_v2_r1b_fix` ｜ `F1_BLOCKED / BLOCKED_RESOURCE` ｜ 下一责任端 = **研究端**：(a) 裁定 F0 阶段超限（+0.095 h）与 F1 七次工程尝试是否追认；(b) 若继续，明确新增 F1 额度（≈ 0.15 h，剩余 ≈ 6 min GPU：统计 ≈ 1 / 重放 ≈ 3.5 / 基准 ≈ 1），之后 F2 ≤ 5 h、F3 ≤ 0.5 h 仍在 6 h 内（已用 0.531 h）；或终止本轮修复 ｜ branch `main`，plan `d91a6e2`（交付 `852d984`），delivery SHA 见提交记录 ｜ 证据：HDD `outputs/research_v2_r1b_fix/20261225T072101Z/`（f0 / f1 / ledger / logs），小表 `docs/experiment_logs/research_v2_r1b_fix_tables/{f0,f1}/` ｜ 停止条件：**止于 F1；不重训、不进 R2、不改架构、不解封；等待研究端独立复核。**

**解释限制**：本轮所有"通过"均为工程 / 等价性证据（修复正确、META 可逐位复用、物理特征对账），**不构成**对真实数值归因的任何新科学结论；原 R1b 的 REAL 结果因单位错配已被研究端作废，修复版 REAL 的归因效应待 F2/F3 在另行授权下测定。
