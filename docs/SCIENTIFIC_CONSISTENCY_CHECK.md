# 科学一致性检查（项目级 Skill `scientific-consistency-check`）

更新：2026-12-26。仅本仓库；OpenCode 自动发现，其他代理按本文档执行。只增加验证，不修改任何冻结合同（Dataset V1.0.1、D5 发布件、协议阈值、模型结构、种子与配方）。规则见根目录 `AGENTS.md`。

## 调试设备规则（2026-12-26 起）

GPU 相关代码只在**空闲的 GPU 2/3** 上、沿真实设备 / DataLoader / 进程 / 入口调试，**不在 CPU 上调试**：CPU 上的试跑、冒烟、重放、前向或"CPU 等价"检查都不是调试步骤，不能说明 GPU 行为，不得写入计划、脚本、评审或交接。GPU 2/3 都忙时等待，不退回 CPU。静态检查、文件签名、CPU 固有计算、数学参考与设备无关单元测试可按需执行，但不是 GPU 调试的前置阶段。正式运行仍须有一致性 PASS、实际 GPU 证据及实验自身的门禁；调试结果不可冒充正式实验。历史协议不追溯改写。

## 1. 目的

shape 正确、代码能跑、loss 下降、两臂一致、单函数测试通过，都不是实现正确的证据——本仓库每次科学性事故都满足这些条件：物理观测减去**归一化**背景（R1b，`d_norm≈83.8` 而非 `0.238`）；每周期**局部**站点索引被当作全局身份累计（"5,150 站" vs 冻结 1,137）；评估用**硬编码**超参重建模型再 `load_state_dict`（step5）。有效证据只有一种：**独立参考实现或解析已知答案** + **反例（貌似合理的错误实现必须失败）或不变量**。

## 2. 组成

| 组件 | 路径 | 作用 |
|---|---|---|
| Skill | `.opencode/skills/scientific-consistency-check/`（`SKILL.md` + `references/`） | 程序：定范围 → 追踪数据流 → 固定证据 → 跑门禁 → 处理发现；分领域检查清单；事故模式 |
| 账本 | `configs/consistency_ledger.yaml` | 20 个区域，每条契约含数学陈述、代码路径、设备无关测试、证据类型；`non_compute` 白名单；`artefacts` 冻结数据清单 |
| 门禁 | `scripts/consistency_check.py` | diff → 区域 → 收集应执行测试 → 静态交叉校验 + 契约测试 → 核对退出码与全部执行 → 记录 JSON |
| 校验器 | `src/offgrid_da/consistency/guard.py` | `require_pass_record`：启动时复核记录对当前代码 / 账本 / 环境 / 数据清单 / GPU 见证仍然有效 |
| 包装器 | `scripts/launch_guarded.py` | tmux 正式启动入口：先校验再 `exec`；`--gpu 2|3` 钉卡；无有效记录不启动 |
| 静态校验 | `src/offgrid_da/consistency/static_checks.py` | 跨模块比对通道顺序 / 气压层 / 变量身份 / 网格 / 窗口与截断 / 单位（262 条等式） |
| 契约测试 | `tests/test_consistency_contracts.py`（`consistency`，15 项） | 只补既有测试的缺口：静态校验反例、窗口/到报守卫、参考算子截断、新息不变量、身份顺序不变量、评分器按 gid 聚合（AST）、签名覆盖、掩码先于算术、配置路径、账本完整性、影响映射、收集核对、记录校验、包装器 |
| 记录 | `outputs/consistency/<UTC>_<head>_<status>.json`（不入库） | 变更、区域、静态校验、逐测试结果、退出码、代码指纹、环境、账本 sha、数据清单 sha、GPU 见证 |

账本另引用 165 个既有回归测试节点（183 例，设备无关、合成数据）；账本校验拒绝不存在、需 GPU 或被标记过滤器反选的测试。148 个库模块与 239 个脚本 / 配置全部被认领或列入白名单（契约测试断言）。

## 3. 何时与如何

1. **改了数据路径代码**（`src/`、`scripts/`、`configs/`）：按 Skill 追踪数据流，补证据，再提交。
2. **正式运行前**：推送前跑门禁（或 `--diff <改动前提交>`），把 `consistency: <记录路径> sha256 <sha>` 写入运行记录；经 `launch_guarded.py` 启动。`FAIL` / `NO_CHANGES` 阻止启动；无记录的数字标注"一致性未检查"，不作结论。
3. **复核结果**：对照臂 ≈ 处理臂、闭合异常干净、指标与 trainer 自身数字矛盾——先当缺陷假设，对涉及区域跑门禁。
4. **研究端**：按 `references/checklist.md` 提问；无数据的机器上门禁因数据依赖测试跳过而 `FAIL`（=未验证），记录为"未验证"；GPU 调试直接在服务器上做。

改动流程：`--list` 看范围（未映射的库 / 脚本 / 配置 → `FAIL`，在账本加一行或入 `non_compute`）→ 每个边界写一行 `量 | 单位/域 | shape 与维度顺序 | 身份命名空间 | 掩码/分母` → 每条契约有 (a) 独立参考或解析答案 + (b) 反例或不变量（复用既有测试，缺口放 `tests/test_consistency_contracts.py`）→ 跑门禁、附记录 → 发现旧问题：勘误指向 + `INVALIDATED_BY_<原因>` + 单独记录新结果 + 补回归，不改写历史。不放宽容差（须有浮点精度理由）；不为单个 Bug 写特例。

## 4. 命令与状态

```bash
python scripts/consistency_check.py --list [--diff REF]          # diff 触发的区域与测试
python scripts/consistency_check.py [--diff HEAD~1]              # 门禁；已提交时用 --diff <改动前提交>
python scripts/consistency_check.py --audit                      # 账本覆盖与未映射文件
python scripts/consistency_check.py --gpu-evidence FILE:LABEL    # 把钉卡 GPU 结果绑进记录（形式 GPU 启动）
python scripts/consistency_check.py --require-record [PATH|auto] [--for-gpu-run]   # 启动前复核
python scripts/launch_guarded.py --id <id> --gpu 2 -- <命令>     # 正式启动包装器
pytest -m consistency -q                                         # 只跑契约测试
```

| 状态 | 含义 | 可启动正式实验 |
|---|---|---|
| `PASS` | 静态校验成立 ∧ 变更全部映射 ∧ pytest 退出 0 ∧ 收集到的测试各执行一次且全部通过；记录绑定代码、环境、账本、数据清单 | 是 |
| `FAIL` | 任一不满足；`FINDING` 给出原因（契约违反 / 未映射文件 / 失败·跳过·缺失测试 / 非零退出码） | 否 |
| `NO_CHANGES` | 相对参照无差异（如推送后比 `origin/main`）：改动未被覆盖 | 否 |
| `STATIC_PASS` | `--no-tests`，仅供参考 | 否 |

跳过不计为通过。记录生成后任何编辑（代码、脚本、配置、测试、Skill）或账本 / 数据清单变化都会使其失效。

## 5. 约束力

- `AGENTS.md` 规定正式运行须附 `PASS` 记录并经 `launch_guarded.py` 启动；该包装器在 `exec` 前调用 `require_pass_record`，无有效记录退出码 2。`train_obs_time.py` / `train_single_cycle.py` 的形式路径与 research_v2 的 `resume_authorization` 同样校验；`--trial` 打印 "consistency: UNCHECKED" 后继续。
- 校验器重算当前代码指纹（src / scripts / configs / tests / skill 全部文件）、账本 sha、数据清单 sha，核对 python / torch 版本与 head 祖先关系；触及 GPU 执行路径（`gpu_code_touched`）的形式 GPU 启动还须有 `--gpu-evidence` 绑定的钉卡结果，文件变化即拒绝；tool version < 3 的旧记录一律拒绝。
- `PASS` 判据封闭：无 finding ∧ 静态校验成立 ∧ 退出码 0 ∧ 收集数 == 执行数 ∧ 全部通过。
- 账本完整性由常规回归保障：引用了不存在 / GPU / 被反选的测试、失效的路径映射、未映射的文件都会使契约测试失败。

## 6. 历史事故 → 通用原则（摘要；全文见 `references/incident-patterns.md`）

| 模式 | 事故 | 反例 / 不变量检查 |
|---|---|---|
| P1 跨模块单位 / 域混用 | R1b 新息、old-A 用新统计、露点当 MSLP | 实际编码器输入 vs 独立算子；物理新息对归一化常数不变 |
| P2 索引无命名空间 | R1b 站点局部索引、传统 DA 区域元组顺序、D53b 字段名 | 成员变化的 ≥2 周期夹具；按冻结全局 id 聚合对顺序不变 |
| P3 结构在 state_dict 之外 | step5 错载 | 签名覆盖全部行为参数；结构来自检查点自身配置；锚点自检 |
| P4 缓存 / 签名覆盖不全 | V1.0.1 P1、Plan E 签名漂移、load_config 解析软链 | 扰动每个参数键必变；命中路径 = 未命中路径 |
| P5 分母 / 权重约定 | Round-1 E2、AIFS P2、den_of_mask ×121、传统 DA 站数 | 手算小案例；每个数字写明分母 |
| P6 比较方向 | Phase 1A.2 R1、1A.1 E5 | 方向按名字固定；影子决策对抗顺序 |
| P7 上游文件 / 时间轴语义 | NNJA 同名文件、AIFS 6 h 错位、跨年尾片 | 周期级联查清单↔记录↔缓存键↔文件名↔参考时间 |
| P8 掩码作用于错误维度 | C0 logp、掩码平台合并、AIFS 波带零填充、fp16 广播 | 逐变量零化；掩码后的极端值贡献恰为 0 |
| P9 解码量物理含义 | IOB 浮标、DGOT 湍流、纬度顺序、ascatt | 已知报文逐列断言；约定测试 |
| P10 隔离太晚 | 别名站泄漏、D53b 封存门 | opener spy 证明在路径 / IO 之前拒绝 |
| P11 异常被读成科学 | REAL≈META、P2 STOP、k≈0.95 | 对照相同 / 过于干净先当缺陷假设；合成阳性对照 |

## 7. 不做什么

- 不修改冻结合同；与冻结合同冲突的检查结果是交给研究端的发现。
- 不限定模型结构或训练方法：新方法在账本加区域与证据即可。
- 不是 CPU 预检，也不替代 GPU 执行证据；未来计划不得把 CPU 调试、CPU-first 冒烟、CPU 等价检查列为阶段。
- 不替代预注册、数据访问与预算门禁。
