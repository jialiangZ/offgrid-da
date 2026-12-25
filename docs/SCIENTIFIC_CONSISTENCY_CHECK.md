# 科学一致性检查（项目级 Skill `scientific-consistency-check`）

更新：2026-12-26。适用范围：仅本仓库（`.opencode/skills/scientific-consistency-check/`，OpenCode 自动发现；其他代理按本文档执行同样的流程）。
本机制**只增加验证**，不修改任何已冻结的科学合同（Dataset V1.0.1、D5 发布件、协议阈值、模型结构、种子与配方）。

## GPU-first 调试规则（2026-12-26 起）

所有未来 GPU 实验、代码修改与故障定位，直接使用空闲的授权物理 GPU 2/3，在实际设备、DataLoader、进程及正式入口对应路径上做小规模限时调试。**不要在 CPU 上调试**：凡将在 GPU 上执行的代码，CPU 上的试跑、冒烟、重放、前向或"CPU 等价"检查都不是调试步骤，不能说明 GPU 行为，也不得写入计划、脚本、评审或交接中作为阶段或证据；GPU 2/3 都忙时等待或协调，不退回 CPU。**取消强制 CPU 预检、CPU 冒烟和 CPU→GPU 重复验证阶段；GPU 调试不需要先取得 CPU 测试 PASS。** 纯静态检查、文件签名、CPU 固有计算或有独立价值的数学参考与设备无关单元测试仍可按需执行，不为 GPU 调试设置前置阻碍，也不构成 GPU 代码的调试阶段。正式训练 / 评价 / 数据构建仍须有一致性 PASS、实际 GPU 相关证据及实验自身的数据/权限/封存/预算门禁；调试结果不可冒充正式实验。GPU 0/1 保留给他人。历史预注册及已停止实验不追溯改写或自动恢复。

机制对应："实际 GPU 相关证据"用 `consistency_check.py --gpu-evidence PATH[:LABEL]` 绑定进 PASS 记录（记录同时标记 `gpu_code_touched`：本次改动是否触及 GPU 执行路径）；`launch_guarded.py --gpu` 与训练入口的形式路径在 `gpu_code_touched` 时要求该证据，CPU 形式运行与任何 GPU 调试都不要求。门禁本身是设备无关的正式回归，不是 GPU 调试的前置。

## 1. 目的

保证整个科研计算流程中数据的物理含义、数学定义、张量语义与代码实现始终一致——不能因为 shape 正确、代码能跑、loss 下降、
两臂结果一致或单个函数测试通过，就认定实现正确。本仓库的每一次科学性事故都满足这些条件（见 §7）：

- 物理观测（K / Pa / m·s⁻¹）减去**归一化**背景（R1b，`d_norm≈83.8` 而非 `0.238`；统计路径与算子测试都通过，REAL≈META 被当作科学结论）；
- 每周期**局部**站点索引被当作全局身份跨周期累计（R1b 留出评分，"5,150 站" vs 冻结 1,137 站）；
- 评估脚本用**硬编码**超参重建模型再 `load_state_dict`（step5，多尺度权重装进固定邻域结构）。

因此唯一有效的证据是：**独立参考实现或解析已知答案** + **反例（貌似合理的错误实现必须失败）或不变量**。

## 2. 组成

| 组件 | 路径 | 作用 |
|---|---|---|
| Skill 程序 | `.opencode/skills/scientific-consistency-check/SKILL.md` + `references/{checklist,incident-patterns}.md` | 代理执行程序：确定范围 → 沿数据流追踪定义 → 固定证据 → 运行门禁 → 处理发现；分领域检查清单；事故模式目录 |
| 账本 | `configs/consistency_ledger.yaml` | 20 个区域（数据层 / 归一化 / 评估 / 训练与检查点 / 模型 / 数据集 V2 / 预报契约 / 传统 DA / 工具），每条契约给出数学陈述、实现的代码路径、证明它的契约测试与证据类型 |
| 门禁脚本 | `scripts/consistency_check.py`（tool version 3） | 把 git diff 映射到区域，先收集应执行测试集合（含/不含标记过滤），再运行静态"单一事实来源"交叉校验 + 相关契约测试，核对 pytest 退出码与"全部实际执行"，写出记录 JSON（含 sha256），退出码 0/1；`--require-record [PATH|auto]` 为启动时复核 |
| 启动校验器 | `src/offgrid_da/consistency/guard.py` | `require_pass_record`：记录必须为 PASS、无 finding、pytest 退出 0 且全部收集到的测试各执行一次并通过、**代码指纹 == 当前工作树**、账本 sha 未变、head 为 HEAD 或其祖先、python/torch 版本一致、冻结数据清单 sha 未变；形式 GPU 启动（`require_gpu_evidence`）在记录标记 `gpu_code_touched` 时还要求附带的 GPU 见证文件存在且 sha 未变；否则 `PermissionError` |
| 启动包装器 | `scripts/launch_guarded.py` | tmux 形式启动的统一入口：先校验记录（带 `--gpu` 即按形式 GPU 启动校验），打印一行绑定（记录路径、sha256、代码指纹、head、GPU 见证）到日志，再 `exec` 命令；`--gpu 2|3` 钉卡；无有效记录则拒绝启动（退出码 2） |
| 静态校验 | `src/offgrid_da/consistency/static_checks.py` | 跨模块比较通道顺序 / 气压层 / 变量身份 / 网格 / 窗口与截断规则 / 单位（当前 262 条等式） |
| 契约测试 | `tests/test_consistency_contracts.py`（标记 `consistency`，15 项） | 只补既有测试未覆盖的缺口：静态校验 + 反例、令牌构建器的窗口/到报守卫、参考算子截断需显式、新息对归一化常数的不变量、身份键对周期内顺序的不变量、**最终评分器按 gid 聚合（AST 契约）**、签名覆盖全部行为参数、掩码先于算术、配置路径稳定、账本完整性与全仓库映射覆盖、影响映射、收集核对 / JUnit 解析 / NO_CHANGES、记录校验器的全部绑定、启动包装器的拒绝与执行 |
| 记录 | `outputs/consistency/<UTC>_<head7>_<status>.json`（HDD，不入库） | 变更文件、区域、静态校验、每个测试的通过/失败/跳过/缺失及原因、pytest 退出码、**代码指纹**（src/scripts/configs/tests/skill 的内容 sha）、环境版本、账本 sha、冻结数据清单 sha、状态 |

账本引用的其余测试都是**既有**回归测试（20 个区域共 165 个测试节点、含参数化 183 例，CPU、合成数据；按节点 id 引用，账本校验拒绝不存在、需要 GPU 或被门禁标记过滤器反选的测试）。148 个库模块与 239 个脚本 / 配置文件全部被区域认领或列入 `non_compute` 白名单（契约测试断言这一点；新增文件必须映射）。

## 3. 何时使用（嵌入点）

1. **任何新增或修改的数据路径代码**（`src/offgrid_da/**`、`scripts/`、`configs/`）：先按 Skill 程序追踪数据流、补证据，再提交。
2. **正式实验启动前**（训练、评估、数据构建 / 冻结 / 缓存）：**在改动尚未提交 / 推送时**运行门禁（或 `--diff <改动前的提交>`），`PASS` 记录的路径 + sha256 写入运行记录 / 预注册（`consistency: outputs/consistency/… sha256 …`）。然后经 `scripts/launch_guarded.py`（或自带校验的入口）启动。`FAIL` / `NO_CHANGES` 阻止启动。
3. **提交结果前**：同上；没有记录的数字必须标注"一致性未检查"，不得作为结论引用。
4. **复核结果时**：对照臂与处理臂相同、闭合异常干净、指标与 trainer 自身数字矛盾——先当作缺陷假设，对涉及区域运行门禁。
5. **研究端**：设计/评审时按 `references/checklist.md` 逐项提问；在无数据的机器上正式门禁会因数据依赖测试跳过而 `FAIL`（=未验证），记录为"未验证"即可；GPU 调试直接在服务器按实际执行路径进行——门禁的约束力落在启动实验的执行端。

## 4. 运行与读记录

```bash
python scripts/consistency_check.py --list            # 当前 diff（默认 origin/main）会触发哪些区域与测试
python scripts/consistency_check.py --diff HEAD~1    # 改动已提交时：覆盖它（HEAD~N / 计划或基线 SHA）
python scripts/consistency_check.py --area evaluation.denominators_and_pooling   # 强制追加区域
python scripts/consistency_check.py                   # 门禁本体：CPU、不占 GPU；独立契约回归（不作为 GPU 调试前置）
python scripts/consistency_check.py --gpu-evidence outputs/<run>/gpu_smoke.xml:pinned-GPU3-smoke   # 形式 GPU 启动前：把定向 GPU 结果绑进记录
python scripts/consistency_check.py --audit          # 账本覆盖视图：区域、测试数、未映射的库 / 脚本 / 配置文件
python scripts/consistency_check.py --require-record auto   # 启动前复核：对当前代码指纹有效的新 PASS 记录
python scripts/launch_guarded.py --id <id> --gpu 2 -- <命令>   # 形式运行的 tmux 启动包装器（无有效记录不启动）
pytest -m consistency -q                              # 只跑契约测试
```

状态：

| 状态 | 含义 | 能否启动正式实验 |
|---|---|---|
| `PASS` | 静态校验全部成立 ∧ 账本有效 ∧ 变更的库 / 脚本 / 配置文件均已映射（或 `non_compute`）∧ pytest 退出码 0 ∧ 收集到的每个测试各执行一次且通过（0 失败、0 跳过、0 错误、0 缺失）；记录绑定代码指纹、环境、账本 sha、冻结数据清单 sha | 能（经 `launch_guarded.py` 或自带校验的入口） |
| `FAIL` | 以上任一不满足；`FINDING` 行给出契约违反 / 未映射文件 / 失败·跳过（=未验证）·缺失的测试 / 非零退出码及原因 | 不能 |
| `NO_CHANGES` | 相对参照无任何差异（如已推送后再与 `origin/main` 比较）：本次改动**未被覆盖**，需 `--diff <改动前提交>` 重跑 | 不能 |
| `STATIC_PASS` | `--no-tests`：只有静态校验与映射 | 不能（仅供参考） |

"跳过不计为通过"与仓库既有回归规则一致。账本中对数据依赖测试的 `WARNING` 只在对应区域被选中时打印。记录生成后任何编辑（代码、脚本、配置、测试、Skill）或账本 / 数据清单变化都会使记录失效——`launch_guarded.py` 与 `--require-record` 会拒绝并要求重跑。

## 5. 新增 / 修改代码时的操作

1. **确定范围**：`--list`。变更的库 / 脚本 / 配置文件若无区域认领 → `FAIL`：在账本对应区域的 `paths` 加一行（若它承载数据语义），或加入 `non_compute`（纯迁移 / 代理 / 选卡类）。`--audit` 列出未映射文件。
2. **追踪数据流**：对触及的每个量，在每个边界写一行 `量 | 单位或域（物理 / 归一化—引用哪套统计）| shape 与维度顺序 | 身份命名空间 | 掩码 / 分母`；标出域变化、索引复用、掩码施加、reshape/broadcast 的位置。这份追踪属于变更记录。
3. **固定证据**：确认追踪跨越的每条契约在账本区域里有 (a) 独立参考或解析已知答案 + (b) 反例或不变量。优先复用既有测试；只在有缺口时新增（放在 `tests/test_consistency_contracts.py` 或模块测试旁，并在账本引用）。
4. **运行门禁**，读记录，附到运行记录 / 预注册。
5. **若发现旧有不一致**：不改写历史——在原文处加勘误指向、标注受影响数字（`INVALIDATED_BY_<原因>`）、单独记录新结果，并补上能提前发现的回归测试。

**不要**为了让测试通过而放宽容差（容差变更须在记录中给出浮点精度理由）；不要为某个具体 Bug 写特殊规则——提炼成量纲 / 身份 / 布局 / 分母 / 签名层面的通用契约。

## 6. 约束力

- `AGENTS.md`「Scientific Consistency Check」规定：正式训练 / 评估 / 数据构建必须附带 `PASS` 记录；`FAIL` / `NO_CHANGES` 阻止启动；无记录结果标注"未检查"；形式运行经 `launch_guarded.py` 启动。
- **启动时强制**（不依赖代理自觉）：`scripts/launch_guarded.py` 在 `exec` 命令前调用 `require_pass_record`——无有效记录退出码 2、不启动；通用训练入口 `train_obs_time.py` / `train_single_cycle.py` 的形式路径（非 `--trial`）直接调用 `enforce_formal_launch`；research_v2 的 `resume_authorization` 亦绑定记录。`--trial` 路径打印"consistency: UNCHECKED"后继续，但不得作为结果引用。
- **记录不可复用**：`require_pass_record` 重新计算当前工作树的代码指纹（src/scripts/configs/tests/skill 全部文件内容）、账本 sha、冻结数据清单 sha，并核对 python/torch 版本与 head 祖先关系；任一不符即拒绝并列出原因。tool version < 3 的旧记录（无收集核对 / 无指纹）一律拒绝，需重跑门禁。
- **判据封闭**：`PASS` 当且仅当 无 finding ∧ 静态校验成立 ∧ pytest 退出码 0 ∧ 收集到的测试数 == 实际执行数 且全部通过；被标记过滤器反选的账本测试、未执行 / 重复执行 / 未选却执行的测试都是 finding。
- 账本完整性由常规回归保障：`tests/test_consistency_contracts.py::test_ledger_is_valid_and_every_referenced_test_exists` 与 `test_impact_mapping_selects_areas_tests_and_flags_unmapped_src` 在全套测试中运行——引用了不存在 / GPU / 被反选的测试、失效的路径映射、未映射的库 / 脚本 / 配置文件都会失败。
- 变更的 `tests/*.py` 会整文件重跑（含 GPU 回归测试的文件按 CPU 节点展开，GPU 测试列入记录另行在 GPU 2/3 运行）；`src/offgrid_da/**`、`scripts/**`、`configs/**` 的变更必须被账本认领或列入 `non_compute`。

## 7. 历史事故 → 通用原则（摘要；全文见 Skill 的 `references/incident-patterns.md`）

| 模式 | 事故 | 反例 / 不变量检查 |
|---|---|---|
| P1 跨模块单位 / 域混用 | R1b 新息、old-A 用新统计、露点当 MSLP | 实际编码器输入 vs 独立算子；物理新息对归一化常数不变；归一化背景相减必须失败 |
| P2 索引无命名空间 | R1b 站点局部索引、传统 DA 区域元组顺序、D53b 字段名 | ≥2 周期成员变化的夹具；按冻结全局 id 聚合对顺序不变，按局部索引则合并/分裂 |
| P3 结构在 state_dict 之外 | step5 错载 | 签名覆盖全部行为参数；恢复结构用检查点自身配置；锚点自检 |
| P4 缓存 / 签名覆盖不全 | V1.0.1 P1、Plan E 签名漂移、load_config 解析软链 | 扰动每个参数 → 键必须变；命中路径 = 未命中路径的严格性 |
| P5 分母 / 权重约定 | Round-1 E2、AIFS P2、den_of_mask ×121、传统 DA 站数、组指标语义 | 手算小案例（单格、赤道、两层不同分母）；每个数字写明分母 |
| P6 比较方向 | Phase 1A.2 R1、1A.1 E5 | 方向按名字固定；影子决策对抗顺序 |
| P7 上游文件 / 时间轴语义 | NNJA 同名文件覆盖、AIFS 6 h 错位、跨年尾片 | 周期级联查清单↔记录↔缓存键↔文件名↔参考时间；边界对象显式解码 |
| P8 掩码作用于错误维度 | C0 logp、掩码平台合并、AIFS 波带零填充、fp16 广播 | 逐变量零化图；极端值掩码记录贡献恰为 0 |
| P9 解码量物理含义 | IOB 浮标、DGOT 湍流、纬度顺序、ascatt | 已知报文逐列断言；约定（风向）测试 |
| P10 访问 / 划分隔离太晚 | 别名站泄漏、D53b 封存门 | opener spy 证明在路径 / IO 之前拒绝 |
| P11 异常被读成科学 | REAL≈META、P2 STOP、k≈0.95 | 对照相同 / 过于干净先当缺陷假设；合成阳性对照 |

## 8. 不做什么

- 不修改冻结合同；与冻结合同冲突的检查结果是交给研究端的发现。
- 不限定未来模型结构或训练方法：新模型 / 方法在账本中增加区域或契约及其证据即可。
- 不要求、也不接受 CPU 调试阶段：GPU 相关代码只在空闲 GPU 2/3 上调试，CPU 上的试跑 / 冒烟 / 重放不是调试步骤；相关 GPU 集成与回归结果单独记录。现有账本面向设备无关的正式契约回归；不要求先运行该回归才能开展 GPU 调试。
- 不替代预注册、数据访问门禁和预算门禁；未来的实验计划不得再把 CPU 调试、CPU-first 冒烟、CPU 等价检查或重复 CPU 预检列为任何阶段，也不得以旧计划为模板。
