# research_v2_r0_r1a ｜ Arches 十年 NC 泛化与候选冻结报告（R0 + R1a）

| 项 | 值 |
|---|---|
| 实验 ID | `research_v2_r0_r1a`（D6 前半段） |
| 报告日期 / 运行区间 | **2026-12-24**（运行 2026-12-23 22:40 → 12-24 15:xx CST；UTC 运行 ID `20261223T144428Z`） |
| 执行计划 | [`RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md`](../RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md) @ `de7163b`（内容 sha `349b75db…`，索引 `4603c90`）；预注册 `protocol.json` sha `a29e3e19…`（提交 `3f1fb2b`，先于任何新增校验 / 数值运行 / 训练） |
| 执行代码 | 实现提交 `a5f9680`（R0.1）→ `35023b6`（R0.2）→ `8871f99`/`e021582`（R1a）→ `bf3b418`（用户授权：不限速 + GPU 2/3 并行；A0/A1 四次训练均在此提交）→ `fa108c6`（收尾检查修正）→ 本报告提交（`metrics.den_of_mask` 修正、裁决脚本、表导出）；最终交付 SHA 见 §7 |
| 数据 | NC train 2008–2017 **14,612**（每相位 3,653；D5 运行 `20261221b` 终态 NC_READY）；2021 validation **1,460**（每相位 365，V1.0.1 val 逐条一致）；R0.2 固定 8 个 2020 周期；2022/2023 仅元数据，**2023 SEALED 字节未动** |
| 背景 / 参照 | AIFS-single-1.1（ckpt `6acedcd2…`）+6h，N320→0.25°→7×7 box→1.5°，82 通道；目标 ERA5 1.5°（WB2 conservative）。不读任何观测（NC 臂）；单周期分析场评估（t 时刻分析场）；R0.2 的 +6h 仅接口诊断，不读 t+6h ERA5、不计技巧分 |
| 比较臂 | BG（原始背景）、old-A（Phase 1A A s42/s43 best，2018–2020 训练，只读前向，旧规范输入 / 物理量计分）、A0（Arches + EMA + early stop + warmup/cosine，s42 与并行 s43）、A1（A0 + DropPath 0.10，s42 与并行 s43） |
| 指标 / 单位 | 主 score = √(Σ_c w_c·MSE_norm,c)：cos-lat SSE 汇总 1,460 周期后单次开方，十年 σ 与 10 组各 0.1 权重（无量纲）；逐通道物理 RMSE（各自单位）；7 日循环块 bootstrap 5000 次、seed 20261223 |
| 证据 | 运行记录 [`2026-12-23_research_v2_r0_r1a_运行记录.md`](2026-12-23_research_v2_r0_r1a_运行记录.md)；小表 [`research_v2_r0_r1a_tables/`](research_v2_r0_r1a_tables/)（`prereg/`、`r0/`、`r1a0/`、`r1a/`）；HDD `outputs/research_v2_r0_r1a/20261223T144428Z/`（逐周期记录与 checkpoint 留 HDD，sha 见 `r1a/hdd_artefact_shas.json`） |
| 设备 / 并行 | GPU 3（R0.2 / R0.3 / R1a.0 / A0 s42 / A1 s42）、GPU 2（A0 s43 / A1 s43，用户授权并行）；≤ 2 卡，GPU 0/1 未用；确定性核（math SDPA + cuDNN deterministic + CUBLAS workspace） |
| **裁决** | **R0_PASS / READY_FOR_R1A → R1a.0_PASS → A0 s42 FAIL（T2M 保护项）→ A1 s42 FAIL（主门 + T2M）→ `R1A_FAIL`：候选未冻结，新旧权重均保留，按协议停止（不加种子、不启 R1b/R2–R5）** |

## 0. 首页回答

| 问题 | 回答 |
|---|---|
| R0 门禁 | **全部通过**：封存 / 合同 / 日历 / AIFS 锁定一致（2023 数值读取 0）；研究读取门禁真实根矩阵 184/184、opener 0；96 样本物理对账 96/96 逐位相等；原生写回冒烟 8/8（身份与零路径 0 超限、写回不变量成立、响应为噪声的 73–205×）；真实数据预检与离线回归（456/0/1）通过；R0 GPU 0.338 h |
| A0（Arches + EMA + early stop，十年训练） | 两种子均完成全部预算 73,060 步（未早停，best 即末步）。**J*₄₂ = 0.914629、J*₄₃ = 0.914439**：较 BG（1.004816）**+8.98 % / +8.99 %**，较同种子 old-A（0.916394 / 0.916747）**+0.193 % / +0.252 %**；U10/V10/MSLP 与海洋×06/18Z 风均优于 old-A（风 −0.73…−0.82 %，海洋×06/18Z 风 −2.2…−2.8 %）；**T2M 较 old-A 退化 +0.855 % / +0.812 %（保护门 ≤ 0.5 %）→ 单种子门 FAIL**；上位势 z_100–z_300 各 >1 %（复核标记） |
| A1（+DropPath 0.10） | J*₄₂ = 0.916151、J*₄₃ = 0.916428：较 old-A 仅 **+0.027 % / +0.035 %（< 0.1 % 主门 FAIL）**，T2M +0.995 % / +0.923 %（FAIL）；风仍优于 old-A。DropPath 未改善泛化，整体劣于 A0 |
| 两种子 bootstrap（7 日循环块，5000 次） | A0 相对 old-A **+0.222 % [+0.192, +0.254]**（相对 BG +8.98 % [+8.87, +9.10]；3/14 日块敏感性 [+0.200,+0.244] / [+0.183,+0.262]）；A1 +0.031 % [−0.003, +0.065]。区间下界 > 0 仅表示时间采样不确定性下的方向，**不替代单种子门**；未校正配方 / 种子选择 |
| 候选冻结 | **未产生**（`R1A_CANDIDATE_PASS` 未达成）。四个 EMA best checkpoint 原样保留（sha 见 §5），不覆盖既有 best / 默认 NC / 下游配置 |
| 风场风险 | 历史 A 对 S 的 1.08–1.09 % 风场劣势：新 A0 对 old-A 的风场已反超（−0.73 % / −0.76 %），**未再出现**；S 未重跑，不作公平匹配对照 |
| 边界 | 2022 数值读取 0；2023 数值读取 0、SEALED / superseded / 后继证书 / CURRENT 字节与 sha 不变；DA / 预报技巧评分 0；R1b、R2–R5 未启动 |

## 1. R0：时间与写回证据（摘要，详见运行记录 §1–§4）

- **封存与合同**：READY 第 20 次签名 `1b6ffde3…`、流水线 `772b4ae0…`、终态 NC_READY（`c4674374…`）、120 月清单 sha 与 14,612 ID 精确对账、统计文件 sha（`f5c5902a…` / `78468c70…`）、2023 封存链（SEALED `bbdf609c…` / superseded `bde3d1f4…` / successor `c6e501d6…` / CURRENT）全部一致；OPEN 不存在、supervisor 不活动。
- **时间可用性（表 A）**：ERA5 4D-Var 为 12 小时窗 09–21Z / 21–09Z（ECMWF 文档、Hersbach et al. 2020 §2.2）；目标场 t 的同化窗在 t 后 +9 h（00/12Z）或 +3 h（06/18Z）关闭；背景的 t−6h 输入帧其同化窗在 **06/18Z 周期于 t 后 3 h 关闭**（计划要求审计的风险成立）；整条链 retrospective，ERA5 实际可用时间 UNKNOWN。
- **读取门禁**：`ResearchBinding` 五用途（fit / val / r0_native / metadata / da）；2022/2023/2024+ 由 ID 字符串先于任何日历 / 路径 / IO 拒绝；真实根矩阵 184/184、opener 0；96 样本物理对账背景 / 目标 / 归一化 96/96 逐位相等；35 个 ERA5 分片签名核验（2021 分片首次计算并登记）。
- **原生写回冒烟 8/8**：xb(t) 身份对 V1 组装背景与 D4.2b A0 均 0 主判据超限 / 0 报警（2t RMSE ≈ 0.0019 K）；三条零路径（同进程重复 / 新进程重启 / 零增量写回）0 超限，2t 噪声 RMSE ≈ 0.0019 K；零增量写回前后 native 全部数组逐位相同；单变量 / 单层映射正确；常数增量写前精确、写后误差 0.5×(2 ULP)；+0.5 K 的 t2m / t500 在 t+6h 的响应为噪声的 73–98× / 190–205×。首次尝试的 init 日期缺陷（t−6h 而非 t）被有效性检查捕获，证据保留后修正（工程复测 #1）。
- **预检与回归**：真实数据预检全部通过（恒等、经度平移等变 80 列、极区、往返、汇总精度、一步训练、EMA 重载、DropPath、验证拒绝）；离线回归 456 通过 / 0 失败 / 1 跳过（钉卡被回归自身占用）/ 43 取消选择。

## 2. R1a.0：试运行、资源与旧 A 参照

冒烟（恒等 / EMA 公式 / 梯度 / 损失下降 / DropPath）通过；**精确恢复逐位相同**（40+10 == 50），确定性核下两次全新运行逐位相同（默认核相差 7e-9）；资源基准（限速 50 MiB/s）最坏 26.6 h ≤ 34，随后用户授权取消限速并双卡并行（运行记录 §5.1）。旧 A 匹配参照：**J₄₂ = 0.916394、J₄₃ = 0.916747、BG = 1.004816**（十年合同），历史锚点（旧合同）复现 0.79962314 / 0.79992340（相对差 1.3e-10 %）。

## 3. 正式训练矩阵

四次正式训练（A0 s42 / A0 s43 / A1 s42 / A1 s43，提交 `bf3b418`，GPU 3 / GPU 2 两两并行，不限速，确定性核），每次 **73,060 updates = 5 个完整十年遍历**，均**未早停**（每半轮验证持续改善至末步，best 即末验证步）。

| 运行 | EMA best（= 末步） | RAW 末步 | fit-192 EMA | train–val 差 | 末两间隔改善 | GPU·h | 峰值显存 | best.pt sha |
|---|---|---|---|---|---|---|---|---|
| A0 s42 | **0.914629** | 0.915044 | 0.892683 | 0.0219 | 0.050 %（末间隔 0.026 %） | 5.42 | 11,034 MiB | `8bfdb03a…` |
| A0 s43 | **0.914439** | 0.914762 | 0.892487 | 0.0220 | — | 5.55 | 11,034 MiB | `5aa38cd5…` |
| A1 s42 | **0.916151** | 0.916519 | 0.895862 | 0.0203 | — | 4.95 | 11,033 MiB | `c97e8987…` |
| A1 s43 | **0.916428** | 0.916709 | 0.896278 | 0.0202 | — | 4.80 | 11,033 MiB | `addd1f59…` |

验证曲线（EMA，step 7306 → 73060，每半轮）：A0 s42 0.94215 → 0.92975 → 0.92447 → 0.92102 → 0.91885 → 0.91702 → 0.91605 → 0.91509 → 0.91487 → **0.91463**；A0 s43 0.94188 → … → **0.91444**；A1 s42 0.94526 → 0.93228 → 0.92659 → 0.92306 → 0.92080 → 0.91890 → 0.91781 → 0.91682 → 0.91642 → **0.91615**；A1 s43 → **0.91643**。EMA 优于 RAW 0.035–0.045 %；fit-192（训练侧固定 192 周期，同 EMA 权重）与验证差约 0.020–0.022（可能含年代气候差异，非已证明的过拟合消除）；训练块损失均值 0.907 → 0.800（A0）、0.915 → 0.812（A1），梯度范数均值 1.44 → 0.96 / 1.51 → 0.99，裁剪比例 0.62 → 0.36 / 0.67 → 0.38；lr 余弦 3e-4 → 1.5e-5。完整曲线 `r1a/validation_curves.csv`、`training_blocks.csv`。

## 4. 评价与门禁（2021 开发验证；1,460 周期，相同顺序 / 权重 / 分母）

**主表**（十年合同，EMA best）：

| 臂 | score | U10 (m/s) | V10 (m/s) | T2M (K) | MSLP (Pa) | z_500 (m²/s²) | T850 (K) |
|---|---|---|---|---|---|---|---|
| BG | 1.004816 | 0.38420 | 0.39220 | 0.42981 | 26.056 | 19.855 | 0.31135 |
| old-A s42 | 0.916394 | 0.34002 | 0.34880 | 0.37173 | 22.062 | 17.987 | 0.28788 |
| old-A s43 | 0.916747 | 0.33993 | 0.34892 | 0.37186 | 22.050 | 18.005 | 0.28823 |
| **A0 s42** | **0.914629** | 0.33755 | 0.34615 | **0.37490** | 21.917 | 18.129 | 0.28879 |
| A0 s43 | 0.914439 | 0.33732 | 0.34605 | 0.37488 | 21.910 | 18.124 | 0.28848 |
| A1 s42 | 0.916151 | 0.33811 | 0.34668 | 0.37543 | 21.959 | 18.163 | 0.28935 |
| A1 s43 | 0.916428 | 0.33816 | 0.34686 | 0.37529 | 21.964 | 18.156 | 0.28937 |

**单种子门**（锁定阈值见计划 §7；`r1a/decision_*_s4?.json`）：

| 判据 | A0 s42 | A0 s43 | A1 s42 | A1 s43 |
|---|---|---|---|---|
| 100·(B−J*)/B ≥ 0.1 % | +8.975 ✓ | +8.994 ✓ | +8.824 ✓ | +8.796 ✓ |
| 100·(J_s−J*)/J_s ≥ 0.1 % | +0.193 ✓ | +0.252 ✓ | **+0.027 ✗** | **+0.035 ✗** |
| U10 / V10 不劣于 BG，对 old-A ≤ +0.5 % | −0.73 / −0.76 ✓ | −0.77 / −0.82 ✓ | −0.56 / −0.61 ✓ | −0.52 / −0.59 ✓ |
| T2M / MSLP 对 old-A ≤ +0.5 % | **+0.855 ✗** / −0.658 ✓ | **+0.812 ✗** / −0.632 ✓ | **+0.995 ✗** / −0.467 ✓ | **+0.923 ✗** / −0.386 ✓ |
| 海洋×06/18Z U10 / V10 对 old-A ≤ +1.0 % | −2.23 / −2.59 ✓ | −2.55 / −2.83 ✓ | −1.77 / −2.14 ✓ | −1.91 / −2.16 ✓ |
| 稳定性（last ≤ best + 0.3 %；仍改善 ≥ 0.1 % 则 INCONCLUSIVE） | ✓（best=末步；末间隔 0.026 %） | ✓ | ✓ | ✓ |
| 重载（best → 新副本有限、analysis = xb + inc、全量复现 best） | ✓ 精确 | ✓ 精确 | ✓ 精确 | ✓ 精确 |
| 组 / 层复核 | 标记：z_100–z_300 各 >1 %（1.41 / 1.66 / 1.89 / 1.58）、w_1000 +3.5 %；组 2t +0.86 %、z +0.85 % | 同类 | 同类 | 同类 |
| **裁决** | **FAIL**（T2M 保护项） | FAIL（并行，不计入） | **FAIL**（主门 + T2M） | FAIL（并行，不计入） |

**分层**（A0 s42 vs old-A s42，`r1a/strata.csv`）：陆地 T2M 0.6414 vs 0.6354 K（+0.95 %）、海洋 T2M 0.1774 vs 0.1769 K（+0.32 %）——T2M 退化主要在陆地；高地 T2M 0.7122 vs 0.7136（−0.2 %）；风在所有分层均优（陆地 U10 −1.5 %，海洋 U10 −0.5 %）；相位：06/18Z 改善（score 0.7369 vs 0.7461；0.7508 vs 0.7602），00/12Z 略差（1.0573 vs 1.0538；1.0591 vs 1.0555）；四季均改善（DJF 0.9230 vs 0.9259 … SON 0.8979 vs 0.8988）。

**两种子 bootstrap**（`r1a/r1a_decision_A0.json` / `_A1.json`）：A0 相对 old-A +0.222 % [+0.192, +0.254]（逐种子 +0.193 / +0.252），相对 BG +8.98 % [+8.87, +9.10]；A1 +0.031 % [−0.003, +0.065]。按 §7，候选要求两个种子的单种子门**全部**通过，A0/A1 均未满足 → `R1A_FAIL`；bootstrap 下界 > 0 不改变裁决，亦未校正配方选取与种子总体。

## 5. 候选冻结清单

**未产生 `R1A_CANDIDATE_PASS`，不冻结候选，不改默认 NC。** 按协议新旧权重均保留（只读、原路径）：

| 文件（HDD `r1a/<run>/best.pt`） | sha256 | 内容 |
|---|---|---|
| `A0_s42/best.pt` | `8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3` | EMA shadow @ 73,060，score 0.914629 |
| `A0_s43/best.pt` | `5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990` | EMA shadow @ 73,060，score 0.914439（并行，不计入） |
| `A1_s42/best.pt` | `c97e8987c9cbc2f33a5382b45234fd09d31c38566d77e9d5c75c1bce74379b0d` | EMA shadow @ 73,060，score 0.916151 |
| `A1_s43/best.pt` | `addd1f59f503f1dcdf470e1fcd9bf976aac9b5ec62e58594b1ee076900684575` | EMA shadow @ 73,060，score 0.916428（并行，不计入） |

共同合同：模型 `ArchesStyleNC` d=96/192、heads 4/8、3/3/3 对、MLP 4、窗 6×8 / 6×10（4,209,880 参数，state_dict 255 张量 float32）；归一化 = D5 十年 `state_stats`（sha `f5c5902a…`，`raw_train_mean/std` 对 xb 与 y 同用）+ `loss_weights`（`78468c70…`）；静态 8 字段标准化 sha = Phase 1A 记录（npz `42db6378…`）；训练数据签名 = 可信日历 `45eba715…` 的 14,612 个 nc_train ID（sha `e895bfdb…`）+ 120 月清单；代码 `bf3b418`（训练）/ `fa108c6`（收尾检查）；设备 GPU 2/3（UUID 记录于 config）。

## 6. 限制与未验证项

- 2021 为 Phase 1A 已重复使用的开发验证集：所有数值（含 bootstrap 区间）为开发结果，未校正模型 / 配方 / 种子选择；不能声称独立测量归因。
- old-A 为 2018–2020 训练的历史精度锚，非同分区因果对照；新十年训练与旧时期不等同训练条件。
- A0 的 T2M 退化（+0.86 %）与上位势 z_100–z_300 >1 % 的成因未查明（数据年代气候差异、十年 σ 下 T2M 权重、EMA 与余弦末期、配方容量均可能）；本轮不扩大模型、不改 lr / wd、不加数据；A1 表明 DropPath 0.10 不是解法。
- 四次正式训练均跑满预算且 best 在末步（末两间隔改善 < 0.1 % → 稳定判据满足），但"未停止仍改善"不是收敛证明。
- `metrics.den_of_mask` 的纬度权广播错误（分层诊断绝对 RMSE 偏小 √121 倍）在裁决后发现并修正：相对量与门禁不受影响，`decision_*.json` 已用修正后代码重算；训练期间的 `validation_step*.json` 中分层 score 仍为错误分母版本（HDD 原件保留，未改写）。
- 用户授权偏离（运行记录 §5.1）：取消 HDD 限速、GPU 2/3 并行、A0/A1 的 s43 在 s42 裁决前启动（条件计入，最终均未使用）；正式训练次数 4（计划上限 3，多出的两次 s43 未进入选择）。
- 回归跳过项 `test_device_guard_accepts_single_allowed_card`（钉卡被回归自身占用）与 43 项 slow / requires_gcs 未运行，不计为通过。
- 未执行：R1b、R2–R5、独立 2023 评分为零；2022 数值读取 0；2023 数值读取 0（SEALED / CURRENT 字节不变）。

## 7. 复算命令、资源与交接字段

```
# 预注册与 R0
.venv/bin/python scripts/research_v2_r0_prereg.py                       # R0.0（元数据，数值打开 0）
.venv/bin/python scripts/research_v2_r0_access.py                       # R0.1 矩阵 / 测试 / 96 样本对账
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r0_writeback.py --gpu 3      # R0.2（tmux）
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r0_preflight.py && CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_regression.py --label pytest_r0 && .venv/bin/python scripts/research_v2_r0_preflight.py --rollup-only
# R1a
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_smoke.py --stage {smoke|resume|bench|oldref}; .venv/bin/python scripts/research_v2_r1a0_rollup.py
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_train.py --recipe A0 --seed 42 --io-rate 0        # tmux r2_a0_s42（恢复：--resume）
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1a_train.py --recipe A0 --seed 43 --io-rate 0 --parallel-authorized "…"
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_train.py --recipe A1 --seed 42 --io-rate 0 ; … --recipe A1 --seed 43 … --parallel-authorized "…"
.venv/bin/python scripts/research_v2_r1a_result.py --recipe A0 --seed 42       # 训练循环完成后收尾检查崩溃时由产物重建 result.json
.venv/bin/python scripts/research_v2_r1a_decide.py gate --recipe A0 --seed 42 ; … --recipe A1 --seed 42
.venv/bin/python scripts/research_v2_r1a_decide.py final --recipe A0 ; … final --recipe A1
.venv/bin/python scripts/research_v2_r1a_export.py ; .venv/bin/python scripts/research_v2_tables.py r1a …
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_regression.py --label pytest_r1a_final    # 最终代码回归（tmux）
```

**资源账本**（研究账本 `ledger/events.jsonl`，append-only）：GPU·h **R0 0.338**（写回 0.153、回归 0.180、预检 0.006）+ **R1a 22.187**（训练段 20.154、验证 1.434、基准 0.472、冒烟 0.086、旧 A 参照 0.040）= **22.525 ≤ 36**；HDD 研究根 4.9 GiB（峰值 ~15 GiB，剪除续推状态后）≤ 20；NVMe 新增 0；CPU：单运行 4 worker、并行时 8 个活跃 worker（用户授权）；主机 RSS ≈16 GB/运行；无 swap；所有长任务在 tmux（会话均已结束清理）。

**交接字段**：
- 实验 ID：`research_v2_r0_r1a` ｜ 阶段与裁决：**R0_PASS → R1a.0_PASS → A0 s42 FAIL（T2M）→ A1 s42 FAIL → `R1A_FAIL`，停止**
- 当前 / 接收方：服务器端（执行与证据）→ 研究端独立复核
- 分支 / 代码 SHA：`main`；训练代码 `bf3b418`，收尾检查 `fa108c6`，本报告与最终代码的交付 SHA 见提交后交接消息；**已提交、已推送**；已运行、已评估；未经研究端复核
- 计划 `de7163b`（sha `349b75db…`）；报告本文；运行记录；证据 `outputs/research_v2_r0_r1a/20261223T144428Z/`（HDD）与小表 `research_v2_r0_r1a_tables/`
- R0 门禁结果：全部通过（§1）
- 训练种子与步：A0 s42/s43、A1 s42/s43，各 73,060 步（best = 末步）
- BG / 旧 A / 新 A 指标：§4 主表；保护项：T2M 失败（A0 +0.86 %、A1 +1.00 %）、风场通过；原生写回冒烟 8/8 PASS
- 限制：§6；候选权重 SHA：§5（未冻结）
- 后续建议（待研究端裁定，本轮不执行）：① 针对 T2M / 上位势层退化的成因分析（年代气候差异、σ 尺度与组权重、EMA/余弦末期）；② 是否接受以风场/综合改善换 T2M 轻微退化的门限修订须另行预注册；③ R1b/R2 的 REAL–META 对照仍需独立授权；2023 继续封存。
