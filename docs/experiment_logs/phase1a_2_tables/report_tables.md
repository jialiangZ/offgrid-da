# Phase 1A.2 ｜ phase1a_2_nc_fix_overfit ｜ 机器表格（脚本生成 2026-12-20T19:42:07）

母实验 `outputs/phase1a_nc_selection/20261219/` 与 phase1a_1 `outputs/phase1a_1_nc_audit/20261220/` 只读 ｜ 计划 `docs/PHASE1A_2_NC_FIX_AND_OVERFITTING_PLAN.md` @ e9c8985 ｜ git `e9c89856cd3a45c2b29de948897dbe294fc05acb`

## R1 ｜ 固定方向回归锚点

- r = 100×(S−A)/S（numerator `S − A`，reference `S`，unit percent，model name (not by sorting)）
- 未掩码 **0.276632 %**（计划锚点 0.276632）；二值掩码 **0.266678 %**（锚点 0.266678），7 日区间 [0.226071, 0.309900]（锚点 [0.226071, 0.309900]）；分数掩码 **0.264905 %**（锚点 0.264905）
- 与 phase1a_1 未舍入值最大差 0.0e+00（≤1e-8：True）；S 双种子获胜 → r < 0：True，禁止登记 A：True（角色互换 r = -0.2774 %；合成 S 胜 r = -2.4988 %）
- **R1 通过：True**

## R2 ｜ 前向文件校验与恢复一致性

- 逐周期文件 sha `f78881a4415e092a…`（phase1a_1 v1 格式，header 重建：True；strata_den 原始格点数 → cos-lat 面积显式转换并记录）；校验全部通过：True
- 正常结束 vs 摘要丢失恢复：去掉运行元数据（generated, git, run_meta, per_cycle_file）后**一致：True**（差异 0 项）；未重跑前向：True
- 母实验分层表交叉核验最大差 0.0e+00（要求 ≤1e-9）；前向设备 None（来源：not recorded in the v1 per-cycle file or its log (null)）；恢复设备 cpu@user-Rack-Server；耗时来源 /home/user/ssd/jialiang/offgrid-da/outputs/phase1a_1_nc_audit/20261220/logs/f5f6_forward.log（可用：True）
- **R2 通过：True**

## R3–R4 ｜ 更正表（摘要；全表见 r3r4_corrections.md）

| 层（二值掩码后） | A 均值 | S 均值 | 与逐周期重算之差 |
|---|---:|---:|---:|
| land | 0.903329 | 0.909238 | 0.0 |
| ocean | 0.753433 | 0.753743 | 0.0 |
| low_terrain | 0.789735 | 0.791046 | 0.0 |
| high_terrain | NA | NA | 925/1000 hPa 无有效样本 |

| 归因组合 | U10 | V10 | 矢量风 |
|---|---:|---:|---:|
| 06Z+18Z | 71.91 % | 73.30 % | 72.62 % |
| ocean×06Z+ocean×18Z | 60.63 % | 64.13 % | 62.43 % |
| 00Z+12Z | 28.09 % | 26.70 % | 27.38 % |
| land 06Z+18Z | 11.28 % | 9.17 % | 10.19 % |

互斥划分加总全部 = 1：True；更正条目 6 条，影响决策：无。**R3–R4 通过：True**

## F7 影子决策（具名分数逐对检查；不改旧 registry）

- 未掩码：register True，prohibit False，r = +0.276632 %；掩码后：register True，r = +0.266678 %；与旧登记一致：True

## D2 ｜ 六次训练台账核验与曲线

| run | 最佳轮 | 最佳 score / T2M | 末轮 score | 末轮相对恶化 | 近最佳带（≤×1.001）轮数 | 持续恶化起点 | 最佳后升/降次数 | √train loss 最佳→末轮 | LR@最佳（峰值比） | 裁剪率 首/最佳/末 | 参数 L2 末/最佳 | 台账检查 |
|---|---:|---|---:|---:|---:|---:|---|---|---:|---|---:|---|
| A_s42 | 11 | 0.799623 / 0.3717 K | 0.812919 | +1.66% | 4 | 12 | 15/3 | 0.7873 → 0.7529 | 72% | 0.49/0.26/0.01 | 1.079 | True |
| A_s43 | 10 | 0.799923 / 0.3719 K | 0.812823 | +1.61% | 5 | 11 | 14/5 | 0.7899 → 0.7534 | 76% | 0.49/0.27/0.01 | 1.104 | True |
| S_s42 | 23 | 0.801752 / 0.3734 K | 0.802866 | +0.14% | 7 | 24 | 3/3 | 0.7871 → 0.7788 | 17% | 1.00/0.75/0.71 | 1.008 | True |
| S_s43 | 24 | 0.802232 / 0.3757 K | 0.803546 | +0.16% | 7 | 25 | 3/2 | 0.7851 → 0.7785 | 14% | 1.00/0.74/0.71 | 1.005 | True |
| T_s42 | 30 | 0.806702 / 0.3726 K | 0.806702 | +0.00% | 4 | —（末轮仍最佳/振荡） | 0/0 | 0.8009 → 0.8009 | 5% | 0.99/0.79/0.79 | 1.000 | True |
| P_s42 | 14 | 0.809030 / 0.3749 K | 0.819272 | +1.27% | 5 | 15 | 12/3 | 0.7940 → 0.7689 | 58% | 0.52/0.26/0.01 | 1.049 | True |

全部台账检查通过：True（epoch 索引、步数、LR 序列 = 余弦公式、验证基线逐轮不变、样本顺序 sha、签名、训练台账连续、best/last 步数）。train_loss_mean per epoch averages losses of DIFFERENT weights (online); it is not the loss of the checkpoint saved at the epoch end。

## D2 ｜ 同 checkpoint 训练/验证重放（192 训练 + 192 验证同样本，配对；score² 为主）

| 权重对 | 训练 score² 最佳→末轮 | 验证 score² 最佳→末轮 | Δtrain | Δval | **Δgap** | 验证 score 最佳→末轮 | 训练−验证差（score）@最佳 / @末轮 |
|---|---|---|---:|---:|---:|---|---|
| A_s42 | 0.62819 → 0.61453 | 0.65036 → 0.68199 | -0.01366 | +0.03162 | **+0.04528** | 0.80645 → 0.82582 | -0.0139 / -0.0419 |
| A_s43 | 0.62912 → 0.61416 | 0.64870 → 0.68187 | -0.01496 | +0.03317 | **+0.04814** | 0.80542 → 0.82575 | -0.0122 / -0.0421 |
| S_s42 | 0.61202 → 0.60108 | 0.64123 → 0.64309 | -0.01094 | +0.00186 | **+0.01280** | 0.80077 → 0.80193 | -0.0184 / -0.0266 |
| S_s43 | 0.60844 → 0.60091 | 0.64217 → 0.64428 | -0.00753 | +0.00211 | **+0.00964** | 0.80136 → 0.80267 | -0.0213 / -0.0275 |

同样本跨权重配对：True；A−S（score²，192 验证样本）@最佳：[0.00914, 0.00653]，@末轮：[0.0389, 0.03758]（正值 = A 更差；**该 192 子集上 S 在最佳时即优于 A，与全年排名相反 → 子集不代表全年，仅用于同样本配对差值**）

| 验证子集 key 通道物理 RMSE 末轮/最佳−1 | T2M | U10 | V10 | MSLP | Z500 | w850 | w700 | T850 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_s42 | +9.12% | +1.88% | +1.68% | +6.57% | +4.54% | +0.10% | +0.24% | +0.17% |
| A_s43 | +8.80% | +2.14% | +2.24% | +7.28% | +4.92% | +0.27% | +0.36% | +0.15% |
| S_s42 | +1.67% | +0.08% | +0.03% | -0.08% | -0.24% | +0.03% | +0.10% | -0.24% |
| S_s43 | +1.42% | +0.09% | +0.07% | +0.24% | -0.16% | -0.04% | +0.04% | -0.13% |

## D2 ｜ 全年 2021 best → last（best 用母实验逐周期文件，last 为本次只读重放）

| run | score 最佳 → 末轮 | 相对恶化 | Δscore² | 十组 Δscore² 份额（T2M / MSLP / Z / U10 / V10 / 其余） | 相位份额 00/06/12/18 | 陆 / 海 | 高 / 低 | 参数 L2 |
|---|---|---:|---:|---|---|---|---|---:|
| A_s42 | 0.799623 → 0.812919 | +1.663% | +0.021441 | 0.468 / 0.227 / 0.175 / 0.083 / 0.080 / -0.033 | 0.36 / 0.14 / 0.36 / 0.14 | 0.57 / 0.43 | 0.10 / 0.90 | 1.079 |
| A_s43 | 0.799923 → 0.812823 | +1.613% | +0.020804 | 0.437 / 0.239 / 0.170 / 0.096 / 0.095 / -0.037 | 0.39 / 0.12 / 0.37 / 0.13 | 0.53 / 0.47 | 0.09 / 0.91 | 1.104 |
| S_s42 | 0.801752 → 0.802866 | +0.139% | +0.001788 | 1.408 / -0.034 / -0.150 / 0.042 / 0.002 / -0.268 | 0.19 / 0.43 / -0.00 / 0.38 | 1.24 / -0.24 | 0.01 / 0.99 | 1.008 |
| S_s43 | 0.802232 → 0.803546 | +0.164% | +0.002110 | 1.050 / 0.113 / -0.099 / 0.031 / 0.039 / -0.133 | 0.29 / 0.32 / 0.26 / 0.14 | 1.14 / -0.14 | 0.16 / 0.84 | 1.005 |

按气压层（6 变量池化）末轮/最佳−1：

| hPa | 50 | 100 | 150 | 200 | 250 | 300 | 400 | 500 | 600 | 700 | 850 | 925 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_s42 | +0.01% | +0.14% | +0.05% | +0.10% | +0.16% | +0.20% | +0.27% | +0.37% | +0.48% | +0.59% | +0.75% | +0.92% | +0.78% |
| A_s43 | -0.05% | +0.08% | -0.04% | -0.02% | +0.04% | +0.12% | +0.23% | +0.35% | +0.47% | +0.58% | +0.75% | +1.00% | +0.84% |
| S_s42 | -0.09% | -0.12% | -0.11% | -0.08% | -0.08% | -0.09% | -0.10% | -0.08% | -0.09% | -0.06% | -0.06% | -0.08% | -0.15% |
| S_s43 | -0.11% | -0.08% | -0.10% | -0.11% | -0.08% | -0.06% | -0.06% | -0.05% | -0.05% | -0.05% | -0.02% | +0.01% | -0.03% |

## D2 ｜ checkpoint 平均代理（Polyak/EMA 风格，零训练；2021 全年）

| 模型 | 平均的步 | 2021 score | 单一最佳 | 相对 | U10 相对 | V10 相对 | T2M K（最佳） |
|---|---|---:|---:|---:|---:|---:|---|
| A_s42_avg3 | [44000, 46000, 48000] | 0.797239 | 0.799623 | -0.298% | -0.323% | -0.379% | 0.3705（0.3717） |
| A_s42_avg5 | [40000, 42000, 44000, 46000, 48000] | 0.796767 | 0.799623 | -0.357% | -0.413% | -0.445% | 0.3697（0.3717） |
| A_s43_avg3 | [38000, 40000, 42000] | 0.797886 | 0.799923 | -0.255% | -0.260% | -0.339% | 0.3703（0.3719） |
| A_s43_avg5 | [34000, 36000, 38000, 40000, 42000] | 0.797473 | 0.799923 | -0.306% | -0.319% | -0.386% | 0.3697（0.3719） |
| S_s42_avg3 | [96000, 98000, 100000] | 0.800328 | 0.801752 | -0.178% | -0.130% | -0.189% | 0.3719（0.3734） |
| S_s42_avg5 | [92000, 94000, 96000, 98000, 100000] | 0.799836 | 0.801752 | -0.239% | -0.193% | -0.271% | 0.3711（0.3734） |
| S_s43_avg3 | [100000, 102000, 104000] | 0.800811 | 0.802232 | -0.177% | -0.124% | -0.145% | 0.3735（0.3757） |
| S_s43_avg5 | [96000, 98000, 100000, 102000, 104000] | 0.800286 | 0.802232 | -0.243% | -0.187% | -0.187% | 0.3726（0.3757） |

注意：平均窗口以验证选出的最佳步为终点 → 在选模年上评估，含选择偏差；为 EMA 类收益的上界估计。GPU 预算：本次新增诊断前向合计 **0.160 GPU·h**（上限 2：True）。

## D3 ｜ 早停回放（同一验证年事后回放；原 30 轮 LR 序列）

| run | 全程最佳（轮 / score） | patience 3：停止 / 恢复 / score / 节省 | patience 5：停止 / 恢复 / 节省 | 过早停止？ | 固定 e10 / e12 / e15 / e30 相对全程最佳 |
|---|---|---|---|---|---|
| A_s42 | e11 / 0.799623 | e14 / e11 / 0.799623 / 53.3% | e16 / e11 / 46.7% | 3:False 5:False | +0.114% / +0.071% / +0.099% / +1.663% |
| A_s43 | e10 / 0.799923 | e13 / e10 / 0.799923 / 56.7% | e15 / e10 / 50.0% | 3:False 5:False | +0.000% / +0.037% / +0.057% / +1.613% |
| S_s42 | e23 / 0.801752 | e26 / e23 / 0.801752 / 13.3% | e28 / e23 / 6.7% | 3:False 5:False | +1.332% / +1.037% / +0.648% / +0.139% |
| S_s43 | e24 / 0.802232 | e27 / e24 / 0.802232 / 10.0% | e29 / e24 / 3.3% | 3:False 5:False | +1.223% / +0.938% / +0.582% / +0.164% |
| T_s42 | e30 / 0.806702 | e30 / e30 / 0.806702 / 0.0% | e30 / e30 / 0.0% | 3:False 5:False | +1.615% / +1.297% / +0.991% / +0.000% |
| P_s42 | e14 / 0.809030 | e17 / e14 / 0.809030 / 43.3% | e19 / e14 / 36.7% | 3:False 5:False | +0.167% / +0.115% / +0.014% / +1.266% |

A patience=3：s42 e14→e11、s43 e13→e10（与计划预期一致：True）；S/T/P 无过早停止。same validation year used for selection and for this replay; a 15-epoch cosine re-schedule is a different training trajectory from the first 15 epochs of the 30-epoch schedule。

## D4 ｜ 缓解实验预案（仅设计；本轮不训练）

| # | 干预 | 需训练 | 设计 | GPU·h | 预期 |
|---|---|---|---|---|---|
| ES | early stopping (patience 3) on the existing 30-epoch recipe | False | D3 replay: A s42 stops at e14 / restores e11, s43 stops at e13 / restores e10; S/T/P not stopped prematurely (patience 3 and 5) | 0.0 | removes the late degradation at zero cost; does NOT change the best checkpoint (same weights as the registered candidate) |
| COS15 | cosine schedule compressed to 15 epochs (LR floor at epoch 15; different from the first 15 epochs of the 30-epoch schedule, where LR is still ~50 % of peak at e15) | True | {'A_s42': {'epochs': 15, 'steps': 65760}, 'then': 's43 only if the s42 gates pass; optionally S s42 as a control (S is not yet at its optimum at e15: S best at e23–24, so S would need its own schedule — not part of this single-factor test)'} | {'A_s42': 2.17, 'A_s43_if_gate_passes': 2.17} | tail stability by construction; best-score gain uncertain (0 to ~0.5 %) |
| DP | DropPath (stochastic depth) in the ArchesPair blocks, rate 0.1 linearly scaled with block depth, 30-epoch recipe | True | {'A_s42': {'epochs': 30, 'drop_path': 0.1}, 'then': 's43 if gates pass'} | {'A_s42': 4.34, 'A_s43_if_gate_passes': 4.33} | reduces late degradation; best-score gain plausible but uncertain (literature: test-error gains on CIFAR/ImageNet; no NC evidence) |
| WD | weight decay 0.01 → 0.05 (ArchesWeather paper value), 30-epoch recipe | True | ArchesWeather (Couairon et al. 2024, §2.4 / App. A.1) trains with wd 0.05, batch 4; our cumulative decoupled decay per sample is ~11× weaker; AdamW (Loshchilov & Hutter 2019) shows the optimal wd shrinks as the number of updates grows — our 131k updates argue against a large increase | {'A_s42': 4.34} | unclear; risk of under-fitting the 4.2 M model |
| EMA | weight EMA (or checkpoint averaging) during training | EMA needs the training loop; the Polyak-style proxy below used existing checkpoints only | {'A_s42_avg3': {'relative_vs_single_best': -0.002981089898583922, 'u10_rel': -0.0032264797303392934, 'v10_rel': -0.0037945796396696707}, 'A_s42_avg5': {'relative_vs_single_best': -0.003572248620466567, 'u10_rel': -0.00413118414606406, 'v10_rel': -0.004453862375702111}, 'A_s43_avg3': {'relative_vs_single_best': -0.002547324071332735, 'u10_rel': -0.002600368434796274, 'v10_rel': -0.0033888146545957287}, 'A_s43_avg5': {'relative_vs_single_best': -0.003063263213129108, 'u10_rel': -0.003192329723318066, 'v10_rel': -0.003861998262015165}, 'S_s42_avg3': {'relative_vs_single_best': -0.0017762233630543856, 'u10_rel': -0.001302723857756316, 'v10_rel': -0.0018903176312984327}, 'S_s42_avg5': {'relative_vs_single_best': -0.002388812076471458, 'u10_rel': -0.0019316472158801279, 'v10_rel': -0.00270715619298878}, 'S_s43_avg3': {'relative_vs_single_best': -0.0017712988270887076, 'u10_rel': -0.0012407549436596055, 'v10_rel': -0.001451562823730379}, 'S_s43_avg5': {'relative_vs_single_best': -0.002425831882743812, 'u10_rel': -0.001874929324345298, 'v10_rel': -0.001866562029967378}} | 0.0 | Morales-Brotons et al. 2024 (TMLR): EMA gives consistent gains but 'peaks then deteriorates' as the LR decays; LayerNorm-only models avoid the BN caveat |

门槛：2021 full-year score of the intervention (same selection metric) at least 0.10 % below the original A best of the same seed (s42: ≤ 0.798824)；U10 and V10 group RMSE not worse than the original A best by more than 0.5 % (the A-vs-S cost is already +1.08 %; the intervention must not enlarge it)；last-epoch score within 0.3 % of the run's best (A: currently +1.6–1.7 %)。推荐：COS15 on A s42 (2.2 GPU·h) — the cheapest single-factor test with a mechanistic rationale (LR still 72 % of peak at A's optimum)；其次 DropPath 0.1 on A s42 (4.4 GPU·h) only if COS15 fails the gates or as the complementary regulariser；s42 两项合计 6.51 GPU·h，含 s43 确认 13.00 GPU·h；停止规则：if neither COS15 nor DP passes the benefit gate on s42, keep the registered A best.pt + early stopping and move to Phase 1B

## 实际算力

- D2 GPU：0.160 GPU·h（GPU 3，7f325da3…；384 样本重放 111 s + 末轮全年 119 s + 平均代理 236 s）；无训练、无下载、2022/2023 未读、默认 NC 未改、Phase 1B 未启动。
